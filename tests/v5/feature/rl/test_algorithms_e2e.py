# Copyright (c) ModelScope Contributors. All rights reserved.
"""Every alignment algorithm trained end to end through the production CLI lifecycle: real Ray
actors, a real vLLM sampler for the online family, no stubs; post-conditions read back from the
written checkpoint via ``assert_rl_trained``."""
import math
import os
import pytest

from tests.v5.feature.rl.conftest import read_args_json, rl_configs, run_rl
from twinkle.data_format import ground_truth, last_assistant_text

_LN2 = math.log(2.0)


def _varied_content_reward(trajectories, **kwargs):
    """A deterministic ORM reward that VARIES with completion CONTENT (char-sum mod 11, scaled to [0,1)).

    A constant reward gives GRPO std=0 -> zero advantage -> no training; a length-based reward is
    constant here because a tiny model never emits EOS. Content keying keeps most groups
    non-degenerate while the mod still exercises the std=0 divide-by-zero guard.
    """
    return [float(sum(ord(ch) for ch in last_assistant_text(completion)) % 11) / 11.0 for completion in trajectories]


def _constant_reward(trajectories, **kwargs):
    """A CONSTANT ORM reward (same scalar for every completion): as the rule half of a mixed rule+RM
    channel it contributes no within-group variance, so any lora_B movement must come from the
    other scorer."""
    return [0.5 for _ in trajectories]


#: Converged-loss ceilings: cpo/orpo/simpo carry a full-vocabulary SFT/NLL term (~ln(151k) at init)
#: and get the <20 ceiling; dpo/kto/rm contrast log-ratios or a scalar head and start near ln2/0.5.
_OFFLINE_MAX_LOSS = {
    'dpo': 2.0,
    'kto': 5.0,
    'cpo': 20.0,
    'orpo': 20.0,
    'simpo': 20.0,
    'rm': 10.0,
}


@pytest.mark.slow
@pytest.mark.accel(1)
def test_dpo_loss_starts_at_ln2_identity_adapter(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """ORACLE: DPO's first loss is ln2 -- an identity adapter makes policy == reference exactly, so
    the log-ratio contrast is 0 for any beta. The 2e-3 band is load-bearing: dropping the reference
    subtraction moves step-1 only ~1.2e-2 off ln2, which a loose band would miss."""
    out_dir = str(tmp_path / 'out_dpo_ln2')
    configs = rl_configs(
        rl_type='dpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.preference(n=4),
        out_dir=out_dir,
        max_steps=1,
    )
    history = run_rl(configs)
    losses = assert_rl_trained(history, configs, 'dpo', max_loss=2.0)
    assert abs(losses[0] - _LN2) < 2e-3, \
        f'DPO first loss {losses[0]:.6f} != ln2 {_LN2:.6f} (off by {abs(losses[0] - _LN2):.2e} > 2e-3): the ' \
        'identity-adapter policy/reference contrast is not cancelling to exactly 0 -- a wrong loss form ' \
        '(e.g. raw-logp contrast with the reference dropped), a non-identity init, or a raw-sum reduction'


@pytest.mark.slow
@pytest.mark.accel(1)
@pytest.mark.parametrize('rl_type', sorted(_OFFLINE_MAX_LOSS))
def test_offline_preference_family_e2e(rl_type, tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """Each offline preference algorithm trains + persists end to end on the shared run_dpo path;
    ``rm`` is a seq_cls reward head and pins the task_type force_load key.

    KTO needs batch >= 2: its KL batch is built by rotating completions within the batch, and a
    one-row rotation is a no-op the template rejects.
    """
    out_dir = str(tmp_path / f'out_{rl_type}')
    data = rl_data.kto(n=8) if rl_type == 'kto' else rl_data.preference(n=8)
    train_over = {'per_device_train_batch_size': 2} if rl_type == 'kto' else None
    configs = rl_configs(
        rl_type=rl_type,
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=data,
        out_dir=out_dir,
        max_steps=2,
        train_over=train_over,
    )
    history = run_rl(configs)
    assert_rl_trained(
        history,
        configs,
        rl_type,
        max_loss=_OFFLINE_MAX_LOSS[rl_type],
        expect_task_type='seq_cls' if rl_type == 'rm' else None,
    )


@pytest.mark.slow
@pytest.mark.accel(1)
def test_grpo_e2e_colocate_vllm(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """GRPO end to end: a real colocated vLLM rollout feeds a real policy-gradient step.

    The surrogate telemetry (train/approx_kl, train/clip_ratio) needs rollout-time old_logp, so it
    is absent unless a real on-policy rollout ran; lora_B movement proves a non-zero group-relative
    advantage back-propagated.
    """
    out_dir = str(tmp_path / 'out_grpo')
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={'num_generations': 4},
        reward_over={'orm': [_varied_content_reward]},
        # temperature>0 so the group's completions differ (greedy would make them identical -> std=0 ->
        # no gradient); a short completion budget keeps the rollout cheap on one card.
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={'sampler_mode': 'colocate'},
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(1)
def test_rft_best_of_n_e2e(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """RFT end to end: roll out, score with ``orm accuracy``, keep best-of-n, SFT on the kept
    completions (plain cross_entropy -- no advantage, reference or ratio). best_of_n always keeps
    one per prompt, so the run always takes real steps even with an all-zero accuracy reward."""
    out_dir = str(tmp_path / 'out_rft')
    configs = rl_configs(
        rl_type='rft',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.rft_math(n=4),
        out_dir=out_dir,
        max_steps=2,
        reward_over={'orm': ['accuracy']},
        rlhf_over={
            'rft_num_samples': 2,
            'rft_select': 'best_of_n',
            'rft_iterations': 1
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'rft', max_loss=20.0)


@pytest.mark.slow
# accel(2): the frozen teacher is a Ray actor on its OWN disjoint DeviceGroup planned after the
# trainer+sampler ranks -- GKD needs the policy card plus one teacher card.
@pytest.mark.accel(2)
def test_gkd_e2e_separate_teacher(tiny_qwen2_5, tiny_qwen2_5_teacher, rl_data, tmp_path, assert_rl_trained):
    """GKD end to end against a SEPARATE frozen teacher actor; a self teacher would give zero
    divergence at init, so the distinct checkpoint's non-zero gap is what makes lora_B move."""
    out_dir = str(tmp_path / 'out_gkd')
    configs = rl_configs(
        rl_type='gkd',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={
            'teacher_model': [tiny_qwen2_5_teacher],
            'teacher_backend': 'model',
            'lmbda': 1.0,
            'num_generations': 1
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        # The 2-card design (policy+sampler share one card, teacher on its own) pins colocate explicitly.
        rollout_over={'sampler_mode': 'colocate'},
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'gkd', max_loss=20.0)
    ckpt = os.path.join(configs['checkpoint_config'].output_dir, 'checkpoint-final')
    args = read_args_json(ckpt)
    assert args.get('teacher_model') == [tiny_qwen2_5_teacher
                                         ], (f'checkpoint args.json lost teacher_model: {args.get("teacher_model")!r}')
    assert args.get('teacher_backend') == 'model', (
        f'checkpoint args.json lost teacher_backend: {args.get("teacher_backend")!r}')


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1200)
def test_gkd_model_teacher_checkpoint_resume_restores_teacher_config(tiny_qwen2_5, tiny_qwen2_5_teacher, rl_data,
                                                                     tmp_path, assert_rl_trained):
    """A resumed GKD run restores the teacher identity/backend from the checkpoint args.json."""
    from swift.dev.cli.parser import _restore_checkpoint_args

    data = rl_data.prompt_only(n=4)
    configs_a = rl_configs(
        rl_type='gkd',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=data,
        out_dir=str(tmp_path / 'phase_a'),
        max_steps=1,
        rlhf_over={
            'teacher_model': [tiny_qwen2_5_teacher],
            'teacher_backend': 'model',
            'lmbda': 1.0,
            'num_generations': 1
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={'sampler_mode': 'colocate'},
    )
    assert_rl_trained(run_rl(configs_a), configs_a, 'gkd[phase-a]', max_loss=20.0)
    checkpoint = os.path.join(configs_a['checkpoint_config'].output_dir, 'checkpoint-final')

    configs_b = rl_configs(
        rl_type='gkd',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=data,
        out_dir=str(tmp_path / 'phase_b'),
        max_steps=2,
        rlhf_over={
            'lmbda': 1.0,
            'num_generations': 1
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={'sampler_mode': 'colocate'},
        ckpt_over={
            'resume_from_checkpoint': checkpoint,
            'load_args': True
        },
    )
    _restore_checkpoint_args(list(configs_b.values()), default_load_args=True)
    assert configs_b['rl_config'].teacher_model == [
        tiny_qwen2_5_teacher
    ], (f'resume did not restore teacher_model: {configs_b["rl_config"].teacher_model!r}')
    assert configs_b['rl_config'].teacher_backend == 'model', (
        f'resume did not restore teacher_backend: {configs_b["rl_config"].teacher_backend!r}')
    resumed = run_rl(configs_b)
    assert [row['step'] for row in resumed] == [2], resumed
    assert_rl_trained(resumed, configs_b, 'gkd[resumed]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1800)
def test_gkd_e2e_real_half_b_teacher(text_model_path, rl_data, tmp_path, assert_rl_trained):
    """Real 0.5B policy and a distinct 0.5B base teacher exercise full-vocab loading and loss."""
    from modelscope import snapshot_download

    teacher = snapshot_download('Qwen/Qwen2.5-0.5B')
    configs = rl_configs(
        rl_type='gkd',
        model=text_model_path,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_gkd_real_half_b'),
        max_steps=2,
        rlhf_over={
            'teacher_model': [teacher],
            'teacher_backend': 'model',
            'lmbda': 1.0,
            'num_generations': 1,
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={'sampler_mode': 'colocate'},
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'gkd[real-0.5B-teacher]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(3600)
def test_gkd_e2e_real_7b_student_teacher(rl_data, tmp_path, assert_rl_trained):
    """A real 7B policy distills from a distinct 0.5B teacher through full-vocab logits."""
    from modelscope import snapshot_download

    student = snapshot_download('Qwen/Qwen2.5-7B-Instruct')
    teacher = snapshot_download('Qwen/Qwen2.5-0.5B')
    configs = rl_configs(
        rl_type='gkd',
        model=student,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_gkd_real_7b'),
        max_steps=2,
        rlhf_over={
            'teacher_model': [teacher],
            'teacher_backend': 'model',
            'lmbda': 1.0,
            'num_generations': 1,
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={'sampler_mode': 'colocate'},
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'gkd[real-7B-student]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(2)
def test_gkd_e2e_separate_sampler_teacher(tiny_qwen2_5, tiny_qwen2_5_teacher, rl_data, tmp_path, assert_rl_trained):
    """Top-k GKD through a real, independently placed vLLM teacher sampler."""
    out_dir = str(tmp_path / 'out_gkd_sampler_teacher')
    configs = rl_configs(
        rl_type='gkd',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={
            'teacher_model': [tiny_qwen2_5_teacher],
            'teacher_backend': 'sampler',
            'teacher_sampler_parallel_spec': 'tp1dp1',
            'gkd_logits_topk': 8,
            'lmbda': 1.0,
            'num_generations': 1,
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={
            'sampler_mode': 'colocate',
            'vllm_engine_kwargs': {
                'max_logprobs': 20
            }
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'gkd[sampler-teacher]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(2)
def test_gkd_e2e_sglang_sampler_teacher(tiny_qwen2_5, tiny_qwen2_5_teacher, rl_data, tmp_path, assert_rl_trained):
    """Top-k GKD through an independently placed SGLang teacher sampler."""
    configs = rl_configs(
        rl_type='gkd',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_gkd_sglang_teacher'),
        max_steps=2,
        rlhf_over={
            'teacher_model': [tiny_qwen2_5_teacher],
            'teacher_backend': 'sampler',
            'teacher_sampler_parallel_spec': 'tp1dp1',
            'gkd_logits_topk': 8,
            'lmbda': 1.0,
            'num_generations': 1,
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={
            'sampler_mode': 'colocate',
            'rollout_sampler': 'sglang',
            'sglang_mem_fraction_static': 0.4,
            'sglang_context_length': 512,
            'sglang_disable_cuda_graph': True,
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'gkd[sglang-sampler-teacher]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(1)
def test_gkd_e2e_colocated_dynamic_self_sampler(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """A dynamic self sampler teacher shares the colocated rollout engine and still trains."""
    out_dir = str(tmp_path / 'out_gkd_self_sampler')
    configs = rl_configs(
        rl_type='gkd',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={
            'teacher_backend': 'sampler',
            'gkd_logits_topk': 8,
            'lmbda': 1.0,
            'num_generations': 1
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={
            'sampler_mode': 'colocate',
            'vllm_engine_kwargs': {
                'max_logprobs': 20
            }
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'gkd[self-sampler]', max_loss=20.0)


@pytest.mark.slow
# accel(3): the critic trains on its OWN disjoint DeviceGroup and the frozen reward model is a seq_cls
# actor on another -- policy+sampler card, one critic card, one reward-model card.
@pytest.mark.accel(3)
def test_ppo_e2e_policy_and_value_atomic(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """PPO end to end: policy + critic + reference + reward model + per-token GAE.

    The seq_cls num_labels=1 RM head gives varied scalars so GAE is non-degenerate; the history must
    carry train/total_reward and value_loss, and checkpoint-final must hold the policy adapter AND a
    value_model subdir written together (the atomic save a step-aligned resume depends on).
    """
    out_dir = str(tmp_path / 'out_ppo')
    configs = rl_configs(
        rl_type='ppo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=out_dir,
        max_steps=2,
        reward_over={
            'orm': [tiny_qwen2_5],
            'orm_model_type': ['qwen2'],
            'orm_task_type': ['seq_cls']
        },
        rlhf_over={'num_generations': 2},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        # The 2-card design (policy+critic+sampler share one card, the frozen RM on its own group) pins
        # colocate explicitly.
        rollout_over={'sampler_mode': 'colocate'},
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'ppo', max_loss=50.0, require_keys=('train/total_reward', 'value_loss'))
    # Atomic policy+value: the critic is saved under checkpoint-final/value_model alongside the policy
    # adapter, so a resume can step-align them (run_policy.resume rejects mismatched step counts).
    value_dir = os.path.join(configs['checkpoint_config'].output_dir, 'checkpoint-final', 'value_model')
    assert os.path.isdir(value_dir), f'ppo: no value_model subdir under checkpoint-final ({value_dir})'
    assert any(f.endswith('.safetensors') for f in os.listdir(value_dir)), \
        f'ppo: value_model checkpoint has no weights: {sorted(os.listdir(value_dir))}'


@pytest.mark.slow
# accel(2): no sampler_mode pin -> the shipped disaggregated default plans the sampler its OWN GPU
# on top of the policy; with 1 card ResourceManager refuses ("required nodes: 2, available: 1").
@pytest.mark.accel(2)
def test_grpo_reference_kl_in_reward_engages_reference(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """GRPO's reference-KL path (beta>0 + calculate_KL + kl_in_reward) really engages.

    The KL is computed in the remote reward worker, whose fail-loudly guard raises unless the
    reference lane produced real ref_logps -- so a green run proves the whole chain is wired.
    Under LoRA the anchor is the adapter-disabled policy base.
    """
    prompts = rl_data.prompt_only(n=4)
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=prompts,
        out_dir=str(tmp_path / 'out_kl'),
        max_steps=2,
        train_over={'learning_rate': 5e-3},
        # beta>0 + kl_in_reward routes the reference KL into the per-sample reward (worker.sequence_kl),
        # which is the path guarded by the fail-loudly 'requires an active reference model' check.
        rlhf_over={
            'num_generations': 4,
            'beta': 5.0,
            'calculate_KL': True,
            'kl_in_reward': True
        },
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    # Green is the oracle: the run cannot complete unless the reference-KL lane fed real ref_logps to
    # the worker; the surrogate telemetry and lora_B movement prove the rollout and the advantage.
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
# accel(2): the scalar RM is a frozen seq_cls actor on its OWN reward_0 DeviceGroup -- policy card plus
# one reward-model card; the rule callable plans no group.
@pytest.mark.accel(2)
def test_grpo_multi_reward_channel_rule_plus_scalar_rm(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained, capfd):
    """A MIXED ``--orm`` channel (rule + scalar reward model) resolves, places, scores and folds.

    The rule half is CONSTANT, so any non-zero advantage (and lora_B movement) must come from the
    scalar RM's varied seq_cls scores; ``orm_task_type=['seq_cls']`` is required or the causal-LM
    checkpoint misresolves to a generative judge whose None verdicts are dropped by nansum.
    """
    prompts = rl_data.prompt_only(n=4)
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=prompts,
        out_dir=str(tmp_path / 'out_multi_reward'),
        max_steps=2,
        rlhf_over={'num_generations': 4},
        # Constant rule + scalar RM: companions align to the model-id subsequence (one entry);
        # orm_weights aligns to the merged [rule, RM] channel order (two entries).
        reward_over={
            'orm': [_constant_reward, tiny_qwen2_5],
            'orm_weights': [1.0, 1.0],
            'orm_model_type': ['qwen2'],
            'orm_task_type': ['seq_cls'],
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        # The 2-card design (policy+sampler share one card, the scalar RM on its own reward_0 group) pins
        # colocate explicitly.
        rollout_over={'sampler_mode': 'colocate'})
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))
    # The initialize log lists every planned DeviceGroup; fd-level capture is robust to the logger's
    # propagation and to Ray forwarding it from the initialize call.
    captured = capfd.readouterr()
    device_groups = captured.err + captured.out
    assert 'reward_0' in device_groups, (
        'a scalar reward model in the --orm channel must be placed on its OWN reward_0 DeviceGroup, but no '
        'such group was planned -- the RM was dropped, misresolved to a sampler-reusing generative judge '
        f'(which plans no group), or the multi-model channel split failed. captured: {device_groups[-2000:]}')


@pytest.mark.slow
@pytest.mark.accel(1)
def test_grpo_dynamic_sample_regenerates_zero_variance_groups(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """``dynamic_sample`` regenerates zero-variance groups up to ``max_resample_times``, then keeps the
    last try (cap-accept is intentional). The CONSTANT rule keeps every group at variance 0, so the
    scoring-call tally must show the regen calls (>= 5); ``lora=False`` because the cap-accepted
    constant reward zeroes every advantage."""
    tally = tmp_path / 'score_calls.txt'

    def _tallying_constant_reward(trajectories, **kwargs):
        """A constant 0.5 ORM that records each scoring call (one line per batch) into ``tally``."""
        with open(tally, 'a', encoding='utf-8') as f:
            f.write(f'{len(trajectories)}\n')
        return [0.5 for _ in trajectories]

    prompts = rl_data.prompt_only(n=4)
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=prompts,
        out_dir=str(tmp_path / 'out_dyn'),
        max_steps=2,
        rlhf_over={
            'num_generations': 4,
            'dynamic_sample': True,
            'max_resample_times': 2
        },
        reward_over={'orm': [_tallying_constant_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    # lora=False is the CONTRACT here: the cap-accepted constant reward zeroes every advantage, so lora_B
    # staying zero is the documented cap-accept behaviour, not a broken run.
    assert_rl_trained(
        history, configs, 'grpo', max_loss=50.0, lora=False, require_keys=('train/approx_kl', 'train/clip_ratio'))
    calls = tally.read_text(encoding='utf-8').splitlines()
    assert len(calls) >= 5, (
        f'dynamic_sample must REGENERATE each zero-variance group up to max_resample_times=2 (expected ~9 '
        f'scoring calls: 1 initial batch + 4 groups x 2 regens), but the rule was only called {len(calls)} '
        f'times (batch sizes {calls}) -- the regeneration loop never ran, so degenerate groups were trained '
        'on instead of being resampled')


@pytest.mark.slow
# accel(2): no sampler_mode pin -> the shipped disaggregated default plans the sampler its OWN GPU
# on top of the policy; with 1 card ResourceManager refuses ("required nodes: 2, available: 1").
@pytest.mark.accel(2)
def test_grpo_prm_channel_fuses_process_rewards(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """The PRM channel (``--prm`` + delimiter ``prm_scorer``) segments, scores and FUSES process rewards.

    The ORM half is CONSTANT, so any lora_B movement must come from the fused process rewards; a dead
    PRM lane anywhere collapses the reward to the constant and leaves lora_B at zero."""
    prompts = rl_data.prompt_only(n=4)
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=prompts,
        out_dir=str(tmp_path / 'out_prm'),
        max_steps=2,
        rlhf_over={'num_generations': 4},
        reward_over={
            # Constant ORM (no within-group variance) + a content-keyed PRM rule: any lora_B movement must
            # come from the fused PROCESS rewards, which is exactly what this test wants to prove.
            'orm': [_constant_reward],
            'prm': [_varied_content_reward],
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(1)
def test_grpo_teacher_disable_adapter_base_resolves_shared(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained, capfd):
    """teacher_model == the policy checkpoint folds to the adapter-disabled BASE (shared actor): the
    derived config has teacher_model=None with the disable_adapter flag set, and NO teacher
    DeviceGroup may be planned."""
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_teacher_a'),
        max_steps=2,
        rlhf_over={
            'num_generations': 4,
            'teacher_model': [tiny_qwen2_5]
        },
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    rl_cfg = configs['rl_config']
    assert rl_cfg.teacher_model is None and rl_cfg._teacher_use_disable_adapter, (
        f'teacher_model == [policy] + LoRA must fold to the adapter-disabled base (teacher_model=None, '
        f'_teacher_use_disable_adapter=True), but resolved teacher_model={rl_cfg.teacher_model!r}, '
        f'flag={rl_cfg._teacher_use_disable_adapter} -- the self-teacher was NOT resolved to the shared '
        'adapter-disabled base')
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))
    captured = capfd.readouterr()
    device_groups = captured.err + captured.out
    assert "('teacher'," not in device_groups, (
        'the adapter-disabled self-teacher shares the policy actor, so no teacher DeviceGroup may be '
        f'planned -- a separate teacher actor was built instead. captured: {device_groups[-2000:]}')


@pytest.mark.slow
# accel(2): a DISTINCT frozen teacher is a Ray actor on its OWN disjoint DeviceGroup (teacher_0),
# planned after the trainer+sampler ranks -- the policy card plus one teacher card.
@pytest.mark.accel(2)
def test_grpo_teacher_independent_frozen_places_own_group(tiny_qwen2_5, tiny_qwen2_5_teacher, rl_data, tmp_path,
                                                          assert_rl_trained):
    """A DISTINCT teacher checkpoint must NOT fold: it stays a separate frozen actor on its own
    teacher DeviceGroup (visible in the initialize log), forwarding WITHOUT disable_lora."""
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_teacher_b'),
        max_steps=2,
        rlhf_over={
            'num_generations': 4,
            'teacher_model': [tiny_qwen2_5_teacher],
            'teacher_backend': 'model'
        },
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        # The 2-card design (policy+sampler share one card, the distinct teacher on its own group) pins
        # colocate explicitly.
        rollout_over={'sampler_mode': 'colocate'})
    history = run_rl(configs)
    rl_cfg = configs['rl_config']
    assert rl_cfg.teacher_model == [tiny_qwen2_5_teacher] and not rl_cfg._teacher_use_disable_adapter, (
        'a DISTINCT teacher checkpoint must stay a separate teacher (not folded to the adapter-disabled '
        f'base): teacher_model={rl_cfg.teacher_model!r}, flag={rl_cfg._teacher_use_disable_adapter}')
    from types import SimpleNamespace

    from swift.dev.builder.teacher import teacher_group_requests

    planned = teacher_group_requests(SimpleNamespace(rl=rl_cfg, distributed=configs['distributed_config']))
    assert [name for name, _, _ in planned
            ] == ['teacher_0'], ('a distinct frozen teacher must be planned on its own teacher_0 DeviceGroup.')
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(1)
def test_grpo_teacher_privileged_prompt_policy_self_grades(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained, capfd):
    """A ``teacher_prompt`` column with NO dedicated teacher -> the policy self-grades hint-augmented.

    The tallying ORM proves every scoring row carries the teacher_prompt extra (the
    prompt_extras -> rollout -> sample.extra -> scoring-row plumbing), and no teacher group is planned."""
    tally = tmp_path / 'teacher_prompt_rows.txt'

    def _tallying_varied_reward(trajectories, **kwargs):
        """A content-varied ORM recording whether every row carries teacher_prompt; read it with
        ``twinkle.data_format.ground_truth`` (packed user_data first, flat column second)."""
        with open(tally, 'a', encoding='utf-8') as f:
            f.write(f"{int(all(isinstance(t, dict) and ground_truth(t, 'teacher_prompt') for t in trajectories))}\n")
        return [
            float(sum(ord(ch) for ch in last_assistant_text(completion)) % 11) / 11.0 for completion in trajectories
        ]

    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.privileged(n=4),  # rows carry the teacher_prompt column
        out_dir=str(tmp_path / 'out_teacher_c'),
        max_steps=2,
        rlhf_over={'num_generations': 4},
        reward_over={'orm': [_tallying_varied_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))
    rows = tally.read_text(encoding='utf-8').splitlines()
    assert rows and all(
        flag == '1'
        for flag in rows), (f'every scoring row must carry the teacher_prompt extra (the privileged-view plumbing '
                            f'prompt_extras -> rollout -> sample.extra -> scoring rows), but the rule saw: {rows}')
    captured = capfd.readouterr()
    device_groups = captured.err + captured.out
    assert "('teacher'," not in device_groups, (
        'no dedicated teacher was configured, so the policy self-grades and NO teacher DeviceGroup may be '
        f'planned. captured: {device_groups[-2000:]}')


@pytest.mark.slow
@pytest.mark.parametrize('mode_over', [
    {
        'advantage_reweight': 'rlsd',
        'rlsd_lambda': 0.5
    },
    {
        'sdar_loss_coef': 0.1
    },
])
@pytest.mark.accel(1)
def test_grpo_rlsd_sdar_teacher_signal_reweighting(mode_over, tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """RLSD / SDAR teacher-signal reweighting over ``teacher_prompt`` rows (policy self-grades).

    The worker REFUSES an RLSD/SDAR run whose teacher lane produced no teacher_logps, so a green run
    proves the teacher lane fed per-token logps into the reweighting; the varied ORM keeps the base
    advantage non-zero so lora_B still moves."""
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.privileged(n=4),  # rows carry the teacher_prompt column -> the privileged teacher lane
        out_dir=str(tmp_path / 'out_rlsd'),
        max_steps=2,
        rlhf_over={
            'num_generations': 4,
            **mode_over
        },
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(1)
def test_grpo_rlsd_without_teacher_signal_refused(tiny_qwen2_5, rl_data, tmp_path):
    """RLSD/SDAR with NO teacher lane must fail loudly ('requires teacher_out'), not silently degrade
    to plain GRPO with the flag ignored."""
    import pytest as _pytest

    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),  # no teacher_prompt column, no teacher_model -> no teacher lane
        out_dir=str(tmp_path / 'out_rlsd_refused'),
        max_steps=2,
        rlhf_over={
            'num_generations': 4,
            'advantage_reweight': 'rlsd',
            'rlsd_lambda': 0.5
        },
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    with _pytest.raises(ValueError, match='requires teacher_out'):
        run_rl(configs)


@pytest.mark.slow
@pytest.mark.accel(1)
def test_grpo_chord_sft_mixed_training(tiny_qwen2_5, rl_data, write_jsonl, tmp_path, assert_rl_trained):
    """CHORD mixes a supervised SFT RPC into the GRPO step, weighted by the mu schedule.

    With chord_mu_warmup_steps=1 and chord_mu_peak=1.0: step 0 records the pure GRPO surrogate (near
    zero), step 1 the pure SFT cross-entropy (~ln(vocab)); a dropped SFT RPC or mis-scheduled mu
    leaves both steps small and trips the magnitude-jump assertion."""
    import math as _math

    # The chord SFT side: expert rows (a messages dataset, same shape the prompts dataset uses).
    sft_rows = [{
        'messages': [
            {
                'role': 'user',
                'content': 'Name a colour.'
            },
            {
                'role': 'assistant',
                'content': 'Blue is a colour.'
            },
        ]
    } for _ in range(4)]
    chord_dataset = write_jsonl(tmp_path / 'chord_sft.jsonl', sft_rows)
    ln_vocab = _math.log(151936)  # tiny Qwen2.5 tokenizer size -- the random-init SFT CE anchor

    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_chord'),
        max_steps=2,
        # ga = the group makes one optimizer step cover a COMPLETE generation group so the normalized
        # advantages cancel and the pure step-0 surrogate sits near zero (per-device batch stays 1).
        train_over={'gradient_accumulation_steps': 4},
        rlhf_over={
            'num_generations': 4,
            'chord_sft_dataset': [chord_dataset],
            'chord_sft_per_device_train_batch_size': 1,
            'chord_mu_warmup_steps': 1,
            'chord_mu_peak': 1.0,
            'chord_mu_decay_steps': 0,
            'chord_mu_valley': 1.0,  # decay=0 -> mu=valley=peak=1.0 past warmup
        },
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))
    losses = [r['loss'] for r in history]
    # Step 0: mu=0 -> pure GRPO surrogate, small MAGNITUDE: a large negative surrogate must fail
    # just like a large positive one.
    assert abs(losses[0]) < 1.0, (
        f'mu=0 (warmup step 0) must record the PURE GRPO loss (small surrogate), got {losses[0]:.4f} '
        f'(|loss|={abs(losses[0]):.4f}) -- the mu schedule may be off or the SFT RPC is contaminating '
        'step 0')
    # Step 1: mu=1.0 -> pure SFT cross-entropy ~ ln(vocab); allow a generous band (2.0, 3*ln_vocab).
    assert abs(losses[1] - ln_vocab) < 0.5 * ln_vocab, (
        f'mu=1.0 (step 1) must record the PURE SFT cross-entropy ~ln(vocab)={ln_vocab:.2f} on the chord '
        f'rows, got {losses[1]:.4f} (losses={losses}) -- the SFT half of the dual RPC never ran, chord_fn '
        'was not built, or the mu schedule never reached peak')


@pytest.mark.slow
@pytest.mark.accel(1)
def test_grpo_tools_multiturn_rl_trains_agent_trajectory(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """A tools-enabled multi-turn GRPO run: rollout, tool dispatch, trajectory, reward, training.

    A random tiny policy never emits valid hermes tool-call markup, so episodes end after the
    assistant turn: the scoring rows' role set must be exactly {user, assistant}, proving the
    trajectory plumbing; genuine tool dispatch is proven in infer's test_tools_multiturn_e2e."""
    tally = tmp_path / 'tool_turns.txt'

    def _tallying_varied_reward(trajectories, **kwargs):
        """A content-varied ORM that records whether any row's conversation contains a tool observation."""

        def _has_tool_turn(traj):
            messages = traj.get('messages') if isinstance(traj, dict) else None
            return bool(messages) and any(
                m.get('role') in ('tool', 'function') for m in messages if isinstance(m, dict))

        with open(tally, 'a', encoding='utf-8') as f:
            import json as _json
            f.write(
                _json.dumps(
                    sorted({
                        m.get('role')
                        for t in trajectories if isinstance(t, dict)
                        for m in (t.get('messages') or []) if isinstance(m, dict)
                    })) + '\n')
        return [
            float(sum(ord(ch) for ch in last_assistant_text(completion)) % 11) / 11.0 for completion in trajectories
        ]

    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_tools'),
        max_steps=2,
        rlhf_over={'num_generations': 2},  # 2 candidates per prompt keeps the multi-turn rollout cheap
        rollout_over={
            'max_turns': 2,
            'tools': ['sandbox'],
            'sandbox_num_envs': 1,
            'sandbox_workspace_root': str(tmp_path / 'sandbox'),
            # Pin colocate: the disaggregated default plans a disjoint sampler GPU (2 ranks) and fails
            # the resource plan on the 1-card box this test is marked for.
            'sampler_mode': 'colocate',
        },
        reward_over={'orm': [_tallying_varied_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        })
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', 'train/clip_ratio'))
    # Role-set oracle: the tiny policy never emits valid tool-call markup, so episodes end after the
    # assistant turn; exact {user, assistant} proves the trajectory-to-scoring-row plumbing.
    import json as _json

    flags = tally.read_text(encoding='utf-8').splitlines()
    roles = set()
    for flag in flags:
        roles |= set(_json.loads(flag))
    assert roles == {
        'user', 'assistant'
    }, (f'the scoring rows must carry the rollout trajectories\' conversations with exactly the user and '
        f'assistant roles, but saw {sorted(roles)} -- the trajectory-to-scoring-row plumbing is broken '
        '(or a foreign role leaked in)')
    assert_rl_trained(history, configs, 'grpo', max_loss=50.0, require_keys=('train/approx_kl', ))


@pytest.mark.slow
# accel(2): the full-param policy trains on its own group (sampler colocated) and the derived frozen
# full-weight reference lands on its own REF_GROUP card -- policy card plus one reference card.
@pytest.mark.accel(2)
def test_grpo_sync_ref_model_ema_full_param(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained, monkeypatch):
    """``sync_ref_model`` drives a paired EMA sync of the frozen full-param reference.

    A wrapping (not replacing) monkeypatch on CheckpointEngineManager.sync_ema counts the driver calls
    while delegating to the real 2-rank NCCL EMA machinery; alpha must equal ref_model_mixup_alpha and
    the run must train green."""
    from twinkle.checkpoint_engine import CheckpointEngineManager

    calls = []
    real_sync_ema = CheckpointEngineManager.sync_ema

    def _spy_sync_ema(self, alpha):
        calls.append(alpha)
        return real_sync_ema(self, alpha)

    monkeypatch.setattr(CheckpointEngineManager, 'sync_ema', _spy_sync_ema)

    prompts = rl_data.prompt_only(n=4)
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=prompts,
        out_dir=str(tmp_path / 'out_ema'),
        max_steps=2,
        tuner=None,  # full-param: the reference is a distinct frozen full-weight copy, EMA across all weights
        train_over={'learning_rate': 5e-3},
        rlhf_over={
            'num_generations': 4,
            'beta': 5.0,
            'calculate_KL': True,
            'sync_ref_model': True,
            'ref_model_sync_steps': 1,
            'ref_model_mixup_alpha': 0.9
        },
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        # The 2-card design (policy+sampler share one card, the full-param reference on its own REF_GROUP)
        # pins colocate explicitly.
        rollout_over={'sampler_mode': 'colocate'})
    history = run_rl(configs)
    assert calls, (
        'sync_ref_model=True with beta>0 must construct the EMA manager (reference built as a distinct '
        'frozen model) and call sync_ema every ref_model_sync_steps from the driver loop, but sync_ema '
        'was never invoked -- the manager was not built (reference lane missing) or the schedule never fired')
    assert all(alpha == 0.9
               for alpha in calls), (f'sync_ema must receive ref_model_mixup_alpha=0.9 on every call, got {calls}')
    assert_rl_trained(
        history,
        configs,
        'grpo',
        max_loss=50.0,
        lora=False,
        expect_tuner_type=None,
        require_keys=('train/approx_kl', 'train/clip_ratio'))
