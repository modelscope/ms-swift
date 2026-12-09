# Copyright (c) ModelScope Contributors. All rights reserved.
"""Megatron model-parallel RL e2e; bf16 + attn_impl='auto' throughout (TE has no fp32 CP backend)."""
import os
import pytest

from tests.v5.feature.rl.conftest import rl_configs, run_rl
from tests.v5.feature.rl.test_backends_e2e import _megatron_train_over, _varied_content_reward


def _run_mp(tiny_qwen2_5,
            rl_data,
            tmp_path,
            name,
            *,
            nproc,
            dist_over,
            rl_type='grpo',
            rlhf_over=None,
            reward_over=None):
    """One model-parallel online run: bf16+auto, colocate sampler, content-keyed reward, 2 steps.

    generation_batch_size must be pinned to the dataset size: the derived default exceeds what the
    dataset can fill and the driver would drop every row and train 0 steps.
    """
    rlhf = {'num_generations': 2, 'beta': 0}
    rlhf.update(rlhf_over or {})
    configs = rl_configs(
        rl_type=rl_type,
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / f'out_{name}'),
        backend='megatron',
        nproc=nproc,
        max_steps=2,
        model_over={
            'torch_dtype': 'bfloat16',
            'attn_impl': 'auto'
        },
        train_over=_megatron_train_over(),
        dist_over=dist_over,
        rlhf_over=rlhf,
        reward_over=reward_over or {'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        rollout_over={
            'sampler_mode': 'colocate',
            'generation_batch_size': 4
        },
    )
    return configs, run_rl(configs)


@pytest.mark.slow
@pytest.mark.accel(8)
@pytest.mark.timeout(2400)
def test_grpo_megatron_tp2cp2_sp_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """tp2 x cp2 x sp on 8 ranks (dp=2): forward_backward must dispatch to ALL ranks and train.

    gpg loss + score_centering also exercises the TP vocab-shard gather; the timeout mark turns a
    broken fan-out (NCCL hang) into a bounded failure.
    """
    configs, history = _run_mp(
        tiny_qwen2_5,
        rl_data,
        tmp_path,
        'grpo_tp2cp2_sp',
        nproc=8,
        dist_over={
            'tensor_model_parallel_size': 2,
            'context_parallel_size': 2,
            'sequence_parallel': True
        },
        rlhf_over={
            'loss_type': ['gpg'],
            'score_centering': True,
            'score_centering_top_k': 8,
            'advantage_estimator': 'grpo'
        },
    )
    assert_rl_trained(
        history,
        configs,
        'grpo[megatron-tp2cp2-sp]',
        max_loss=20.0,
        require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1800)
def test_grpo_megatron_cp2_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """cp=2 (dp=1): the RL batch must go through the packed CP path and train.

    CP requires packed/cu_seqlens batches (_cp_needs_packing) with token columns padded to 2*cp
    after collation (pad_cp_batch); an unpacked batch or a skipped pad breaks the CP restore.
    """
    configs, history = _run_mp(
        tiny_qwen2_5,
        rl_data,
        tmp_path,
        'grpo_cp2',
        nproc=2,
        dist_over={'context_parallel_size': 2},
    )
    assert_rl_trained(
        history, configs, 'grpo[megatron-cp2]', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1800)
def test_grpo_megatron_tp2_sp_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """tp=2 + Megatron sequence parallelism (dp=1): the sharded-vocab logps gather must train.

    A missing/misordered gather corrupts the gradient silently or hangs the TP group; the
    content-keyed reward keeps the advantage non-zero so lora_B movement proves back-propagation.
    """
    configs, history = _run_mp(
        tiny_qwen2_5,
        rl_data,
        tmp_path,
        'grpo_tp2_sp',
        nproc=2,
        dist_over={
            'tensor_model_parallel_size': 2,
            'sequence_parallel': True
        },
    )
    assert_rl_trained(
        history, configs, 'grpo[megatron-tp2-sp]', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1800)
def test_grpo_megatron_pp2_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """pp=2 (dp=1): the pipeline schedule trains and the weight sync exports across PP stages.

    The colocate sampler must receive weights gathered from BOTH pipeline stages each step; an
    export reading only the last stage's shards leaves the sampler on stale weights.
    """
    configs, history = _run_mp(
        tiny_qwen2_5,
        rl_data,
        tmp_path,
        'grpo_pp2',
        nproc=2,
        dist_over={'pipeline_model_parallel_size': 2},
    )
    assert_rl_trained(
        history, configs, 'grpo[megatron-pp2]', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(4)
@pytest.mark.timeout(2400)
@pytest.mark.parametrize(
    'name,dist_over', [
        ('tp2_sp', {
            'tensor_model_parallel_size': 2,
            'sequence_parallel': True
        }),
        ('cp2', {
            'context_parallel_size': 2
        }),
        ('pp2', {
            'pipeline_model_parallel_size': 2
        }),
    ],
    ids=['tp2-sp', 'cp2', 'pp2'])
def test_gkd_megatron_teacher_same_layout_trains(tiny_qwen2_5, tiny_qwen2_5_teacher, rl_data, tmp_path,
                                                 assert_rl_trained, name, dist_over):
    """A frozen Megatron teacher shares each student layout and trains through real response logits."""
    configs = rl_configs(
        rl_type='gkd',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / f'out_gkd_{name}'),
        backend='megatron',
        nproc=2,
        max_steps=2,
        model_over={
            'torch_dtype': 'bfloat16',
            'attn_impl': 'auto'
        },
        train_over=_megatron_train_over(),
        dist_over=dist_over,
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
        rollout_over={
            'sampler_mode': 'colocate',
            'generation_batch_size': 4
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, f'gkd[megatron-{name}]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(4)
@pytest.mark.timeout(2400)
def test_gkd_megatron_teacher_ep2_moe_trains(tiny_qwen3_moe, tiny_qwen3_moe_teacher, rl_data, tmp_path,
                                             assert_rl_trained):
    """A frozen Qwen3-MoE teacher shares the student's real EP2 layout and trains."""
    configs = rl_configs(
        rl_type='gkd',
        model=tiny_qwen3_moe,
        model_type='qwen3_moe',
        template='qwen3',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_gkd_ep2_moe'),
        backend='megatron',
        nproc=2,
        max_steps=2,
        model_over={
            'torch_dtype': 'bfloat16',
            'attn_impl': 'auto'
        },
        train_over=_megatron_train_over(),
        dist_over={'expert_model_parallel_size': 2},
        rlhf_over={
            'teacher_model': [tiny_qwen3_moe_teacher],
            'teacher_backend': 'model',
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
            'generation_batch_size': 4
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'gkd[megatron-ep2-moe]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(3)
@pytest.mark.timeout(1800)
def test_ppo_megatron_critic_own_group_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """PPO x megatron: the critic's OWN DeviceGroup (1 rank) beside a dp=2 policy must build and train.

    build_critic must rewrite the placement to the critic's own group (critic_parallel_spec,
    None = single rank); passing the policy's DistributedConfig gives the world-1 critic a dp=2
    mesh and dist.new_group fails. Checks value_loss + train/total_reward and the value_model
    checkpoint beside the policy adapter.
    """
    configs, history = _run_mp(
        tiny_qwen2_5,
        rl_data,
        tmp_path,
        'ppo_critic_group',
        nproc=2,
        dist_over={},
        rl_type='ppo',
    )
    assert_rl_trained(
        history,
        configs,
        'ppo[megatron-critic-group]',
        max_loss=50.0,
        require_keys=('train/total_reward', 'value_loss'))
    value_dir = os.path.join(configs['checkpoint_config'].output_dir, 'checkpoint-final', 'value_model')
    assert os.path.isdir(value_dir), f'ppo: no value_model subdir under checkpoint-final ({value_dir})'
    assert any(f.endswith('.safetensors') for f in os.listdir(value_dir)), \
        f'ppo: value_model checkpoint has no weights: {sorted(os.listdir(value_dir))}'
