# Copyright (c) ModelScope Contributors. All rights reserved.
"""megatron and transformers must satisfy the SAME contract outside in-place ``generate``. The DPO
identity-adapter ln2 step-1 loss is the backend-independent oracle; megatron runs use batch 2 so
num_microbatches > 1 (loss-scaling defects are invisible at batch 1). Megatron needs world_size>=2."""
import math
import pytest
from twinkle.data_format import last_assistant_text

from tests.v5.feature.rl.conftest import rl_configs, run_rl

_LN2 = math.log(2.0)

# Megatron: nproc=2 (world>=2), batch >= DP size, optim UNNAMED (naming it trips the _HF_ONLY guard),
# fp32 for cross-bridge comparability; batch 2 gives num_microbatches=2 (multi-microbatch path).
_MEGATRON_NPROC = 2
_MEGATRON_BS = 2


def _megatron_train_over(**extra):
    return {'per_device_train_batch_size': _MEGATRON_BS, **extra}


def _varied_content_reward(trajectories, **kwargs):
    """Deterministic content-keyed ORM reward (char-sum mod 11, scaled to [0,1)); a constant reward
    would give GRPO std=0 -> zero advantage -> no training on the megatron online run."""
    return [float(sum(ord(ch) for ch in last_assistant_text(completion)) % 11) / 11.0 for completion in trajectories]


@pytest.mark.slow
@pytest.mark.accel(2)
def test_backend_equivalence_dpo_identity_ln2(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """DPO's step-1 loss is ln2 on BOTH backends (independent of batch, DP/TP layout and RNG), and both
    really train + persist; agreement to 1e-3 proves the same reference-contrastive objective."""
    losses_by_backend = {}
    for backend in (None, 'megatron'):
        name = backend or 'transformers'
        is_meg = backend == 'megatron'
        configs = rl_configs(
            rl_type='dpo',
            model=tiny_qwen2_5,
            model_type='qwen2',
            template='qwen2_5',
            dataset=rl_data.preference(n=4),
            out_dir=str(tmp_path / f'out_dpo_{name}'),
            backend=backend,
            nproc=_MEGATRON_NPROC if is_meg else 1,
            max_steps=2,
            # fp32 on both so the equivalence is not masked by a wide bf16 tolerance band.
            model_over={'torch_dtype': 'float32'},
            train_over=_megatron_train_over() if is_meg else None,
        )
        history = run_rl(configs)
        losses = assert_rl_trained(history, configs, f'dpo[{name}]', max_loss=2.0)
        assert abs(losses[0] - _LN2) < 1e-3, (
            f'dpo[{name}] step-1 loss {losses[0]:.5f} != ln2 {_LN2:.5f}: the identity-adapter '
            'policy/reference contrast is not cancelling on this backend (backend-specific loss branch, '
            'wrong reduction, or a sharding/microbatch scaling error -- see module docstring)')
        losses_by_backend[name] = losses

    hf, meg = losses_by_backend['transformers'], losses_by_backend['megatron']
    assert abs(hf[0] - meg[0]) < 1e-3, (
        f'backend equivalence violated at step 1: transformers {hf[0]:.5f} vs megatron {meg[0]:.5f} '
        '(both must equal the analytic ln2 for an identity adapter)')


@pytest.mark.slow
@pytest.mark.accel(2)
def test_reward_model_seq_cls_backend_equivalent(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """The ``rm`` (seq_cls num_labels=1 scalar head) model type trains on BOTH backends and persists
    args.json with ``task_type='seq_cls'`` -- the force_load key that keeps ``swift infer`` from
    downgrading the reward head to causal_lm."""
    for backend in (None, 'megatron'):
        name = backend or 'transformers'
        is_meg = backend == 'megatron'
        configs = rl_configs(
            rl_type='rm',
            model=tiny_qwen2_5,
            model_type='qwen2',
            template='qwen2_5',
            dataset=rl_data.preference(n=4),
            out_dir=str(tmp_path / f'out_rm_{name}'),
            backend=backend,
            nproc=_MEGATRON_NPROC if is_meg else 1,
            max_steps=2,
            model_over={'torch_dtype': 'float32'} if is_meg else None,
            train_over=_megatron_train_over() if is_meg else None,
        )
        history = run_rl(configs)
        assert_rl_trained(history, configs, f'rm[{name}]', max_loss=10.0, expect_task_type='seq_cls')


@pytest.mark.slow
@pytest.mark.accel(2)
def test_megatron_moe_dpo_trains(tiny_qwen3_moe, rl_data, tmp_path, assert_rl_trained):
    """A tiny Qwen3-MoE trains with DPO on megatron (MoE is NOT transformers-only): finite loss,
    lora_B moves, self-describing checkpoint under Megatron's parameter layout."""
    configs = rl_configs(
        rl_type='dpo',
        model=tiny_qwen3_moe,
        model_type='qwen3_moe',
        template='qwen3',
        dataset=rl_data.preference(n=4),
        out_dir=str(tmp_path / 'out_moe_megatron'),
        backend='megatron',
        nproc=_MEGATRON_NPROC,
        max_steps=2,
        model_over={'torch_dtype': 'float32'},
        train_over=_megatron_train_over(),
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'dpo[moe-megatron]', max_loss=2.0)


@pytest.mark.slow
@pytest.mark.accel(2)
def test_megatron_grpo_online_rollout_and_weight_sync(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """The ONLINE path (independent vLLM sampler + per-step weight sync) runs on megatron: a sharded
    policy drives a real colocated rollout and takes real policy-gradient steps (approx_kl / clip_ratio
    present, lora_B moved). Exact losses are not compared across backends -- sampled rollouts differ
    by construction."""
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_grpo_megatron'),
        backend='megatron',
        nproc=_MEGATRON_NPROC,
        max_steps=2,
        model_over={'torch_dtype': 'float32'},
        train_over=_megatron_train_over(),
        rlhf_over={'num_generations': 2},
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
        # Pin colocate (the sampler time-shares the trainer's 2 GPUs) and generation_batch_size=4: the
        # derived default batches more rows than the 4-prompt dataset yields, training 0 steps.
        rollout_over={
            'sampler_mode': 'colocate',
            'generation_batch_size': 4
        },
    )
    history = run_rl(configs)
    assert_rl_trained(
        history, configs, 'grpo[megatron]', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))
