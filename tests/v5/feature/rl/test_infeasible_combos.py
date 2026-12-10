# Copyright (c) ModelScope Contributors. All rights reserved.
"""Infeasible RL config combinations must be rejected at validation time, never silently degrade."""
import pytest

from tests.v5.feature.rl.conftest import _force_rl_placement, rl_configs


def _validate_only(configs):
    """Run the production RL config validation and stop before anything is built.

    ``_force_rl_placement`` replicates the CLI argv parser's Ray/vLLM placement forcing (which a
    programmatic caller bypasses) so the validated config matches what ``swift rlhf`` would validate.
    """
    from swift.dev.config import process_and_validate_configs
    _force_rl_placement(configs)
    process_and_validate_configs(configs)


def test_megatron_refuses_in_place_generate():
    """``MegatronModel`` refuses in-place generation instead of approximating it.

    ``generate``/``generate_stream`` raise before touching ``self``, so a bare instance exercises
    the refusal with no GPU/Ray build.
    """
    try:
        from twinkle.model.megatron import MegatronModel
    except Exception as exc:  # megatron-core / transformer-engine absent
        pytest.skip(f'megatron backend not importable in this env: {exc}')
    instance = MegatronModel.__new__(MegatronModel)  # __init__ not run: the refusal never reads self
    for method in ('generate', 'generate_stream'):
        with pytest.raises(NotImplementedError, match='cannot generate in place'):
            getattr(instance, method)()


def test_transformers_sampler_cannot_back_weight_synced_rollout(tiny_qwen2_5, rl_data, tmp_path):
    """An in-process transformers sampler cannot back an online-RL rollout (no weight sync).

    TransformersSampler has no CheckpointEngineMixin, so per-step policy->sampler weight sync is
    impossible; setting it must fail loudly. ``orm`` is set so the reward-channel prerequisite is met
    and the sampler guard is the one that fires.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=2),
        out_dir=str(tmp_path / 'out_sampler'),
        max_steps=1,
        reward_over={'orm': ['accuracy']},
        rollout_over={'rollout_sampler': 'transformers'},
    )
    with pytest.raises(ValueError, match='cannot back an online-RL rollout'):
        _validate_only(configs)


def test_colocate_async_overlap_rejected(tiny_qwen2_5, rl_data, tmp_path):
    """An overlapping async regime on a colocated sampler is refused (cannot overlap one device).

    ``rollout_importance_sampling_mode`` and ``orm`` are set so the off-policy and reward-channel
    guards pass first, isolating the colocate rejection.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=2),
        out_dir=str(tmp_path / 'out_colocate_async'),
        max_steps=1,
        reward_over={'orm': ['accuracy']},
        rollout_over={
            'async_mode': 'one_step_off',
            'sampler_mode': 'colocate'
        },
        rlhf_over={'rollout_importance_sampling_mode': 'token_truncate'},
    )
    with pytest.raises(ValueError, match='needs the sampler on its own GPUs'):
        _validate_only(configs)


def test_async_grpo_requires_importance_sampling(tiny_qwen2_5, rl_data, tmp_path):
    """Async GRPO without ``rollout_importance_sampling_mode`` is refused (off-policy uncorrected).

    GRPO trains on raw sampled tokens, so any staleness > 0 needs the IS correction (GRPO-specific;
    PPO's clipped surrogate already bounds the update). ``sampler_mode='disaggregated'`` and ``orm``
    are set so the colocate and reward-channel guards do not fire first.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=2),
        out_dir=str(tmp_path / 'out_async_noIS'),
        max_steps=1,
        reward_over={'orm': ['accuracy']},
        rollout_over={
            'async_mode': 'one_step_off',
            'sampler_mode': 'disaggregated'
        },
    )
    with pytest.raises(ValueError, match='requires off-policy correction'):
        _validate_only(configs)
