# Copyright (c) ModelScope Contributors. All rights reserved.
"""AUDIT-1203 A8 / PPO-CRITIC-GROUP: the critic's data preprocessing must use the CRITIC's own
parallel width, not the policy's.

`build_critic` copies DistributedConfig and re-spells the per-axis knobs from
`rl.critic_parallel_spec` (recipe/policy/assembly.py:164-178). Readers other than the mesh builder
consult those knobs: `processor_cp_size` -> `input_processor_kwargs` decides `padding_free`, which
is what the collator actually does to every micro-batch. A policy with `context_parallel_size=2`
and a spec-less (single-rank) critic must therefore preprocess single-path -- `padding_free=False`
-- while the policy itself stays packing/CP.

Oracle: the real `swift.dev.processor.base.processor_cp_size` / `input_processor_kwargs`, run on the
DistributedConfig that `build_critic` hands to `build_model`. The construction boundary is captured
(the same seam test_attn_backend.py uses for MegatronModel kwargs) so no GPU / checkpoint is needed;
nothing about the derivation itself is stubbed.

Reverse-verify: drop the five `value_dist.<axis> = ...` lines in assembly.py (let the policy's sizes
leak) -> case `policy-cp2 / critic-spec-less` goes RED on both padding_free and cp width.
CPU-only.
"""
import pytest

from swift.dev.config import (
    DatasetConfig,
    DistributedConfig,
    ModelConfig,
    RewardConfig,
    RLConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.processor.base import processor_cp_size
from swift.dev.recipe.configs import RecipeConfigs


def _configs(policy_dist, critic_spec):
    return RecipeConfigs(
        model=ModelConfig(model='unused'), template=TemplateConfig(), dataset=DatasetConfig(),
        train=TrainConfig(), distributed=policy_dist, tuner=TunerConfig(tuner='lora'),
        rl=RLConfig(rl_type='ppo', critic_parallel_spec=critic_spec), reward=RewardConfig())


def _capture_critic_dist(configs, device_mesh):
    """Run build_critic's local branch and return (value_dist, processor_kwargs) it produced."""
    from unittest.mock import MagicMock, patch

    from swift.dev.recipe.policy.assembly import build_critic

    value = MagicMock()
    with patch('swift.dev.builder.build_model', return_value=value) as build:
        build_critic(configs, None, 4, device_mesh=device_mesh)
    assert build.call_args is not None, 'build_model was never called for the critic'
    value_dist = build.call_args.args[1]
    kwargs = value.set_processor.call_args.kwargs
    return value_dist, kwargs


@pytest.mark.parametrize('critic_spec,expected_cp,expected_padding_free', [
    (None, 1, False),
    ('dp1', 1, False),
    ('cp2', 2, True),
])
def test_critic_preprocessing_uses_its_own_cp_width(critic_spec, expected_cp, expected_padding_free):
    from twinkle import DeviceMesh

    configs = _configs(
        DistributedConfig(backend='megatron', mode='local', context_parallel_size=2, nproc_per_node=2),
        critic_spec)
    mesh = DeviceMesh.from_spec(critic_spec) if critic_spec else None
    value_dist, kwargs = _capture_critic_dist(configs, mesh)

    assert processor_cp_size(value_dist) == expected_cp
    assert kwargs['padding_free'] is expected_padding_free
    # The policy's own config must not have been mutated in place.
    assert configs.distributed.context_parallel_size == 2


def test_critic_axes_follow_the_critic_spec_not_the_policy():
    from twinkle import DeviceMesh

    configs = _configs(
        DistributedConfig(
            backend='megatron', mode='local', nproc_per_node=4, tensor_model_parallel_size=2,
            context_parallel_size=2, pipeline_model_parallel_size=1),
        'tp2')
    value_dist, _ = _capture_critic_dist(configs, DeviceMesh.from_spec('tp2'))
    assert value_dist.parallel_spec == 'tp2'
    assert value_dist.tensor_model_parallel_size == 2
    assert value_dist.context_parallel_size == 1
    assert value_dist.pipeline_model_parallel_size == 1
    assert value_dist.sequence_parallel is False


def test_spec_less_critic_is_single_rank_even_under_a_wide_policy():
    configs = _configs(
        DistributedConfig(backend='megatron', mode='local', nproc_per_node=4, context_parallel_size=2),
        None)
    value_dist, _ = _capture_critic_dist(configs, None)
    assert value_dist.nproc_per_node == 1
    assert value_dist.parallel_spec == 'dp1'