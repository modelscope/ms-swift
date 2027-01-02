# Copyright (c) ModelScope Contributors. All rights reserved.
"""The critic's preprocessing must use the critic's own parallel width from rl.critic_parallel_spec,
not the policy's (processor_cp_size decides padding_free); CPU-only."""
import pytest

from swift.dev.config import (DatasetConfig, DistributedConfig, ModelConfig, RewardConfig, RLConfig, TemplateConfig,
                              TrainConfig, TunerConfig)
from swift.dev.processor.base import processor_cp_size
from swift.dev.recipe.configs import RecipeConfigs


def _configs(policy_dist, critic_spec):
    return RecipeConfigs(
        model=ModelConfig(model='unused'),
        template=TemplateConfig(),
        dataset=DatasetConfig(),
        train=TrainConfig(),
        distributed=policy_dist,
        tuner=TunerConfig(tuner='lora'),
        rl=RLConfig(rl_type='ppo', critic_parallel_spec=critic_spec),
        reward=RewardConfig())


def _capture_critic_dist(configs, device_mesh):
    """Run build_critic's local branch and return (value_dist, processor_kwargs) it produced."""
    from transformers import Qwen2Config
    from unittest.mock import MagicMock, patch

    from swift.dev.recipe.policy.assembly import build_critic

    value = MagicMock()
    # The critic is a seq_cls head task: apply_tuner resolves the family's native head name from
    # the ModelConfig through the builder's standard config path. Isolate that resolution (the
    # fixture model id is 'unused'); this test is about the parallel axes, not the head name.
    tiny_config = Qwen2Config(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=16,
        vocab_size=32)
    with patch('swift.dev.builder.build_model', return_value=value) as build, \
            patch('swift.dev.builder.model._build_hf_config', return_value=tiny_config):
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
        DistributedConfig(backend='megatron', mode='local', context_parallel_size=2, parallel_spec='dp1cp2'),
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
            backend='megatron',
            mode='local',
            parallel_spec='dp1tp2cp2',
            tensor_model_parallel_size=2,
            context_parallel_size=2,
            pipeline_model_parallel_size=1), 'tp2')
    value_dist, _ = _capture_critic_dist(configs, DeviceMesh.from_spec('tp2'))
    assert value_dist.parallel_spec == 'tp2'
    # The effective layout is parallel_axes (parallel_spec is the single declaration since the
    # unified layout resolution); the raw per-axis fields still carry the policy's copy and are
    # no reader's source of truth.
    axes = value_dist.parallel_axes
    assert axes.get('tp_size', 1) == 2
    assert axes.get('cp_size', 1) == 1
    assert axes.get('pp_size', 1) == 1
    assert not axes.get('sequence_parallel')


def test_spec_less_critic_is_single_rank_even_under_a_wide_policy():
    configs = _configs(
        DistributedConfig(backend='megatron', mode='local', parallel_spec='dp2cp2', context_parallel_size=2), None)
    value_dist, _ = _capture_critic_dist(configs, None)
    assert value_dist.world_size == 1
    assert value_dist.parallel_spec == 'dp1'
