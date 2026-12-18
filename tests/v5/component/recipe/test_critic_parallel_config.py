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
    assert value_dist.tensor_model_parallel_size == 2
    assert value_dist.context_parallel_size == 1
    assert value_dist.pipeline_model_parallel_size == 1
    assert value_dist.sequence_parallel is False


def test_spec_less_critic_is_single_rank_even_under_a_wide_policy():
    configs = _configs(
        DistributedConfig(backend='megatron', mode='local', parallel_spec='dp2cp2', context_parallel_size=2), None)
    value_dist, _ = _capture_critic_dist(configs, None)
    assert value_dist.world_size == 1
    assert value_dist.parallel_spec == 'dp1'


def test_critic_fsdp_inherits_overrides_and_can_be_disabled():
    policy = DistributedConfig(backend='hf', mode='ray', fsdp='fsdp2', fsdp_config={'repeat': 1})
    configs = _configs(policy, None)
    value_dist, _ = _capture_critic_dist(configs, None)
    assert value_dist.fsdp == 'fsdp2' and value_dist.fsdp_config == {'repeat': 1}

    configs.rl.critic_fsdp = 'custom.json'
    value_dist, _ = _capture_critic_dist(configs, None)
    assert value_dist.fsdp == 'custom.json' and value_dist.fsdp_config == {'repeat': 1}

    configs.rl.critic_fsdp = 'none'
    value_dist, _ = _capture_critic_dist(configs, None)
    assert value_dist.fsdp is None and value_dist.fsdp_config is None


def test_critic_fsdp_explicit_override_clears_inherited_deepspeed():
    policy = DistributedConfig(backend='hf', mode='ray', deepspeed='zero2')
    configs = _configs(policy, None)
    configs.rl.critic_fsdp = 'fsdp2'
    value_dist, _ = _capture_critic_dist(configs, None)
    assert value_dist.fsdp == 'fsdp2' and value_dist.deepspeed is None
