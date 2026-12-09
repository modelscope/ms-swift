# Copyright (c) ModelScope Contributors. All rights reserved.
"""Validate guards: ``_check_micro_batch_order`` (legal orders, policy recipes only, no Megatron),
``micro_batch_config_from`` (adds the dynamic fields iff dynamic_batching=True), and
``_check_rollout_tools``' dead-knob guard (each sandbox kind reads only its own knobs). Every
raise case has a paired legal input that must NOT raise. CPU-only L1.
"""
import pytest

from swift.dev.config import RLConfig, RolloutConfig, TrainConfig
from swift.dev.config.validate import _check_micro_batch_order, _check_rollout_tools
from swift.dev.recipe.batching import micro_batch_config_from


def test_15f1a_bogus_order_raises():
    with pytest.raises(ValueError, match='must be none, descending or ends_small'):
        _check_micro_batch_order(TrainConfig(micro_batch_order='bogus'), RLConfig(rl_type='grpo'), False)


def test_15f1b_non_policy_recipe_raises():
    with pytest.raises(ValueError, match='applied only by the policy recipes'):
        _check_micro_batch_order(
            TrainConfig(micro_batch_order='descending', dynamic_batching=False), RLConfig(rl_type='dpo'), False)


def test_15f1c_megatron_raises():
    with pytest.raises(ValueError, match='Megatron backend'):
        _check_micro_batch_order(TrainConfig(micro_batch_order='descending'), RLConfig(rl_type='grpo'), True)


@pytest.mark.parametrize('order', ['descending', 'ends_small'])
def test_15f1d_policy_transformers_passes(order):
    _check_micro_batch_order(TrainConfig(micro_batch_order=order), RLConfig(rl_type='grpo'), False)
    # reverse contrast: 'none' is accepted even on a non-policy recipe (the default is inert)
    _check_micro_batch_order(TrainConfig(micro_batch_order='none'), RLConfig(rl_type='dpo'), True)


def test_15f1e_micro_batch_config_from():
    assert micro_batch_config_from(TrainConfig(micro_batch_order='descending', per_device_train_batch_size=3)) == {
        'micro_batch_size': 3,
        'micro_batch_order': 'descending'
    }
    dynamic = micro_batch_config_from(
        TrainConfig(
            micro_batch_order='descending',
            per_device_train_batch_size=3,
            dynamic_batching=True,
            max_tokens_per_micro_batch=512,
            packing_algorithm='kk'))
    assert dynamic == {
        'micro_batch_size': 3,
        'micro_batch_order': 'descending',
        'dynamic_batching': True,
        'max_tokens_per_micro_batch': 512,
        'packing_algorithm': 'kk'
    }


def _tools_config(**over):
    return RolloutConfig(tools=['sandbox'], max_turns=4, **over)


def test_15f7_sandbox_env_kwargs_unread_by_default_kind():
    with pytest.raises(ValueError, match=r"does not read \['sandbox_env_kwargs'\]"):
        _check_rollout_tools(_tools_config(sandbox_env_kwargs={'a': 1}), RLConfig(rl_type='grpo'))


def test_15f7_sandbox_env_name_unread_by_default_kind():
    with pytest.raises(ValueError, match='does not read'):
        _check_rollout_tools(_tools_config(sandbox_env_name='x'), RLConfig(rl_type='grpo'))


def test_15f7_openenv_client_reads_name_only():
    _check_rollout_tools(_tools_config(sandbox_kind='openenv_client', sandbox_env_name='x'), RLConfig(rl_type='grpo'))
    # kwargs stay unread even for the client family
    with pytest.raises(ValueError, match='does not read'):
        _check_rollout_tools(
            _tools_config(sandbox_kind='openenv_client', sandbox_env_name='x', sandbox_env_kwargs={'a': 1}),
            RLConfig(rl_type='grpo'))


def test_15f7_openenv_reads_both():
    _check_rollout_tools(
        _tools_config(sandbox_kind='openenv', sandbox_env_name='x', sandbox_env_kwargs={'a': 1}),
        RLConfig(rl_type='grpo'))


def test_15f7_reverse_tools_without_max_turns_raise():
    """The multi-turn gate the dead-knob guard sits behind: tools without max_turns must raise."""
    with pytest.raises(ValueError, match='max_turns'):
        _check_rollout_tools(RolloutConfig(tools=['sandbox']), RLConfig(rl_type='grpo'))
