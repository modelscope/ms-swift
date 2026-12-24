# Copyright (c) ModelScope Contributors. All rights reserved.
"""The layout every GPU role takes when the user names none, through the recipe entry point
(initialize_rl_devices: process_configs -> validation -> the placement check)."""
import pytest
from unittest import mock

from swift.dev.recipe.configs import RecipeConfigs


class _Reached(Exception):
    """Raised where the placement check has let the run through."""


_BASE = [
    '--model',
    'm',
    '--load_args',
    'false',
    '--dataset',
    'd',
    '--rlhf_type',
    'grpo',
    '--max_length',
    '512',
    '--orm',
    'accuracy',
]


def _drive(monkeypatch, *extra):
    """Run the real CLI parser up to the placement check; returns the configs once it let the run
    through with two visible cards."""
    import swift.dev.recipe.utils as utils
    from swift.dev.cli.rl import parse_rl_configs
    from swift.dev.recipe.policy.assembly import policy_group_requests

    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', lambda model, **kwargs: model)
    monkeypatch.setattr('swift.dev.utils.torch_utils.visible_device_count', lambda: 2)
    parsed = parse_rl_configs([*_BASE, *extra])
    configs = RecipeConfigs(
        model=parsed['model_config'],
        template=parsed['template_config'],
        dataset=parsed['dataset_config'],
        train=parsed['train_config'],
        distributed=parsed['distributed_config'],
        checkpoint=parsed['checkpoint_config'],
        tuner=parsed['tuner_config'],
        logging=parsed['logging_config'],
        quantize=parsed['quantize_config'],
        megatron=parsed['megatron_config'],
        moe=parsed['moe_config'],
        rl=parsed['rl_config'],
        reward=parsed['reward_config'],
        rollout=parsed['rollout_config'],
        generation=parsed['generation_config'])
    try:
        with mock.patch('swift.dev.recipe.preparation.prepare_template', return_value=(None, object())), \
                mock.patch.object(utils, '_estimate_resource_plan', side_effect=_Reached):
            utils.initialize_rl_devices(configs, group_requests=lambda: policy_group_requests(configs))
    except _Reached:
        return configs
    raise AssertionError('initialize_rl_devices returned before the placement check')


def test_trainer_layout_is_required_without_colocation(monkeypatch):
    """The sampler owns other cards, so the trainer's share of the visible cards cannot be inferred."""
    with pytest.raises(ValueError, match=r'Missing: --parallel_spec \(the trainer\); --sampler_parallel_spec'):
        _drive(monkeypatch)


def test_sampler_layout_is_required_without_colocation(monkeypatch):
    with pytest.raises(ValueError, match=r'Missing: --sampler_parallel_spec \(the sampler\)'):
        _drive(monkeypatch, '--parallel_spec', 'dp2')


def test_colocate_needs_no_written_layout_and_spreads_the_sampler(monkeypatch):
    """Under colocate every role takes the trainer's cards: the trainer falls back to the visible
    devices and the sampler gets one replica per card."""
    configs = _drive(monkeypatch, '--sampler_mode', 'colocate')
    assert configs.distributed.parallel_spec is None and configs.distributed.world_size == 2
    assert configs.rollout.sampler_parallel_spec == 'dp2'
    assert configs.rollout.vllm_data_parallel_size == 2


def test_colocate_keeps_a_written_sampler_layout(monkeypatch):
    configs = _drive(monkeypatch, '--sampler_mode', 'colocate', '--parallel_spec', 'dp2', '--sampler_parallel_spec',
                     'tp2')
    assert configs.rollout.sampler_parallel_spec == 'tp2'
    assert configs.rollout.vllm_tensor_parallel_size == 2 and configs.rollout.vllm_data_parallel_size == 1


def test_colocate_sampler_inherits_trainer_tp_and_derives_dp(monkeypatch):
    configs = _drive(monkeypatch, '--sampler_mode', 'colocate', '--parallel_spec', 'tp2')
    assert configs.rollout.sampler_parallel_spec == 'tp2'
    assert configs.rollout.vllm_tensor_parallel_size == 2 and configs.rollout.vllm_data_parallel_size == 1

    configs = _drive(monkeypatch, '--sampler_mode', 'colocate', '--parallel_spec', 'dp2tp2')
    assert configs.rollout.sampler_parallel_spec == 'tp2dp2'
    assert configs.rollout.vllm_tensor_parallel_size == 2 and configs.rollout.vllm_data_parallel_size == 2


def test_synced_reference_takes_the_policy_layout():
    """One argument lays out the reference: a frozen reference keeps what was written, a synced
    one (paired EMA) inherits the policy's layout, spelled either way."""
    from types import SimpleNamespace

    from swift.dev.config import DistributedConfig, RLConfig
    from swift.dev.recipe.policy.assembly import ref_parallel_spec

    synced = RLConfig(rl_type='grpo', sync_ref_model=True)
    frozen = RLConfig(rl_type='grpo')
    written = DistributedConfig(parallel_spec='tp2')
    knobs = DistributedConfig(mode='local', tensor_model_parallel_size=2)
    assert written.layout_spec == 'tp2' and knobs.layout_spec == 'tp2'
    assert ref_parallel_spec(synced, SimpleNamespace(distributed=written)) == 'tp2'
    assert ref_parallel_spec(synced, SimpleNamespace(distributed=knobs)) == 'tp2'
    # a written layout is the reference's own; validate compares it with the policy's
    assert ref_parallel_spec(
        RLConfig(rl_type='grpo', sync_ref_model=True, ref_parallel_spec='dp2'),
        SimpleNamespace(distributed=written)) == 'dp2'
    assert ref_parallel_spec(frozen, SimpleNamespace(distributed=written)) is None
    assert ref_parallel_spec(RLConfig(rl_type='grpo', ref_parallel_spec='dp2'),
                             SimpleNamespace(distributed=written)) == 'dp2'
