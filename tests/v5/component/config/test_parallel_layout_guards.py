# Copyright (c) ModelScope Contributors. All rights reserved.
"""Config-time gates for parallel layouts that would otherwise fail mid-run: the CP backend
gate must read parallel_spec too, sampling replay x CP is refused at config time, and remote
mode refuses auxiliary parallel layouts (naming the knob) without over-refusing plain remote RL.
"""
import pytest
from types import SimpleNamespace

from swift.dev.config import DistributedConfig, RewardConfig, RLConfig, TunerConfig
from swift.dev.config.validate import (_check_backend_specific, _check_remote_mode, _check_sampling_replay,
                                       _context_parallel_size)

REMOTE = dict(mode='remote', server_base_url='http://127.0.0.1:8000')


def _configs(**distributed):
    from swift.dev.config import DatasetConfig, ModelConfig, TrainConfig

    return (ModelConfig(model='m'), DatasetConfig(dataset=['d']), TrainConfig(), DistributedConfig(**distributed))


@pytest.mark.parametrize('distributed', [
    dict(backend='hf', parallel_spec='dp1cp2'),
    dict(backend='hf', context_parallel_size=2),
])
def test_transformers_backend_refuses_context_parallelism_however_it_is_spelled(distributed):
    model_config, dataset_config, train_config, dist = _configs(**distributed)
    with pytest.raises(ValueError, match='context_parallel'):
        _check_backend_specific(model_config, dataset_config, train_config, dist, is_megatron=False)
    # The same layout is Megatron's to run.
    _check_backend_specific(model_config, dataset_config, train_config, dist, is_megatron=True)


@pytest.mark.parametrize('distributed', [
    dict(context_parallel_size=2),
    dict(parallel_spec='dp1cp2'),
    dict(context_parallel_size=1, parallel_spec='dp1cp2'),
])
def test_sampling_replay_refuses_context_parallelism_at_config_time(distributed):
    model_config, dataset_config, train_config, dist = _configs(**distributed)
    grpo = RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.0)
    with pytest.raises(ValueError, match='does not support context parallelism'):
        _check_sampling_replay(grpo, None, dist)
    assert _context_parallel_size(dist) == 2
    _check_sampling_replay(grpo, None, DistributedConfig())  # no CP: untouched


def test_sampling_replay_keeps_accepting_a_parallel_spec_without_cp():
    _check_sampling_replay(
        RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.0), None,
        DistributedConfig(parallel_spec='dp2tp2'))


@pytest.mark.parametrize('spelled', [
    {
        'reward_config': RewardConfig(prm=['prm-model'], prm_parallel_spec='dp2')
    },
    {
        'reward_config': RewardConfig(orm=['orm-model'], orm_parallel_spec='dp2')
    },
    {
        'rl_config': RLConfig(rl_type='grpo', ref_parallel_spec='dp2')
    },
    {
        'rl_config': RLConfig(rl_type='grpo', ref_parallel_spec='dp2')
    },
    {
        'rl_config': RLConfig(rl_type='grpo', teacher_model_parallel_spec='dp2')
    },
    {
        'rl_config': RLConfig(rl_type='grpo', teacher_sampler_parallel_spec='dp2')
    },
])
def test_remote_mode_refuses_an_auxiliary_parallel_layout(spelled):
    kwargs = {'rl_config': None, 'reward_config': None, 'tuner_config': None, 'rollout_config': None}
    name = next(iter(spelled))
    kwargs[name] = spelled[name]
    with pytest.raises(ValueError, match=r'--mode remote does not support \[.*' + name):
        _check_remote_mode(DistributedConfig(**REMOTE), **kwargs)


def test_remote_mode_keeps_a_frozen_reward_model_without_a_layout():
    _check_remote_mode(
        DistributedConfig(**REMOTE),
        RLConfig(rl_type='grpo'),
        reward_config=RewardConfig(prm=['prm-model']),
        tuner_config=TunerConfig())


@pytest.mark.parametrize('distributed,expected_dp', [
    ({
        'cards': 2,
        'expert_model_parallel_size': 2
    }, 2),
    ({
        'cards': 4,
        'tensor_model_parallel_size': 2,
        'expert_model_parallel_size': 2
    }, 2),
    ({
        'cards': 4,
        'pipeline_model_parallel_size': 2,
        'expert_model_parallel_size': 2
    }, 2),
    ({
        'cards': 4,
        'context_parallel_size': 2,
        'expert_model_parallel_size': 2
    }, 2),
    ({
        'cards': 4,
        'expert_model_parallel_size': 2,
        'expert_tensor_parallel_size': 2
    }, 4),
    ({
        'cards': 4,
        'pipeline_model_parallel_size': 2,
        'virtual_pipeline_model_parallel_size': 2
    }, 2),
])
def test_non_world_axes_do_not_reduce_the_data_parallel_world(monkeypatch, distributed, expected_dp):
    from twinkle import DeviceMesh

    from swift.dev.builder.teacher import _model_parallel_spec

    # The bare Megatron knobs name no card count: the ray driver takes it from NPROC_PER_NODE.
    dist = DistributedConfig(**{name: value for name, value in distributed.items() if name != 'cards'})
    monkeypatch.setenv('NPROC_PER_NODE', str(distributed['cards']))
    for name in ('WORLD_SIZE', ):
        monkeypatch.delenv(name, raising=False)
    # The layout names no card count; the data-parallel width is the ranks it leaves on ``cards``.
    axes = dist.parallel_axes
    assert 'dp_size' not in axes
    occupied = 1
    for key in ('tp_size', 'pp_size', 'cp_size'):
        occupied *= int(axes.get(key, 1))
    assert distributed['cards'] // occupied == expected_dp
    mesh = DeviceMesh.from_spec(
        _model_parallel_spec(SimpleNamespace(distributed=dist, rl=SimpleNamespace(teacher_model_parallel_spec=None))))
    assert mesh.world_size == distributed['cards']
    assert mesh.mesh.shape[mesh.mesh_dim_names.index('dp')] == expected_dp
