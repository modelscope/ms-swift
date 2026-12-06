# Copyright (c) ModelScope Contributors. All rights reserved.

"""Config-time gates for parallel layouts that used to pass validation and fail mid-run.

PLAN (case | input | expected | failure it kills):
1 cp_via_parallel_spec        | transformers backend, parallel_spec='dp1cp2'                 | refused, naming parallel_spec          | the CP backend gate reads only context_parallel_size, so the spec walks past it and the run crashes mid-training
2 replay_cp_size              | enable_sampling_replay + context_parallel_size=2 (megatron)  | refused at config time                 | the only refusal living in twinkle's first training forward
3 replay_cp_spec              | enable_sampling_replay + parallel_spec='dp1cp2'              | refused at config time                 | the same, spelled the other way
4 replay_without_cp            | enable_sampling_replay + parallel_spec='dp2tp2'              | accepted                               | over-refusing every parallel_spec
5 remote_aux_layout            | mode=remote + prm_parallel_spec='dp2'                        | refused, naming the knob               | a frozen reward model silently placed as a LOCAL ray actor under remote
6 remote_aux_layout_ref       | mode=remote + reference_parallel_spec='dp2'                 | refused                                 | the reference path silently ignoring the spec under remote
7 remote_plain_aux            | mode=remote, no auxiliary layout                              | accepted                                | refusing remote RL altogether
"""
import pytest

from swift.dev.config import DistributedConfig, RewardConfig, RLConfig, TunerConfig
from swift.dev.config.validate import (
    _check_backend_specific,
    _check_remote_mode,
    _check_sampling_replay,
    _context_parallel_size,
)

REMOTE = dict(mode="remote", server_base_url="http://127.0.0.1:8000")


def _configs(**distributed):
    from swift.dev.config import DatasetConfig, ModelConfig, TrainConfig

    return (ModelConfig(model="m"), DatasetConfig(dataset=["d"]), TrainConfig(),
            DistributedConfig(**distributed))


@pytest.mark.parametrize("distributed", [
    dict(backend="hf", parallel_spec="dp1cp2"),
    dict(backend="hf", context_parallel_size=2),
])
def test_transformers_backend_refuses_context_parallelism_however_it_is_spelled(distributed):
    model_config, dataset_config, train_config, dist = _configs(**distributed)
    with pytest.raises(ValueError, match="context_parallel"):
        _check_backend_specific(model_config, dataset_config, train_config, dist, is_megatron=False)
    # The same layout is Megatron's to run.
    _check_backend_specific(model_config, dataset_config, train_config, dist, is_megatron=True)


@pytest.mark.parametrize("distributed", [
    dict(context_parallel_size=2),
    dict(parallel_spec="dp1cp2"),
    dict(context_parallel_size=1, parallel_spec="dp1cp2"),
])
def test_sampling_replay_refuses_context_parallelism_at_config_time(distributed):
    model_config, dataset_config, train_config, dist = _configs(**distributed)
    grpo = RLConfig(rl_type="grpo", enable_sampling_replay=True, beta=0.0)
    with pytest.raises(ValueError, match="does not support context parallelism"):
        _check_sampling_replay(grpo, None, dist)
    assert _context_parallel_size(dist) == 2
    _check_sampling_replay(grpo, None, DistributedConfig())  # no CP: untouched


def test_sampling_replay_keeps_accepting_a_parallel_spec_without_cp():
    _check_sampling_replay(RLConfig(rl_type="grpo", enable_sampling_replay=True, beta=0.0), None,
                           DistributedConfig(parallel_spec="dp2tp2"))


@pytest.mark.parametrize("spelled", [
    {"reward_config": RewardConfig(prm=["prm-model"], prm_parallel_spec="dp2")},
    {"reward_config": RewardConfig(orm=["orm-model"], orm_parallel_spec="dp2")},
    {"rl_config": RLConfig(rl_type="grpo", reference_parallel_spec="dp2")},
    {"rl_config": RLConfig(rl_type="grpo", ref_parallel_spec="dp2")},
    {"rl_config": RLConfig(rl_type="grpo", teacher_parallel_spec="dp2")},
])
def test_remote_mode_refuses_an_auxiliary_parallel_layout(spelled):
    kwargs = {"rl_config": None, "reward_config": None, "tuner_config": None, "rollout_config": None}
    name = next(iter(spelled))
    kwargs[name] = spelled[name]
    with pytest.raises(ValueError, match=r"--mode remote does not support \[.*" + name):
        _check_remote_mode(DistributedConfig(**REMOTE), **kwargs)


def test_remote_mode_keeps_a_frozen_reward_model_without_a_layout():
    _check_remote_mode(DistributedConfig(**REMOTE), RLConfig(rl_type="grpo"),
                       reward_config=RewardConfig(prm=["prm-model"]), tuner_config=TunerConfig())
