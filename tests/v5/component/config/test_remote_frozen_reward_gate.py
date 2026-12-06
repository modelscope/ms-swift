# Copyright (c) ModelScope Contributors. All rights reserved.

"""P8 / H10(e): the config-time refusal of a served frozen (adapter-less) scalar reward model.

The runtime crash (V3, live RM-only twinkle-server): RewardSpec.kind='scalar' + mode=remote +
no adapter -> _build_frozen_reward_model never calls add_adapter_to_model -> RewardModel.score
-> forward_only -> twinkle_client _training_values raises "Create this training with
add_adapter_to_model on this object before using it." (ForwardOnlyRequest inherits
TrainingRequest's required training_id/adapter_name). The gate mirrors the scalar half of
resolve_reward_model from config alone, inside _check_remote_mode.

PLAN (case | input | expected | failure it kills):
1 remote_frozen_orm        | remote + orm rm-model orm_task_type seq_cls      | refused | the deep runtime crash
2 remote_frozen_prm        | remote + prm prm-model prm_task_type reranker    | refused | same crash, process channel
3 remote_frozen_family     | remote + orm Qwen2.5-Math-PRM-7B (is_reward)     | refused | registry-inferred scalar head
4 remote_frozen_model_type | remote + orm rm-model orm_model_type qwen2_reward| refused | explicit family knob spelling
5 remote_frozen_infer      | infer remote + orm rm-model task_type seq_cls    | refused | synthesis surface dodging gate
6 remote_rm_with_adapter   | case 1 + orm_adapters <lora>                     | accepted| over-refusing working RM
7 remote_rule_only         | remote + orm accuracy                            | accepted| over-refusing rule-only ORM
8 remote_sampler_reuse     | infer remote + prm_adapters <lora>, no model id  | accepted| over-refusing reuse judge
9 local_ray_frozen_rm      | mode=local/ray + case 1                          | accepted| a gate that is not remote-only
10 remote_plain_rl         | remote, no reward model                          | accepted| refusing remote RL altogether
11 remote_generative_judge | remote + orm judge-model task_type causal_lm     | accepted| over-refusing a gen judge

All rows ride the REAL parsers + process_and_validate_configs (resolve_model=False, no hub):
P2's lesson was that a direct-gate UT stays green while the real CLI path is broken.
"""
import pytest

from swift.dev.cli.infer import parse_infer_configs
from swift.dev.cli.rl import parse_rl_configs
from swift.dev.config import process_and_validate_configs

REMOTE = ['--mode', 'remote', '--server_base_url', 'http://127.0.0.1:8000']
BASE = ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', 'grpo', *REMOTE]


def _validate_rl(extra):
    configs = parse_rl_configs([*BASE, *extra])
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)


def _validate_infer(extra):
    configs = parse_infer_configs(['--model', 'm', '--load_args', 'false', *REMOTE, *extra])
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)


@pytest.mark.parametrize(('extra', 'channel'), [
    (['--orm', 'rm-model', '--orm_task_type', 'seq_cls'], 'orm'),
    (['--orm', 'accuracy', '--prm', 'prm-model', '--prm_task_type', 'reranker'], 'prm'),
    (['--orm', 'Qwen/Qwen2.5-Math-PRM-7B'], 'orm'),
    (['--orm', 'rm-model', '--orm_model_type', 'qwen2_reward'], 'orm'),
])
def test_remote_refuses_a_frozen_adapter_less_scalar_reward_model(extra, channel):
    with pytest.raises(ValueError, match=rf"--mode remote does not support the frozen adapter-less "
                       rf"reward model .*--{channel}"):
        _validate_rl(extra)


def test_remote_refuses_a_frozen_scalar_rm_on_the_synthesis_surface():
    with pytest.raises(ValueError, match=r"frozen adapter-less reward model 'rm-model'"):
        _validate_infer(['--orm', 'rm-model', '--orm_task_type', 'seq_cls'])


def test_remote_keeps_a_reward_model_with_an_adapter():
    # The working path: _build_frozen_reward_model attaches the LoRA (add_adapter_to_model),
    # which creates the training handle forward_only needs.
    _validate_rl(['--orm', 'rm-model', '--orm_task_type', 'seq_cls', '--orm_adapters', 'rm-lora'])


def test_remote_keeps_rule_only_orm():
    _validate_rl(['--orm', 'accuracy'])


def test_remote_keeps_the_sampler_reuse_judge():
    # No model id in the channel: the lone adapter entry means "reuse the sampler as a judge"
    # (the synthesis spelling resolve_channel resolves); no served forward model exists.
    _validate_infer(['--prm_adapters', 'judge-lora'])


def test_ray_keeps_a_frozen_adapter_less_rm():
    # dev RL always runs on ray; the frozen model is built in-process there, handle included.
    configs = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd',
                                '--rlhf_type', 'grpo', '--mode', 'ray',
                                '--orm', 'rm-model', '--orm_task_type', 'seq_cls'])
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)


def test_remote_keeps_plain_rl_without_a_reward_model():
    _validate_rl(['--orm', 'accuracy'])
    _validate_rl(['--orm', 'accuracy', '--prm', 'format'])


def test_remote_keeps_a_generative_judge():
    # A causal_lm judge scores through a sampler engine, never through forward_only.
    _validate_rl(['--orm', 'judge-model', '--orm_task_type', 'causal_lm'])


def test_frozen_reward_gate_predicate_direct():
    # The Q04-1 meta-test names every raising guard; this pins the predicate itself on top of
    # the real-CLI rows above (which prove the call site forwards reward_config).
    from swift.dev.config import RewardConfig
    from swift.dev.config.validate import _check_remote_frozen_reward

    with pytest.raises(ValueError, match='frozen adapter-less'):
        _check_remote_frozen_reward(RewardConfig(orm=['rm-model'], orm_task_type=['seq_cls']))
    _check_remote_frozen_reward(None)
    _check_remote_frozen_reward(RewardConfig(orm=['rm-model'], orm_task_type=['seq_cls'],
                                             orm_adapters=['rm-lora']))
    _check_remote_frozen_reward(RewardConfig(orm=['accuracy']))
    # No explicit head and no registered family: undecidable from config alone, stays accepted
    # (the same shape test_parallel_layout_guards' frozen-PRM negative rides).
    _check_remote_frozen_reward(RewardConfig(prm=['prm-model']))
