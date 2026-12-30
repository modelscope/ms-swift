# Copyright (c) ModelScope Contributors. All rights reserved.
"""Config-time refusal of the reward shapes a remote client cannot place or score: an
adapter-less scalar RM (forward_only needs the training handle add_adapter_to_model creates), and a
generative judge on its OWN base (it needs an engine, and the remote client owns no devices). Both
are refused from config alone (the gate mirrors resolve_reward_model's kind decision inside
_check_remote_mode). All rows ride the REAL parsers + process_and_validate_configs
(resolve_model=False, no hub).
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
    with pytest.raises(
            ValueError, match=rf'--mode remote does not support the frozen adapter-less '
            rf'reward model .*--{channel}'):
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
    configs = parse_rl_configs([
        '--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', 'grpo', '--mode', 'ray', '--orm',
        'rm-model', '--orm_task_type', 'seq_cls'
    ])
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)


def test_remote_keeps_plain_rl_without_a_reward_model():
    _validate_rl(['--orm', 'accuracy'])
    _validate_rl(['--orm', 'accuracy', '--prm', 'format'])


def test_remote_refuses_a_generative_judge_on_its_own_base():
    # A judge on another base needs its own engine; initialize_rl_devices returns under remote
    # before any DeviceGroup exists, so the local judge engine cannot be placed at all.
    with pytest.raises(ValueError, match=r'--mode remote does not support the generative judge'):
        _validate_rl(['--orm', 'judge-model', '--orm_task_type', 'causal_lm'])
    # A judge LoRA on ANOTHER base is the same shape: the adapter does not make it placeable.
    with pytest.raises(ValueError, match=r'--mode remote does not support the generative judge'):
        _validate_rl(['--orm', 'judge-model', '--orm_task_type', 'causal_lm', '--orm_adapters', 'judge-lora'])


def test_remote_keeps_a_generative_judge_reusing_the_policy_model():
    # The served form that works: the judge rides the policy sampler, its LoRA mounted per request.
    _validate_rl(['--orm', 'm', '--orm_task_type', 'causal_lm', '--orm_adapters', 'judge-lora'])


def test_remote_keeps_an_api_judge_endpoint():
    _validate_rl(['--orm', 'https://judge.example/v1', '--judge_model', 'vl-judge'])


def test_frozen_reward_gate_predicate_direct():
    # Pins the predicate itself on top of the real-CLI rows above (which prove the call site
    # forwards reward_config).
    from swift.dev.config import ModelConfig, RewardConfig
    from swift.dev.config.validate import _check_remote_reward

    with pytest.raises(ValueError, match='frozen adapter-less'):
        _check_remote_reward(RewardConfig(orm=['rm-model'], orm_task_type=['seq_cls']))
    _check_remote_reward(None)
    _check_remote_reward(RewardConfig(orm=['rm-model'], orm_task_type=['seq_cls'], orm_adapters=['rm-lora']))
    _check_remote_reward(RewardConfig(orm=['accuracy']))
    # No explicit head and no registered family: undecidable from config alone, stays accepted
    # (the same shape test_parallel_layout_guards' frozen-PRM negative rides).
    _check_remote_reward(RewardConfig(prm=['prm-model']))
    # The judge placement half needs the policy's own id to tell reuse from an own-base judge.
    policy = ModelConfig(model='m')
    with pytest.raises(ValueError, match='generative judge'):
        _check_remote_reward(RewardConfig(orm=['other'], orm_task_type=['causal_lm']), policy)
    _check_remote_reward(RewardConfig(orm=['m'], orm_task_type=['causal_lm']), policy)
