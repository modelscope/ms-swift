# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unsupported combinations refused at config time (CPU), riding the REAL CLI parser +
process_and_validate_configs (resolve_model=False, create_output_dir=False, no hub, no GPU).
Each refusal must name BOTH knobs and give the remedy; FSDP x CP and liger x trainable_tokens
acceptance are pinned as user rulings, NOT defects.
"""
import dataclasses
import os
import pytest
from unittest.mock import Mock

from swift.dev.cli.rl import parse_rl_configs
from swift.dev.cli.sft import parse_sft_configs
from swift.dev.config import process_and_validate_configs

MODEL = os.path.join(
    os.environ.get('MODELSCOPE_CACHE', os.path.expanduser('~/.cache/modelscope/hub')), 'models', 'Qwen--Qwen3-0.6B',
    'snapshots', 'master')
SFT = ['--model', MODEL, '--load_args', 'false', '--dataset', 'd']
RL = ['--model', 'm', '--load_args', 'false', '--dataset', 'd']
REMOTE = ['--mode', 'remote', '--server_base_url', 'http://127.0.0.1:8000']


def _sft(extra):
    process_and_validate_configs(parse_sft_configs([*SFT, *extra]), resolve_model=False, create_output_dir=False)


def _rl(extra):
    process_and_validate_configs(parse_rl_configs([*RL, *extra]), resolve_model=False, create_output_dir=False)


def test_remote_sft_detects_backend_before_deriving_and_validating_scheduler(monkeypatch):
    from swift.dev.builder import remote

    model = 'Qwen/Qwen3.5-4B'
    get = Mock()
    get.return_value.json.return_value = {
        'supported_models': [{
            'model_name': model,
            'training_backend': 'megatron'
        }],
    }
    monkeypatch.setattr('requests.get', get)
    monkeypatch.setattr(remote, '_served_training_backends', {})
    configs = parse_sft_configs([
        '--model',
        model,
        '--dataset',
        'd',
        '--load_args',
        'false',
        '--tuner',
        'lora',
        *REMOTE,
        '--server_api_key',
        'test-token',
        '--lr_scheduler_type',
        'linear',
        '--lr_decay_iters',
        '10',
    ])

    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)

    assert configs['distributed_config'].backend == 'megatron'
    assert configs['train_config'].lr_decay_style == 'linear'
    assert configs['train_config'].lr_decay_iters == 10
    get.assert_called_once_with(
        'http://127.0.0.1:8000/api/v1/twinkle/get_server_capabilities',
        headers={'Authorization': 'Bearer test-token'},
        timeout=10)


# ── explicit refusals: both knobs named, remedy given ──


def test_trainable_tokens_x_megatron_refused_at_parse():
    with pytest.raises(NotImplementedError) as ei:
        _sft(['--backend', 'megatron', '--tuner', 'trainable_tokens', '--trainable_token_indices', '1', '2'])
    msg = str(ei.value)
    assert 'Megatron' in msg and 'trainable_tokens' in msg
    assert 'full' in msg and 'lora' in msg  # the remedy: the supported tuner set


@pytest.mark.parametrize(('task', 'extra'), [
    ('seq_cls', ['--task_type', 'seq_cls', '--num_labels', '2', '--problem_type', 'single_label_classification']),
    ('reranker', ['--task_type', 'reranker']),
])
def test_trainable_tokens_x_fresh_head_refused(task, extra):
    with pytest.raises(ValueError) as ei:
        _sft(['--tuner', 'trainable_tokens', '--trainable_token_indices', '1', '2', *extra])
    msg = str(ei.value)
    assert 'trainable_tokens' in msg and task in msg
    assert '--tuner lora' in msg  # the remedy


# ── registered findings re-checked against the live tree ──


def test_f2_parallel_spec_cp_refused_on_transformers():
    # _context_parallel_size reads the spec, so parallel_spec cp cannot bypass the backend gate.
    with pytest.raises(ValueError, match=r"parallel_spec='dp1cp2' implies context_parallel_size=2"):
        _sft(['--parallel_spec', 'dp1cp2'])


def test_f1_sampling_replay_x_cp_refused_at_config_time():
    # The refusal fires before a cluster is up (megatron isolates the algorithm gate).
    with pytest.raises(ValueError, match='enable_sampling_replay does not support context parallelism'):
        _rl([
            '--backend', 'megatron', '--context_parallel_size', '2', '--rlhf_type', 'grpo', '--orm', 'accuracy',
            '--enable_sampling_replay', 'true', '--beta', '0'
        ])


def test_f3_liger_x_trainable_tokens_accepted_by_ruling():
    # By user ruling, liger x trainable_tokens runs at runtime -> non-defect, no gate added.
    _sft(['--use_liger_kernel', 'true', '--tuner', 'trainable_tokens', '--trainable_token_indices', '1', '2'])


def test_n1_megatron_fsdp_x_cp_accepted_by_ruling():
    # The FSDP x CP refusal was deleted by user ruling; acceptance must stay.
    _sft(['--backend', 'megatron', '--use_megatron_fsdp', 'true', '--context_parallel_size', '2'])


def test_megatron_cp_x_grpo_and_dpo_accepted():
    # Megatron CP is wired generically; accepting CP2 x GRPO/DPO at config time is correct.
    _rl(['--backend', 'megatron', '--context_parallel_size', '2', '--rlhf_type', 'grpo', '--orm', 'accuracy'])
    _rl(['--backend', 'megatron', '--context_parallel_size', '2', '--rlhf_type', 'dpo'])


# ── remote reward gates, reachable from the real CLI ──


@pytest.mark.parametrize('channel', ['orm', 'prm'])
def test_p2_remote_auxiliary_parallel_spec_refused(channel):
    extra = ['--rlhf_type', 'grpo', '--orm', 'accuracy']
    if channel == 'prm':
        extra += ['--prm', 'format']
    with pytest.raises(ValueError, match=rf'reward_config\.{channel}_parallel_spec'):
        _rl([*REMOTE, *extra, f'--{channel}_parallel_spec', 'dp1'])


def test_p8_remote_frozen_scalar_reward_refused():
    with pytest.raises(ValueError, match='frozen adapter-less reward model'):
        _rl([*REMOTE, '--rlhf_type', 'grpo', '--orm', 'rm-model', '--orm_task_type', 'seq_cls'])


def test_p8_remote_reward_with_adapter_accepted():
    _rl([
        *REMOTE, '--rlhf_type', 'grpo', '--orm', 'rm-model', '--orm_task_type', 'seq_cls', '--orm_adapters', 'rm-lora'
    ])


# ── durable reverse: the spec-CP gate is load-bearing (in-process, pytest-restored) ──


def test_reverse_spec_cp_gate_is_load_bearing(monkeypatch):
    import swift.dev.config.validate as V
    monkeypatch.setattr(V, '_context_parallel_size', lambda dc: dc.context_parallel_size or 1)
    # With the spec bypass restored, transformers + parallel_spec cp2 walks past the backend gate.
    _sft(['--parallel_spec', 'dp1cp2'])
