# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest
from twinkle.utils import Platform
from twinkle.utils.loader import WORKER_SETUP_HOOK_ENV, run_worker_setup_hook

from swift.dev.config import DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig, TrainConfig, process
from swift.dev.utils.plugin import PluginRegistry


@pytest.fixture
def calls(monkeypatch):
    events = []
    monkeypatch.setenv('SWIFT_ENABLE_NPU_MODEL_PATCH', 'False')
    monkeypatch.setenv(WORKER_SETUP_HOOK_ENV, '')
    monkeypatch.setattr(Platform, 'get_platform', lambda: type('NPU', (), {}))
    monkeypatch.setattr(process, '_apply_npu_patches',
                        lambda: events.append(os.environ['SWIFT_ENABLE_NPU_MODEL_PATCH']))
    monkeypatch.setattr(PluginRegistry, 'load_configured', lambda config: events.append('plugins'))
    return events


def configure(mode='local', backend=None, training=True, liger=False, **kwargs):
    process.process_configs(
        ModelConfig(model='dummy', **kwargs),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(use_liger_kernel=liger),
        DistributedConfig(mode=mode, backend=backend, parallel_spec='dp1'),
        training=training)


@pytest.mark.parametrize('kwargs,expected', [
    ({}, 'True'),
    (dict(backend='hf', model_kwargs=dict(kernels=[])), 'True'),
    ({
        'enable_kernel': True
    }, 'False'),
    ({
        'liger': True
    }, 'False'),
    ({
        'model_kwargs': {
            'kernels': ['rms_norm']
        }
    }, 'False'),
    ({
        'model_kwargs': {
            'use_liger_kernel': True
        }
    }, 'False'),
])
def test_npu_patches_before_plugins(calls, kwargs, expected):
    configure(**kwargs)
    # The original entry point still installs environment and FSDP patches with the model switch off.
    assert calls == [expected, 'plugins']
    assert not os.environ[WORKER_SETUP_HOOK_ENV]


@pytest.mark.parametrize('kernels,expected', [([], 'True'), (['rms_norm'], 'False')])
def test_ray_model_workers(monkeypatch, calls, kernels, expected):
    for _ in range(2):
        configure(mode='ray', model_kwargs={'kernels': kernels})
    calls.clear()
    for cluster in ('model', 'ref', 'critic', 'teacher_0', 'teacher_12', 'prm_0', 'prm_12', 'reward_0', 'reward_12'):
        monkeypatch.setenv('CLUSTER_NAME', cluster)
        monkeypatch.setenv('WORKER_NAME', f'{cluster}-TransformersModel-test-0')
        run_worker_setup_hook()
        assert calls == [expected], cluster
        calls.clear()


def test_ray_skip_non_model_workers(monkeypatch, calls):
    configure(mode='ray')
    calls.clear()
    for cluster in ('sampler', 'sampler_teacher_0', 'rollout', 'control', 'env', 'teacher_', 'prm_x', 'reward_0_extra'):
        monkeypatch.setenv('CLUSTER_NAME', cluster)
        monkeypatch.setenv('WORKER_NAME', f'{cluster}-TransformersModel-test-0')
        run_worker_setup_hook()
        assert not calls, cluster


@pytest.mark.parametrize('worker', ['vLLMSampler', 'SGLangSampler', 'TransformersSampler'])
def test_ray_skip_generative_reward(monkeypatch, calls, worker):
    configure(mode='ray')
    calls.clear()
    monkeypatch.setenv('CLUSTER_NAME', 'reward_0')
    monkeypatch.setenv('WORKER_NAME', f'reward_0-{worker}-test-0')
    run_worker_setup_hook()
    assert not calls


@pytest.mark.parametrize(
    'kwargs',
    [dict(training=False),
     dict(mode='remote', backend='hf'),
     dict(backend='megatron'),
     dict(backend='unsloth')])
def test_skip_non_hf_training_paths(calls, kwargs):
    configure(**kwargs)
    assert calls == ['plugins']
    assert not os.environ[WORKER_SETUP_HOOK_ENV]


def test_skip_gpu(monkeypatch, calls):
    monkeypatch.setattr(Platform, 'get_platform', lambda: type('GPU', (), {}))
    configure()
    assert calls == ['plugins']
    assert os.environ['SWIFT_ENABLE_NPU_MODEL_PATCH'] == 'False'


@pytest.mark.parametrize('enabled', [True, False])
def test_hy4_fp8_with_optional_model_kernels(monkeypatch, enabled):
    import torch
    from types import SimpleNamespace
    from unittest.mock import Mock

    from swift.model import npu_patch
    from swift.model.npu_patch import env, fsdp, hy_v4_flash

    original = Mock()
    hy4 = SimpleNamespace(_fp8_round_trip=original)
    monkeypatch.setattr(hy_v4_flash, 'import_optional_module', lambda name: hy4)
    monkeypatch.setattr(npu_patch, '_APPLIED', False)
    monkeypatch.setenv('SWIFT_ENABLE_NPU_MODEL_PATCH', str(enabled))
    monkeypatch.setattr(env, 'apply_patch', Mock())
    monkeypatch.setattr(fsdp, 'apply_patch', Mock())
    model = Mock()
    monkeypatch.setattr(npu_patch, 'model', model, raising=False)
    npu_patch.apply_all_patches()
    wrapped = hy4._fp8_round_trip
    npu_patch.apply_all_patches()
    assert hy4._fp8_round_trip is wrapped
    assert model.apply_patch.call_count == int(enabled)

    npu = Mock()
    monkeypatch.setattr(torch, 'npu', npu, raising=False)
    assert wrapped(torch.ones(1)) is original.return_value
    npu.get_device_name.assert_not_called()
    x = SimpleNamespace(device=SimpleNamespace(type='npu'))
    npu.get_device_name.return_value = 'Ascend950'
    assert wrapped(x) is original.return_value
    npu.get_device_name.return_value = 'Ascend910_9382'
    emulate = Mock()
    monkeypatch.setattr(hy_v4_flash, '_emulate_fp8_round_trip', emulate)
    assert wrapped(x) is emulate.return_value
    emulate.assert_called_once_with(x)


def test_hy4_fp8_rounding_and_gradient():
    import torch

    from swift.model.npu_patch.hy_v4_flash import _emulate_fp8_round_trip

    # Include ties on both sides of the smallest normal and vary the per-vector scale.
    row = torch.tensor([448, -432, 1.0625, -1.1875, 2**-10, -3 * 2**-10, 2**-6, 0], dtype=torch.bfloat16)
    x = torch.stack([row, row / 4, torch.zeros_like(row)]).requires_grad_()
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / torch.finfo(torch.float8_e4m3fn).max
    expected = (x.detach() / scale).to(torch.float8_e4m3fn).to(x.dtype) * scale
    actual = _emulate_fp8_round_trip(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.arange(x.numel(), dtype=x.dtype).reshape_as(x)
    actual.backward(grad)
    torch.testing.assert_close(x.grad, grad, rtol=0, atol=0)


def test_hy4_without_fp8_helper(monkeypatch):
    from types import SimpleNamespace

    from swift.model.npu_patch import hy_v4_flash

    module = SimpleNamespace()
    monkeypatch.setattr(hy_v4_flash, 'import_optional_module', lambda name: module)
    hy_v4_flash.apply_patch()
    assert not hasattr(module, '_fp8_round_trip')
