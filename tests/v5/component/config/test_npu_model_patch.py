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
def test_skip_non_hf_training_paths(calls, kwargs, monkeypatch):
    # Exercise HF patch selection without installing process-wide Megatron patches on the fake NPU.
    if kwargs.get('backend') == 'megatron':
        adaptor = process._load_megatron_adaptor(required=False)
        if adaptor is not None:
            monkeypatch.setattr(adaptor, 'initialize_megatron_adaptor', lambda config: None)
    configure(**kwargs)
    assert calls == ['plugins']
    assert not os.environ[WORKER_SETUP_HOOK_ENV]


def test_skip_gpu(monkeypatch, calls):
    monkeypatch.setattr(Platform, 'get_platform', lambda: type('GPU', (), {}))
    configure()
    assert calls == ['plugins']
    assert os.environ['SWIFT_ENABLE_NPU_MODEL_PATCH'] == 'False'
