# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest
from twinkle.utils.loader import WORKER_SETUP_HOOK_ENV, run_worker_setup_hook
from unittest.mock import Mock, patch

from swift.dev.cli.sft import parse_sft_configs
from swift.dev.config import DistributedConfig, process


@pytest.fixture
def megatron_adaptor():
    module = process._load_megatron_adaptor(required=False)
    if module is None:
        pytest.skip('Requires Twinkle with Megatron adaptor support')
    return module


@pytest.mark.parametrize('mode', ['local', 'ray'])
def test_legacy_twinkle(monkeypatch, tmp_path, mode):
    from megatron.core.transformer.enums import AttnBackend

    from swift.dev.builder.model import build_model
    from swift.dev.config import ModelConfig

    missing = ModuleNotFoundError(name='twinkle.utils.megatron_adaptor')
    monkeypatch.setattr(process, 'importlib', Mock(import_module=Mock(side_effect=missing)))
    monkeypatch.setenv(WORKER_SETUP_HOOK_ENV, '')
    cfg = DistributedConfig(backend='megatron', mode=mode, parallel_spec='dp1')
    process._prepare_megatron_adaptor(cfg, True)
    assert not os.environ[WORKER_SETUP_HOOK_ENV]
    with patch('twinkle.Platform.device_prefix', return_value='npu'), \
            patch('swift.dev.builder.model._resolve_model_loader', return_value=None), \
            patch('swift.dev.builder.model._build_hf_config', return_value=Mock()), \
            patch('twinkle.model.megatron.MegatronModel') as model:
        build_model(ModelConfig(model=str(tmp_path), attn_impl='fused'), cfg)
    assert model.call_args.kwargs['attention_backend'] is AttnBackend.fused
    assert 'megatron_adaptor_config' not in model.call_args.kwargs
    cfg.megatron_adaptor_config = {'provider': 'ma'}
    with pytest.raises(ImportError, match='twinkle-kit'):
        process._prepare_megatron_adaptor(cfg, True)


def test_local_adaptor_cli(monkeypatch, megatron_adaptor):
    config = parse_sft_configs([
        '--backend', 'megatron', '--mode', 'local', '--megatron_adaptor_config',
        '{"provider":"ma","gdn_backend":"torch"}'
    ])['distributed_config']
    init = Mock()
    monkeypatch.setattr(megatron_adaptor, 'initialize_megatron_adaptor', init)
    process._prepare_megatron_adaptor(config, True)
    init.assert_called_once_with({'provider': 'ma', 'gdn_backend': 'torch'})


def test_ray_adaptor_only_on_megatron_workers(monkeypatch, megatron_adaptor):
    cfg = DistributedConfig(backend='megatron', mode='ray', megatron_adaptor_config={'provider': 'none'})
    init = Mock()
    monkeypatch.setattr(megatron_adaptor, 'initialize_megatron_adaptor', init)
    monkeypatch.setenv(WORKER_SETUP_HOOK_ENV, '')
    monkeypatch.setenv(process._ADAPTOR_ENV, '')
    for _ in range(2):
        process._prepare_megatron_adaptor(cfg, True)
    assert len(os.environ[WORKER_SETUP_HOOK_ENV].split(',')) == 1
    monkeypatch.setenv('CLUSTER_NAME', 'model')
    monkeypatch.setenv('WORKER_NAME', 'model-TransformersModel-default-0')
    run_worker_setup_hook()
    init.assert_not_called()
    monkeypatch.setenv('WORKER_NAME', 'model-MegatronModel-default-0')
    run_worker_setup_hook()
    init.assert_called_once_with({'provider': 'none'})


@pytest.mark.parametrize('backend,mode', [('hf', 'local'), ('megatron', 'remote')])
def test_reject_unsupported_adaptor(backend, mode):
    cfg = DistributedConfig(backend=backend, mode=mode, megatron_adaptor_config={'provider': 'ma'})
    with pytest.raises(ValueError, match='megatron_adaptor_config'):
        process._prepare_megatron_adaptor(cfg, True)


def test_ray_defers_bridge_and_enum_to_worker(tmp_path, megatron_adaptor):
    from swift.dev.builder.model import build_model
    from swift.dev.config import ModelConfig

    config = DistributedConfig(
        backend='megatron', mode='ray', parallel_spec='dp1', megatron_adaptor_config={'provider': 'ma'})
    with patch('swift.dev.builder.model._resolve_model_loader', return_value=None), \
            patch('swift.dev.builder.model._build_hf_config', return_value=Mock()), \
            patch('swift.dev.builder.model._drop_unsupported_bridge_kwargs', side_effect=AssertionError), \
            patch('twinkle.model.megatron.MegatronModel') as model:
        build_model(ModelConfig(model=str(tmp_path), attn_impl='fused'), config)
    assert model.call_args.kwargs['attention_backend'] == 'fused'
    assert model.call_args.kwargs['megatron_adaptor_config'] == {'provider': 'ma'}
