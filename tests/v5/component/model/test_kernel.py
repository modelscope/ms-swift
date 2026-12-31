# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import json
import pytest
from types import SimpleNamespace

from swift.dev.cli.sft import parse_sft_configs
from swift.dev.config import DistributedConfig


@pytest.mark.parametrize('args', [['rms_norm', 'swiglu'], ['["rms_norm","swiglu"]']])
def test_kernel_cli_names(args):
    configs = parse_sft_configs(['--model', 'm', '--dataset', 'd', '--load_args', 'false', '--kernels', *args])
    assert configs['model_config'].kernels == ['rms_norm', 'swiglu']


def test_kernel_default(tmp_path):
    from swift.dev.config.validate import _check_kernels

    configs = parse_sft_configs(['--model', 'm', '--dataset', 'd', '--load_args', 'false', '--kernels', 'default'])
    model = configs['model_config']
    assert model.kernels == 'default'
    _check_kernels(model, DistributedConfig(), False)
    path = tmp_path / 'kernels.yaml'
    path.write_text('default')
    configs = parse_sft_configs(['--model', 'm', '--dataset', 'd', '--load_args', 'false', '--kernels', str(path)])
    assert configs['model_config'].kernels == 'default'


def test_kernel_cli_rejects_duplicate_keys():
    with pytest.raises(TypeError, match='Duplicate.*pkg.Norm'):
        parse_sft_configs(['--model', 'm', '--dataset', 'd', '--kernels', '{"pkg.Norm":"a:b","pkg.Norm":"c:d"}'])


def test_kernel_worker_kwargs(monkeypatch, tmp_path):
    from swift.dev.builder import model as builder

    monkeypatch.setattr(builder, '_resolve_model_loader', lambda config: None)
    monkeypatch.setattr(builder, '_build_hf_config', lambda *args: SimpleNamespace(model_type='dummy'))

    def capture(**kwargs):
        return kwargs

    monkeypatch.setattr('swift.dev.model.TransformersModel', capture)
    path = tmp_path / 'kernels.yaml'
    path.write_text('pkg.Layer.forward: worker_only:replacement')
    configs = parse_sft_configs([
        '--model', 'dummy', '--dataset', 'd', '--load_args', 'false', '--kernels',
        str(path), '--use_liger_kernel', 'true', '--liger_kernel_config', '{"rotary":false}'
    ])
    path.unlink()  # Only the driver can read the file.
    model, train = configs['model_config'], configs['train_config']
    kwargs = builder._build_transformers_model(model, DistributedConfig(mode='ray'), train, device_mesh=object())
    assert kwargs['remote_group'] == 'model'
    assert json.loads(json.dumps(kwargs['kernels'])) == {'pkg.Layer.forward': 'worker_only:replacement'}
    assert kwargs['use_liger_kernel'] and kwargs['liger_kernel_config'] == {'rotary': False}
    frozen = builder.frozen_kernel_config(model, train)
    assert frozen.kernels == kwargs['kernels']
    assert frozen.model_kwargs['liger_kernel_config'] == kwargs['liger_kernel_config']
