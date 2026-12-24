# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
import torch
from accelerate import PartialState
from transformers import Trainer
from transformers.trainer_pt_utils import AcceleratorConfig
from unittest.mock import patch

from swift.arguments import RLHFArguments, SftArguments
from swift.model import LLMModelType, MLLMModelType


@pytest.fixture(autouse=True)
def _clean_env():
    with patch.dict(os.environ, SWIFT_SINGLE_DEVICE_MODE='1', WORLD_SIZE='1'):
        for key in ('ACCELERATE_USE_FSDP', 'ACCELERATE_USE_DEEPSPEED', 'FSDP_VERSION', 'MODELSCOPE_API_TOKEN', 'RANK',
                    'LOCAL_RANK'):
            os.environ.pop(key, None)
        yield


def _make_args(tmp_path, *, model_type=MLLMModelType.qwen3_vl, fsdp='fsdp2', steps=4, **kwargs):
    # Resolve real Swift registry metadata without downloading a model or initializing a process group.
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': model_type}), encoding='utf-8')
    cls = RLHFArguments if 'rlhf_type' in kwargs else SftArguments
    return cls(
        model=str(tmp_path),
        model_type=model_type,
        dataset=['unused.jsonl'],
        output_dir=str(tmp_path / 'output'),
        add_version=False,
        report_to=[],
        use_cpu=True,
        fp16=False,
        bf16=False,
        fsdp=fsdp,
        gradient_accumulation_steps=steps,
        **kwargs)


@pytest.mark.parametrize(
    'model_type', [MLLMModelType.qwen4_moe, MLLMModelType.qwen4_exp, MLLMModelType.qwen3_vl, MLLMModelType.pixtral])
def test_multimodal_fsdp2_default(tmp_path, model_type):
    args = _make_args(tmp_path, model_type=model_type)
    config = args.training_args.accelerator_config
    assert config.dispatch_batches is False
    assert config.gradient_accumulation_kwargs == {'sync_each_batch': True}


def test_preserves_configured_state_in_saved_arguments(tmp_path):
    PartialState(cpu=True)
    args = _make_args(tmp_path, accelerator_config={'use_configured_state': True})
    assert args.training_args.accelerator_config.gradient_accumulation_kwargs == {'sync_each_batch': True}
    args.save_args()
    saved = json.loads((tmp_path / 'output' / 'args.json').read_text(encoding='utf-8'))
    assert saved['accelerator_config'] == {'use_configured_state': True}


@pytest.mark.parametrize('version_key', ['fsdp_version', 'version'])
def test_fsdp1_config(tmp_path, version_key):
    fsdp = json.dumps({'fsdp_config': {version_key: 1}})
    args = _make_args(tmp_path, model_type=MLLMModelType.qwen4_moe, fsdp=fsdp)
    assert args.training_args.fsdp_plugin_args['fsdp_version'] == 1
    assert os.environ['FSDP_VERSION'] == '1'
    assert args.training_args.accelerator_config.gradient_accumulation_kwargs is None


@pytest.mark.parametrize('options', [
    {
        'model_type': LLMModelType.qwen3,
        'template': 'qwen3'
    },
    {
        'fsdp': None
    },
    {
        'steps': 1
    },
    {
        'steps': None,
        'per_device_train_batch_size': 16
    },
    {
        'steps': 1,
        'sequence_parallel_size': 2
    },
])
def test_unaffected_configurations(tmp_path, options):
    args = _make_args(tmp_path, **{'model_type': MLLMModelType.qwen4_moe, **options})
    assert args.training_args.accelerator_config.gradient_accumulation_kwargs is None


@pytest.mark.parametrize('options', [
    {
        'steps': None
    },
    {
        'steps': 1,
        'sequence_parallel_size': 2,
        'rlhf_type': 'grpo',
        'num_generations': 2,
        'per_device_train_batch_size': 2
    },
])
def test_derived_accumulation(tmp_path, options):
    args = _make_args(tmp_path, **options)
    assert args.training_args.accelerator_config.gradient_accumulation_kwargs == {'sync_each_batch': True}


def test_deepspeed_ignores_stale_fsdp_env(tmp_path, monkeypatch):
    args = _make_args(tmp_path, fsdp=None)
    args.training_args.deepspeed_plugin = object()
    monkeypatch.setenv('ACCELERATE_USE_FSDP', 'true')
    monkeypatch.setenv('FSDP_VERSION', '2')
    args._init_fsdp2_accelerator_config()
    assert args.training_args.accelerator_config.gradient_accumulation_kwargs is None


@pytest.mark.parametrize('fmt', ['dict', 'json', 'file', 'dataclass'])
@pytest.mark.parametrize('explicit', [None, False, True])
def test_accelerator_config(tmp_path, caplog, fmt, explicit):
    kwargs = {'num_steps': 4}
    if explicit is not None:
        kwargs['sync_each_batch'] = explicit
    config = {'dispatch_batches': True, 'gradient_accumulation_kwargs': kwargs}
    if fmt == 'json':
        config = '  ' + json.dumps(config)
    elif fmt == 'file':
        path = tmp_path / 'accelerator.json'
        path.write_text(json.dumps(config), encoding='utf-8')
        config = str(path)
    elif fmt == 'dataclass':
        config = AcceleratorConfig(**config)

    args = _make_args(tmp_path, steps=1, accelerator_config=config)
    actual = args.training_args.accelerator_config
    assert actual.dispatch_batches is True
    assert actual.gradient_accumulation_kwargs == {'num_steps': 4, 'sync_each_batch': explicit is not False}
    assert ('sync_each_batch=False' in caplog.text) == (explicit is False)
    if explicit is None:
        assert kwargs == {'num_steps': 4}


@pytest.mark.parametrize('explicit, expected_calls', [(None, 0), (False, 1)])
def test_trainer_sync_and_optimizer_cadence(tmp_path, monkeypatch, explicit, expected_calls):

    class TinyModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return {'loss': (self.weight * x).sum()}

    kwargs = {} if explicit is None else {'sync_each_batch': explicit}

    # Resolve the launcher configuration, then exercise the Trainer loop on CPU without a process group.
    with monkeypatch.context() as launcher:
        launcher.setenv('ACCELERATE_USE_FSDP', 'true')
        launcher.setenv('FSDP_VERSION', '2')
        args = _make_args(
            tmp_path,
            fsdp=None,
            steps=2,
            accelerator_config={'gradient_accumulation_kwargs': kwargs},
            dataloader_num_workers=0,
            gradient_checkpointing=False,
            num_train_epochs=1,
            per_device_train_batch_size=1,
            save_strategy='no')
    trainer = Trainer(model=TinyModel(), args=args.training_args, train_dataset=[{'x': 1.}, {'x': 2.}])
    with patch.object(trainer.accelerator, 'no_sync', wraps=trainer.accelerator.no_sync) as no_sync:
        result = trainer.train()
    assert result.global_step == 1
    assert no_sync.call_count == expected_calls
