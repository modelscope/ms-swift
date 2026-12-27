# Copyright (c) ModelScope Contributors. All rights reserved.
"""Source-args recovery for Megatron LoRA export, and the dummy-base guard in the HF merge path."""
import json
import pytest
import torch
from types import MethodType, SimpleNamespace

from swift.dev.config import ModelConfig
from swift.dev.recipe.export.convert import CheckpointConverter
from swift.dev.recipe.export.mcore_ckpt import load_source_args


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding='utf-8')


def test_load_source_args_reads_adapter_config_hyperparameters(tmp_path):
    _write(
        tmp_path / 'adapter_config.json', {
            'r': 16,
            'lora_alpha': 32,
            'lora_dropout': 0.0,
            'bias': 'none',
            'use_rslora': True,
            'target_modules': ['linear_qkv', 'linear_proj'],
            'modules_to_save': ['embed_tokens'],
        })
    res = load_source_args(str(tmp_path))
    assert res == {
        'lora_rank': 16,
        'lora_alpha': 32,
        'lora_dropout': 0.0,
        'lora_bias': 'none',
        'use_rslora': True,
        'target_modules': ['linear_qkv', 'linear_proj'],
        'modules_to_save': ['embed_tokens'],
    }


def test_load_source_args_keeps_regex_targets_and_keyword_targets_distinct(tmp_path):
    _write(tmp_path / 'adapter_config.json', {'r': 8, 'target_modules': r'^model\.layers\.\d+\.self_attn\..*'})
    assert load_source_args(str(tmp_path)) == {'lora_rank': 8, 'target_regex': r'^model\.layers\.\d+\.self_attn\..*'}

    _write(tmp_path / 'adapter_config.json', {'r': 8, 'target_modules': 'all-linear'})
    assert load_source_args(str(tmp_path)) == {'lora_rank': 8, 'target_modules': 'all-linear'}


def test_load_source_args_prefers_args_json_and_drops_stale_full_mcore_model(tmp_path):
    _write(tmp_path / 'args.json', {'lora_rank': 4, 'tuner_type': 'full', 'mcore_model': '/old/mcore'})
    _write(tmp_path / 'adapter_config.json', {'r': 16, 'lora_alpha': 64, 'target_modules': ['linear_qkv']})
    res = load_source_args(str(tmp_path))
    assert res == {
        'lora_rank': 4,
        'tuner_type': 'full',
        'lora_alpha': 64,
        'target_modules': ['linear_qkv'],
    }

    assert load_source_args(None) == {}
    empty = tmp_path / 'empty'
    empty.mkdir()
    assert load_source_args(str(empty)) == {}


@pytest.mark.parametrize('source_args,expected', [
    ({
        'target_modules': 'all-linear'
    }, ['all-linear']),
    ({
        'target_modules': ['all-linear', 'all-embedding']
    }, ['all-linear', 'all-embedding']),
    ({
        'target_modules': r'^model\.layers\.\d+\.self_attn\..*'
    }, r'^model\.layers\.\d+\.self_attn\..*'),
    ({
        'target_modules': 'all-linear',
        'target_regex': r'^model\.layers\.\d+\.self_attn\..*'
    }, r'^model\.layers\.\d+\.self_attn\..*'),
])
def test_lora_config_from_source_wraps_only_keyword_strings_and_keeps_regex(monkeypatch, source_args, expected):
    from twinkle.model.megatron import MegatronModel

    seen = {}

    def fake_targets(model, target_modules, **kwargs):
        seen['target_modules'] = target_modules
        seen['kwargs'] = kwargs
        return target_modules if isinstance(target_modules, list) else [target_modules]

    monkeypatch.setattr(MegatronModel, 'get_target_modules', staticmethod(fake_targets))
    monkeypatch.setattr(MegatronModel, 'get_modules_to_save', staticmethod(lambda model, modules: list(modules)))

    converter = SimpleNamespace(model_config=ModelConfig(model='m'))
    converter._resolved_task = MethodType(CheckpointConverter._resolved_task, converter)
    config = CheckpointConverter._lora_config_from_source(converter, ['fake-model-chunk'], {
        **source_args,
        'lora_rank': 8,
        'lora_alpha': 16,
        'lora_dropout': 0.0,
    })
    assert seen['target_modules'] == expected
    assert config.r == 8 and config.lora_alpha == 16


def test_streaming_merge_rejects_a_weightless_dummy_base(monkeypatch):
    from swift.dev.recipe.export import merge_lora

    def _fake_load_model_processor(*args, **kwargs):
        return torch.nn.Module(), SimpleNamespace()

    monkeypatch.setattr('swift.dev.builder.load_model_processor', _fake_load_model_processor)
    merge = merge_lora.StreamingLoraMerge(ModelConfig(model='m'), ['/nonexistent/adapter'])
    with pytest.raises(NotImplementedError, match='mcore_adapter'):
        merge.prepare()


def test_streaming_merge_accepts_a_dummy_base_that_has_parameters(monkeypatch):
    """The weightless guard must inspect emptiness, not bool() a multi-element Parameter."""
    from peft import PeftModel

    from swift.dev.recipe.export import merge_lora

    class _ReachedPeft(Exception):
        pass

    def _fake_load_model_processor(*args, **kwargs):
        base = torch.nn.Linear(4, 4)
        base.model_dir = '/nonexistent'
        return base, SimpleNamespace()

    def _fake_from_pretrained(*args, **kwargs):
        raise _ReachedPeft

    monkeypatch.setattr('swift.dev.builder.load_model_processor', _fake_load_model_processor)
    monkeypatch.setattr(PeftModel, 'from_pretrained', _fake_from_pretrained)
    merge = merge_lora.StreamingLoraMerge(ModelConfig(model='m'), ['/nonexistent/adapter'])
    with pytest.raises(_ReachedPeft):
        merge.prepare()
