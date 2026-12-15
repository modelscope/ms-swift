# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from twinkle.model.host_embedding import HostEmbedding
from twinkle.model.transformers.strategy import NativeFSDPStrategy
from types import SimpleNamespace

from swift.dev.model.loader.qwen import Qwen4ExpLoader


def _toy_model(meta=False, layer_index=0):
    model = nn.Module()
    model.config = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[layer_index]))
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layer = nn.Module()
    layer.ple = nn.Module()
    layer.ple.ple_embedding = nn.Module()
    embedding = nn.Embedding(8, 3).requires_grad_(False)
    if meta:
        embedding.weight = nn.Parameter(torch.empty(8, 3, device='meta'), requires_grad=False)
    layer.ple.ple_embedding.ngram_embedding = embedding
    layers = [nn.Module() for _ in range(layer_index)] + [layer]
    model.model.language_model.layers = nn.ModuleList(layers)
    return model, layer


def _prepare(model, tmp_path, layer_index=0):
    loader = Qwen4ExpLoader(SimpleNamespace(model_dir=str(tmp_path)))
    strategy = object.__new__(NativeFSDPStrategy)
    loader.prepare_model_for_training(model, strategy)
    table = model.model.language_model.layers[layer_index].ple.ple_embedding.ngram_embedding
    assert isinstance(table, HostEmbedding)
    assert not any('ngram_embedding' in key for key in model.state_dict())
    return table


def _write_checkpoint(tmp_path, keys):
    weight_map = {}
    for i, (key, tensor) in enumerate(keys.items()):
        filename = f'model-{i:05d}.safetensors'
        weight_map[key] = filename
        save_file({key: tensor}, str(tmp_path / filename))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))


def test_native_fsdp_prepare_loads_indexed_host_table(monkeypatch, tmp_path):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    model, _ = _toy_model(meta=True, layer_index=2)
    expected = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    prefix = 'model.language_model.layers.2.ple.ple_embedding.ngram_embedding'
    other = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding'
    _write_checkpoint(
        tmp_path, {
            f'{prefix}.shard_10.weight': expected[3:].clone(),
            f'{other}.shard_0.weight': torch.zeros(8, 3),
            f'{prefix}.shard_9.weight': expected[:3].clone(),
        })

    table = _prepare(model, tmp_path, layer_index=2)
    assert table.weight.device.type == 'cpu'
    torch.testing.assert_close(table.weight, expected)


def test_native_fsdp_prepare_loads_single_file_host_table(monkeypatch, tmp_path):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    model, _ = _toy_model(meta=True)
    expected = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    key = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight'
    save_file({key: expected}, str(tmp_path / 'model.safetensors'))

    table = _prepare(model, tmp_path)
    torch.testing.assert_close(table.weight, expected)


def test_native_fsdp_prepare_does_not_reread_materialized_table(monkeypatch, tmp_path):
    import swift.dev.model.loader._qwen4_exp as ple

    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    model, layer = _toy_model()
    expected = layer.ple.ple_embedding.ngram_embedding.weight.detach().clone()

    def fail_read(*args):
        raise AssertionError('materialized table must not be read again')

    monkeypatch.setattr(ple, '_read_table_from_checkpoint', fail_read)
    table = _prepare(model, tmp_path)
    torch.testing.assert_close(table.weight, expected)


def test_native_fsdp_prepare_dequantizes_fp8_shards(monkeypatch, tmp_path):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    model, _ = _toy_model(meta=True)
    values = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 8
    fp8 = values.to(torch.float8_e4m3fn)
    prefix = 'language_model.layers.0.ple.ple_embedding.ngram_embedding'
    _write_checkpoint(
        tmp_path, {
            f'{prefix}.shard_0.weight': fp8[:4].clone(),
            f'{prefix}.shard_1.weight': fp8[4:].clone(),
            f'{prefix}.weight_scale': torch.tensor(2.0),
        })

    table = _prepare(model, tmp_path)
    torch.testing.assert_close(table.weight, fp8.to(torch.float32) * 2.0)


def test_native_fsdp_prepare_rejects_fp8_without_scale(monkeypatch, tmp_path):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    model, _ = _toy_model(meta=True)
    prefix = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding'
    _write_checkpoint(tmp_path, {f'{prefix}.weight': torch.zeros(8, 3, dtype=torch.float8_e4m3fn)})

    with pytest.raises(RuntimeError):
        _prepare(model, tmp_path)
