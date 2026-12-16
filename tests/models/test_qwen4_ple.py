# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
import re
import torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from torch import nn
from types import SimpleNamespace

from swift.model.host_state import HostEmbedding, merge_host_state
from swift.model.models._qwen4_ple import attach_host_tables, build_offload_device_map, maybe_offload, parse_cpu_offload
from swift.tuner_plugin.qwen4_ple import prepare_qwen4_ple_model


def test_fsdp2_preset_exports_full_state_dict():
    from accelerate.utils import FullyShardedDataParallelPlugin
    from torch.distributed.fsdp import StateDictType

    config_path = Path(__file__).parents[2] / 'swift/config/fsdp2.json'
    with open(config_path, encoding='utf-8') as f:
        config = json.load(f)['fsdp_config']
    plugin = FullyShardedDataParallelPlugin(**config)
    assert plugin.state_dict_type == StateDictType.FULL_STATE_DICT


@pytest.mark.parametrize('return_dummy_model,expected_calls', [(True, 0), (False, 1)])
def test_fsdp2_only_attaches_host_tables_for_real_model(monkeypatch, return_dummy_model, expected_calls):
    from swift.model import fsdp as fsdp_module
    from swift.model.models import _qwen4_ple as ple
    from swift.model.models import qwen as qwen_module

    calls = []
    monkeypatch.setattr(ple, 'attach_host_tables', lambda model, model_dir: calls.append(model))
    monkeypatch.setattr(fsdp_module, 'apply_patch', lambda: None)
    for name in ('_disable_cudnn_sdpa_for_head_dim_256', '_patch_qwen3_5_linear_attention_sequence_parallel',
                 '_patch_qwen4_exp_qsa_indexer_no_grad', '_patch_qwen4_exp_fsdp2_loading',
                 '_patch_qwen4_exp_ple_input_ids'):
        monkeypatch.setattr(qwen_module, name, lambda *args, **kwargs: None)
    model = object()
    monkeypatch.setattr(qwen_module.Qwen2VLLoader, 'get_model', lambda *args: model)
    monkeypatch.setenv('ACCELERATE_USE_FSDP', 'true')
    monkeypatch.setenv('FSDP_VERSION', '2')
    loader = object.__new__(qwen_module.Qwen4ExpLoader)
    loader.auto_model_cls = object
    loader.return_dummy_model = return_dummy_model
    config = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[0]))

    assert loader.get_model('.', config, None, {}) is model
    assert len(calls) == expected_calls


def test_host_embedding_stays_off_state_dict():
    embedding = nn.Embedding(13, 4, padding_idx=0)
    embedding.requires_grad_(False)
    host = HostEmbedding(embedding)
    ids = torch.tensor([[0, 2, 12, 2]])
    expected = embedding(ids)

    host.to(device='meta', dtype=torch.float64)
    torch.testing.assert_close(host(ids), expected)
    assert host.weight.device.type == 'cpu'
    assert host.weight.dtype == torch.float32
    assert not list(host.parameters())
    assert 'weight' not in host.state_dict()
    assert list(host.collect_host_state()) == ['weight']
    collected = host.collect_host_state('ple.')['ple.weight']
    assert collected.data_ptr() == host.weight.data_ptr()
    assert not collected.requires_grad


def test_host_embedding_cpu_outputs_do_not_alias():
    embedding = nn.Embedding.from_pretrained(torch.arange(24).reshape(8, 3).float())
    host = HostEmbedding(embedding)
    projection = nn.Linear(3, 1, bias=False)
    ids = torch.tensor([0, 1, 2])
    other = torch.tensor([5, 6])

    first = host(ids)
    loss = projection(first).sum() + projection(host(other)).sum()
    torch.testing.assert_close(first, embedding(ids))
    loss.backward()
    expected = embedding(torch.cat([ids, other])).sum(0, keepdim=True)
    torch.testing.assert_close(projection.weight.grad, expected)


def test_host_embedding_staging_can_be_reused_after_inference():
    host = HostEmbedding(nn.Embedding(8, 3).requires_grad_(False))
    with torch.inference_mode():
        host._staging_buffer(4, use_event=False)

    buffer, _ = host._staging_buffer(2, use_event=False)
    ids = torch.tensor([1, 3])
    torch.index_select(host.weight, 0, ids, out=buffer)
    torch.testing.assert_close(buffer, host.weight[ids])


def test_host_embedding_requires_materialized_frozen_table():
    with pytest.raises(ValueError):
        HostEmbedding(nn.Embedding(4, 2))
    embedding = nn.Embedding(4, 2).requires_grad_(False)
    embedding.weight = nn.Parameter(torch.empty(4, 2, device='meta'), requires_grad=False)
    with pytest.raises(ValueError):
        HostEmbedding(embedding)


def _toy_model(frozen: bool, layer_index: int = 0, rows: int = 8):
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layer = nn.Module()
    layer.ple = nn.Module()
    layer.ple.ple_embedding = nn.Module()
    embedding = nn.Embedding(rows, 3)
    embedding.requires_grad_(not frozen)
    layer.ple.ple_embedding.ngram_embedding = embedding
    layers = [nn.Module() for _ in range(layer_index)] + [layer]
    model.model.language_model.layers = nn.ModuleList(layers)
    return model, layer, embedding


def test_parse_cpu_offload(monkeypatch):
    for name in ('NGRAM_EMBEDDING_CPU_OFFLOAD', 'PLE_CPU_OFFLOAD'):
        monkeypatch.delenv(name, raising=False)
    assert parse_cpu_offload() is True
    for raw, expected in (('1', True), ('true', True), ('0', False), ('false', False), ('off', False)):
        monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raw)
        assert parse_cpu_offload() is expected, raw
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD')
    monkeypatch.setenv('PLE_CPU_OFFLOAD', '0')
    assert parse_cpu_offload() is False
    monkeypatch.setenv('PLE_CPU_OFFLOAD', '1')
    assert parse_cpu_offload() is True


def test_build_offload_device_map_is_exclusive_and_complete():
    model, _, _ = _toy_model(frozen=True)
    device_map = build_offload_device_map(model, 'cuda:0')
    assert device_map is not None
    assert '' not in device_map
    assert device_map['model.language_model.layers.0.ple.ple_embedding.ngram_embedding'] == 'cpu'
    assert set(device_map.values()) <= {'cpu', 'cuda:0'}
    tensors = {name for name, _ in model.named_parameters()} | {name for name, _ in model.named_buffers()}
    covered = {name for name in tensors if any(name == key or name.startswith(key + '.') for key in device_map)}
    assert tensors == covered


@pytest.mark.parametrize('env,is_host,requires_grad', [(None, True, False), ('0', False, True), ('1', True, False)])
def test_maybe_offload_semantics(monkeypatch, env, is_host, requires_grad):
    for name in ('NGRAM_EMBEDDING_CPU_OFFLOAD', 'PLE_CPU_OFFLOAD'):
        monkeypatch.delenv(name, raising=False)
    if env is not None:
        monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', env)
    model, layer, embedding = _toy_model(frozen=False)
    ids = torch.tensor([[1, 3, 1]])
    expected = embedding(ids).detach().clone()

    maybe_offload(model)

    actual = layer.ple.ple_embedding.ngram_embedding
    torch.testing.assert_close(actual(ids), expected)
    assert isinstance(actual, HostEmbedding) is is_host
    assert actual.weight.requires_grad is requires_grad
    has_table_key = any('ngram_embedding' in key for key in model.state_dict())
    assert has_table_key is not is_host
    if requires_grad:
        actual(ids).sum().backward()
        assert actual.weight.grad is not None
        assert actual.weight.grad.abs().sum() > 0


def test_maybe_offload_skips_table_flattened_by_partitioner(monkeypatch):
    for name in ('NGRAM_EMBEDDING_CPU_OFFLOAD', 'PLE_CPU_OFFLOAD'):
        monkeypatch.delenv(name, raising=False)
    model, layer, _ = _toy_model(frozen=False)
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.zeros(24))
    maybe_offload(model)
    assert not isinstance(layer.ple.ple_embedding.ngram_embedding, HostEmbedding)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='pinned staging requires CUDA')
def test_host_embedding_matches_embedding_across_sequence_lengths():
    embedding = nn.Embedding(64, 8).requires_grad_(False)
    host = HostEmbedding(embedding)
    for n in (129, 17, 300):
        ids = torch.randint(0, 64, (2, n), device='cuda')
        torch.testing.assert_close(host(ids), embedding(ids.cpu()).cuda())


def test_host_embedding_loads_legacy_checkpoint():
    host = HostEmbedding(nn.Embedding(4, 2).requires_grad_(False))
    expected = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    host.load_state_dict({'weight': expected})
    torch.testing.assert_close(host.weight, expected)


@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('shape,dtype', [((1, 2), torch.float32), ((4, 1), torch.float32), ((4, 2), torch.bfloat16)])
def test_host_embedding_rejects_incompatible_legacy_weight(shape, dtype, strict):
    host = HostEmbedding(nn.Embedding(4, 2, dtype=torch.float32).requires_grad_(False))
    model = nn.Sequential(host)
    original = host.weight.clone()
    # A bare copy_ would silently broadcast the row or column, or cast the dtype.
    with pytest.raises(RuntimeError, match=r'0\.weight: host table'):
        model.load_state_dict({'0.weight': torch.zeros(shape, dtype=dtype)}, strict=strict)
    assert torch.equal(host.weight, original)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_full_save_carries_host_table(tmp_path, checkpointing):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    from swift.trainers.mixin import SwiftMixin

    model = nn.Sequential(nn.Embedding(8, 3), nn.Linear(3, 2))
    expected = model[0].weight.detach().clone()
    model[0].requires_grad_(False)
    model[0] = HostEmbedding(model[0])
    if checkpointing:
        model = checkpoint_wrapper(model)
    gathered = model.state_dict()
    assert '0.weight' not in gathered
    merged = merge_host_state(model, gathered)
    assert '0.weight' not in gathered
    assert torch.equal(merged['0.weight'], expected)

    trainer = SimpleNamespace(
        model=model, args=SimpleNamespace(tuner_type='full', safe_serialization=True, use_flash_ckpt=False))
    SwiftMixin._save_model(trainer, str(tmp_path), gathered)
    restored = load_file(tmp_path / 'model.safetensors')
    ordinary = nn.Sequential(nn.Embedding(8, 3), nn.Linear(3, 2))
    ordinary.load_state_dict(restored, strict=True)
    model[0].weight.zero_()
    model.load_state_dict(restored, strict=True)
    torch.testing.assert_close(ordinary[0].weight, expected)
    torch.testing.assert_close(model[0].weight, expected)


def test_merge_host_state_uses_protocol_not_concrete_type():

    class OtherHostState(nn.Module):

        def collect_host_state(self, prefix=''):
            return {f'{prefix}weight': torch.tensor([1.])}

    model = nn.Sequential(OtherHostState())
    assert torch.equal(merge_host_state(model, {})['0.weight'], torch.tensor([1.]))


def _write_checkpoint(tmp_path, keys):
    weight_map = {}
    for i, (key, tensor) in enumerate(keys.items()):
        filename = f'model-{i:05d}.safetensors'
        weight_map[key] = filename
        save_file({key: tensor}, str(tmp_path / filename))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))


def test_attach_host_tables_reads_target_layer_and_numeric_shard_order(tmp_path):
    model, layer, _ = _toy_model(frozen=True, layer_index=2)
    expected = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    target = 'model.language_model.layers.2.ple.ple_embedding.ngram_embedding'
    other = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding'
    _write_checkpoint(
        tmp_path, {
            f'{target}.shard_10.weight': expected[4:].clone(),
            f'{other}.shard_0.weight': torch.full((8, 3), -1.),
            f'{target}.shard_9.weight': expected[:4].clone(),
        })
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.empty(8, 3, device='meta'))

    assert attach_host_tables(model, str(tmp_path)) == 1
    torch.testing.assert_close(layer.ple.ple_embedding.ngram_embedding.weight, expected)


def test_attach_host_tables_reads_single_file_checkpoint(tmp_path):
    model, layer, _ = _toy_model(frozen=True)
    expected = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    key = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight'
    save_file({key: expected}, str(tmp_path / 'model.safetensors'))
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.empty(8, 3, device='meta'))

    assert attach_host_tables(model, str(tmp_path)) == 1
    torch.testing.assert_close(layer.ple.ple_embedding.ngram_embedding.weight, expected)


def test_attach_host_tables_dequantizes_fp8_shards(tmp_path):
    model, layer, _ = _toy_model(frozen=True)
    values = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 8
    fp8 = values.to(torch.float8_e4m3fn)
    prefix = 'language_model.layers.0.ple.ple_embedding.ngram_embedding'
    _write_checkpoint(
        tmp_path, {
            f'{prefix}.shard_0.weight': fp8[:4].clone(),
            f'{prefix}.shard_1.weight': fp8[4:].clone(),
            f'{prefix}.weight_scale': torch.tensor(2.0),
        })
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.empty(8, 3, device='meta'))

    assert attach_host_tables(model, str(tmp_path)) == 1
    torch.testing.assert_close(layer.ple.ple_embedding.ngram_embedding.weight, fp8.to(torch.float32) * 2.0)


def test_attach_host_tables_rejects_fp8_without_scale(tmp_path):
    model, layer, _ = _toy_model(frozen=True)
    prefix = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding'
    values = torch.zeros(8, 3, dtype=torch.float8_e4m3fn)
    _write_checkpoint(tmp_path, {f'{prefix}.weight': values})
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.empty(8, 3, device='meta'))
    with pytest.raises(ValueError):
        attach_host_tables(model, str(tmp_path))


@pytest.mark.parametrize('checkpoint_rows', [4, 12])
def test_attach_host_tables_rejects_row_mismatch(tmp_path, checkpoint_rows):
    model, layer, _ = _toy_model(frozen=True)
    prefix = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding'
    _write_checkpoint(tmp_path, {f'{prefix}.shard_0.weight': torch.zeros(checkpoint_rows, 3)})
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.empty(8, 3, device='meta'))
    with pytest.raises(ValueError):
        attach_host_tables(model, str(tmp_path))


def test_attach_host_tables_skips_materialized_and_opt_out(tmp_path, monkeypatch):
    model, _, _ = _toy_model(frozen=True)
    assert attach_host_tables(model, str(tmp_path)) == 0

    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '0')
    model, layer, _ = _toy_model(frozen=True)
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.empty(8, 3, device='meta'))
    assert attach_host_tables(model, str(tmp_path)) == 0


@pytest.mark.parametrize('model_type,expected', [('qwen4_exp', True), ('qwen4_moe', True), ('qwen3', False)])
def test_prepare_hook_scoped_to_qwen4_ple_models(monkeypatch, model_type, expected):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    model, layer, _ = _toy_model(frozen=False)
    args = SimpleNamespace(model_type=model_type, tuner_type='lora')
    assert prepare_qwen4_ple_model(args, model) is model
    assert isinstance(layer.ple.ple_embedding.ngram_embedding, HostEmbedding) is expected


def test_prepare_hook_preserves_peft_wrapper(monkeypatch):
    from peft import PeftModel

    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    model, layer, _ = _toy_model(frozen=False)
    wrapper = object.__new__(PeftModel)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    args = SimpleNamespace(model_type='qwen4_exp', tuner_type='lora')

    assert prepare_qwen4_ple_model(args, wrapper) is wrapper
    assert isinstance(layer.ple.ple_embedding.ngram_embedding, HostEmbedding)


def test_helpers_are_no_ops_without_ple():
    plain = nn.Linear(2, 2)
    maybe_offload(plain)
    assert merge_host_state(plain, None) is None
    assert attach_host_tables(plain, '.') == 0


def test_lora_targets_exclude_indexer():
    from swift.pipelines.train.tuner import get_target_modules

    model = nn.Module()
    model.config = SimpleNamespace(model_type='qwen4_exp')
    model.model_meta = SimpleNamespace(
        is_multimodal=True,
        model_arch=SimpleNamespace(language_model=['text'], vision_tower=[], aligner=[], lm_head='lm_head'))
    model.text = nn.Module()
    model.text.indexer = nn.ModuleDict({'key_proj': nn.Linear(3, 3)})
    model.text.ple = nn.ModuleDict({'key_proj': nn.Linear(3, 3), 'value_proj': nn.Linear(3, 3)})
    args = SimpleNamespace(
        model_type='qwen4_exp', target_modules=['all-linear'], freeze_llm=False, freeze_vit=True, freeze_aligner=True)
    for multimodal in (True, False):
        model.model_meta.is_multimodal = multimodal
        pattern = get_target_modules(args, model)
        assert not re.fullmatch(pattern, 'text.indexer.key_proj')
        assert re.fullmatch(pattern, 'text.ple.key_proj')
        assert re.fullmatch(pattern, 'text.ple.value_proj')
