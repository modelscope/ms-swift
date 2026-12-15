# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from torch import nn

from swift.model.models.qwen import (_build_qwen4_exp_ple_offload_device_map, _HostEmbeddingProxy,
                                     _parse_qwen4_exp_ple_cpu_offload, _pin_qwen4_exp_ple_ngram_on_host,
                                     _restore_qwen4_exp_ple_state_dict)


def test_host_embedding_stays_on_cpu():
    embedding = nn.Embedding(13, 4, padding_idx=0)
    embedding.requires_grad_(False)
    proxy = _HostEmbeddingProxy(embedding)
    ids = torch.tensor([[0, 2, 12, 2]])
    expected = embedding(ids)

    proxy.to(device='meta', dtype=torch.float64)
    torch.testing.assert_close(proxy(ids), expected)
    assert proxy.weight.device.type == 'cpu'
    assert proxy.weight.dtype == torch.float32
    assert not list(proxy.parameters())
    assert 'weight' in proxy.state_dict()  # save/export paths must keep the table


def test_host_embedding_cpu_outputs_survive_reuse():
    embedding = nn.Embedding.from_pretrained(torch.arange(24).reshape(8, 3).float())
    proxy = _HostEmbeddingProxy(embedding)
    projection = nn.Linear(3, 1, bias=False)
    ids = torch.tensor([0, 1, 2])
    other = torch.tensor([5, 6])

    first = proxy(ids)
    loss = projection(first).sum() + projection(proxy(other)).sum()
    torch.testing.assert_close(first, embedding(ids))
    loss.backward()
    expected = embedding(torch.cat([ids, other])).sum(0, keepdim=True)
    torch.testing.assert_close(projection.weight.grad, expected)


def test_host_embedding_staging_can_be_reused_after_inference():
    proxy = _HostEmbeddingProxy(nn.Embedding(8, 3).requires_grad_(False))
    with torch.inference_mode():
        proxy._staging_buffer(4, use_event=False)

    # Exercise the same out= write as accelerator lookups without requiring a GPU.
    buffer, _ = proxy._staging_buffer(2, use_event=False)
    ids = torch.tensor([1, 3])
    torch.index_select(proxy.weight, 0, ids, out=buffer)
    torch.testing.assert_close(buffer, proxy.weight[ids])


def _toy_model(frozen: bool):
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layer = nn.Module()
    layer.ple = nn.Module()
    layer.ple.ple_embedding = nn.Module()
    embedding = nn.Embedding(8, 3)
    embedding.requires_grad_(not frozen)
    layer.ple.ple_embedding.ngram_embedding = embedding
    model.model.language_model.layers = nn.ModuleList([layer])
    return model, layer, embedding


def test_parse_ple_cpu_offload(monkeypatch):
    for name in ('NGRAM_EMBEDDING_CPU_OFFLOAD', 'PLE_CPU_OFFLOAD'):
        monkeypatch.delenv(name, raising=False)
    assert _parse_qwen4_exp_ple_cpu_offload() is True  # on by default
    for raw, expected in (('1', True), ('true', True), ('0', False), ('false', False), ('off', False)):
        monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raw)
        assert _parse_qwen4_exp_ple_cpu_offload() is expected, raw
    # deprecated alias still honoured, so an explicit 0 is not flipped to the default
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD')
    monkeypatch.setenv('PLE_CPU_OFFLOAD', '0')
    assert _parse_qwen4_exp_ple_cpu_offload() is False
    monkeypatch.setenv('PLE_CPU_OFFLOAD', '1')
    assert _parse_qwen4_exp_ple_cpu_offload() is True


def test_build_ple_offload_device_map_is_exclusive_and_complete():
    model, _, _ = _toy_model(frozen=True)
    device_map = _build_qwen4_exp_ple_offload_device_map(model, 'cuda:0')
    assert device_map is not None
    # an overlapping root entry would drag the table back onto the accelerator
    assert '' not in device_map
    assert device_map['model.language_model.layers.0.ple.ple_embedding.ngram_embedding'] == 'cpu'
    assert set(device_map.values()) <= {'cpu', 'cuda:0'}
    tensors = {name for name, _ in model.named_parameters()} | {name for name, _ in model.named_buffers()}
    covered = {name for name in tensors if any(name == key or name.startswith(key + '.') for key in device_map)}
    assert tensors == covered


@pytest.mark.parametrize(
    'env,frozen,is_proxy,requires_grad',
    [
        (None, False, True, False),  # unset: offload even a trainable table, freezing it
        (None, True, True, False),
        ('0', False, False, True),  # explicit opt-out keeps it on the accelerator
        ('0', True, False, False),
        ('1', False, True, False),
        ('1', True, True, False),
    ])
def test_pin_ple_semantics(monkeypatch, env, frozen, is_proxy, requires_grad):
    for name in ('NGRAM_EMBEDDING_CPU_OFFLOAD', 'PLE_CPU_OFFLOAD'):
        monkeypatch.delenv(name, raising=False)
    if env is not None:
        monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', env)
    model, layer, embedding = _toy_model(frozen)
    ids = torch.tensor([[1, 3, 1]])
    expected = embedding(ids).detach().clone()

    _pin_qwen4_exp_ple_ngram_on_host(model)

    actual = layer.ple.ple_embedding.ngram_embedding
    torch.testing.assert_close(actual(ids), expected)
    assert isinstance(actual, _HostEmbeddingProxy) is is_proxy
    assert actual.weight.requires_grad is requires_grad
    assert any('ngram_embedding' in key for key in model.state_dict())
    if requires_grad:
        actual(ids).sum().backward()
        assert actual.weight.grad is not None
        assert actual.weight.grad.abs().sum() > 0


def test_pin_skips_table_flattened_by_partitioner(monkeypatch):
    for name in ('NGRAM_EMBEDDING_CPU_OFFLOAD', 'PLE_CPU_OFFLOAD'):
        monkeypatch.delenv(name, raising=False)
    model, layer, _ = _toy_model(frozen=False)
    # DeepSpeed zero.Init() replaces the weight with a 1-D flat shard
    layer.ple.ple_embedding.ngram_embedding.weight = nn.Parameter(torch.zeros(24))
    _pin_qwen4_exp_ple_ngram_on_host(model)
    # left untouched rather than wrapped into an unusable proxy
    assert not isinstance(layer.ple.ple_embedding.ngram_embedding, _HostEmbeddingProxy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='pinned staging requires CUDA')
def test_proxy_matches_embedding_across_sequence_lengths():
    """Grow, reuse, then grow again -- the staging buffer and its event must stay correct."""
    embedding = nn.Embedding(64, 8).requires_grad_(False)
    proxy = _HostEmbeddingProxy(embedding)
    for n in (129, 17, 300):
        ids = torch.randint(0, 64, (2, n), device='cuda')
        torch.testing.assert_close(proxy(ids), embedding(ids.cpu()).cuda())


def test_cache_check_rejects_wrong_dtype(tmp_path):
    """A cache written under another dtype must fail validation so it is rebuilt."""
    from safetensors.torch import save_file

    from swift.model.models.qwen import _check_qwen4_exp_ple_ngram_cache

    path = str(tmp_path / 'ple.safetensors')
    save_file({'weight': torch.zeros(4, 2, dtype=torch.float32)}, path, metadata={'source_fingerprint': 'x'})
    with pytest.raises(ValueError, match='shape or dtype'):
        _check_qwen4_exp_ple_ngram_cache(path, 'x', torch.zeros(4, 2, dtype=torch.bfloat16))
    _check_qwen4_exp_ple_ngram_cache(path, 'x', torch.zeros(4, 2, dtype=torch.float32))


def test_sync_cache_skips_when_offload_disabled(monkeypatch, tmp_path):
    """`=0` must not export a 38 GiB cache nobody will read."""
    import swift.model.models.qwen as qwen

    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '0')
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    monkeypatch.setattr(qwen, 'is_dist', lambda: True)
    monkeypatch.setattr(qwen, 'get_dist_setting', lambda: (0, 0, 8, 8))
    exported = []
    monkeypatch.setattr(qwen, '_export_qwen4_exp_ple_ngram_cache', lambda *a: exported.append(a))

    qwen._sync_qwen4_exp_ple_ngram_cache(nn.Module(), str(tmp_path))
    assert exported == []


@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('shape', [(1, 3), (8, 1)])
def test_host_embedding_rejects_broadcastable_checkpoint(shape, strict):
    model = nn.Sequential(_HostEmbeddingProxy(nn.Embedding(8, 3).requires_grad_(False)))
    original = model[0].weight.clone()
    with pytest.raises(RuntimeError, match=r'size mismatch for 0\.weight'):
        model.load_state_dict({'0.weight': torch.zeros(shape)}, strict=strict)
    torch.testing.assert_close(model[0].weight, original)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_full_checkpoint_restores_host_table(tmp_path, checkpointing):
    from safetensors.torch import load_file
    from types import SimpleNamespace

    from swift.trainers.mixin import SwiftMixin

    model = nn.Sequential(nn.Embedding(8, 3), nn.Linear(3, 2))
    expected = model[0].weight.detach().clone()
    model[0].requires_grad_(False)
    model[0] = _HostEmbeddingProxy(model[0])
    if checkpointing:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
        model = checkpoint_wrapper(model)
    gathered = model.state_dict()
    state = _restore_qwen4_exp_ple_state_dict(model, gathered)
    assert '0.weight' in gathered  # the proxy contributes its table to state_dict
    assert state['0.weight'].data_ptr() == model[0].weight.data_ptr()
    assert state['0.weight'].device.type == 'cpu'
    model.model_meta = SimpleNamespace(model_type='qwen4_exp')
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


@pytest.mark.parametrize('is_main_process', [True, False])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_fsdp2_load_skips_host_table(monkeypatch, is_main_process, checkpointing):
    from types import SimpleNamespace

    import swift.model.fsdp as swift_fsdp

    embedding = nn.Embedding(8, 3).requires_grad_(False)
    layer = nn.Sequential(_HostEmbeddingProxy(embedding), nn.BatchNorm1d(3))
    proxy = layer[0]
    expected = proxy.weight.detach().clone()
    ptr = proxy.weight.data_ptr()
    if checkpointing:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
        layer = checkpoint_wrapper(layer, preserve_rng_state=False)
    model = nn.Sequential(layer)
    full_sd = dict(model.state_dict()) if is_main_process else {}
    model.to('meta')

    broadcasted = []

    def fake_load(accelerator, target, sd, cpu_offload=False):
        sharded = target.state_dict()
        assert not any(k.endswith('0.weight') for k in sharded)
        target.load_state_dict(sharded, assign=True)
        return target

    monkeypatch.setattr(swift_fsdp, '_original_fsdp2_load_full_state_dict', fake_load)
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda t, src=0, **kw: broadcasted.append(tuple(t.shape)))
    accelerator = SimpleNamespace(is_main_process=is_main_process, device=torch.device('cpu'))

    swift_fsdp._patched_fsdp2_load_full_state_dict(accelerator, model, full_sd)

    assert (8, 3) not in broadcasted
    assert len(broadcasted) == 5  # BatchNorm1d parameters and buffers
    assert proxy.weight.device.type == 'cpu'
    assert proxy.weight.data_ptr() == ptr
    torch.testing.assert_close(proxy.weight, expected)
    assert any(k.endswith('0.weight') for k in model.state_dict())  # restored once the hook is removed


def test_skip_buffer_sync_prefix_and_wrappers():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    from swift.model.fsdp import _skip_buffer_sync

    proxy = _HostEmbeddingProxy(nn.Embedding(4, 2).requires_grad_(False))
    assert _skip_buffer_sync(proxy, 'weight', '')
    assert _skip_buffer_sync(proxy, 'p.weight', 'p.')

    compiled = nn.Module()
    compiled._orig_mod = proxy
    assert _skip_buffer_sync(compiled, 'weight', '')

    wrapped = nn.Sequential(checkpoint_wrapper(proxy, preserve_rng_state=False), nn.Linear(2, 2))
    assert _skip_buffer_sync(wrapped, '0.weight', '')
    assert _skip_buffer_sync(wrapped, '0._checkpoint_wrapped_module.weight', '')
    assert _skip_buffer_sync(wrapped, 'pre.0._checkpoint_wrapped_module.weight', 'pre.')
    assert not _skip_buffer_sync(wrapped, '1.weight', '')
    assert not _skip_buffer_sync(wrapped, 'missing.weight', '')


def test_lora_targets_exclude_indexer():
    import re
    from types import SimpleNamespace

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
