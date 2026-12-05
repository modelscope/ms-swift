# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from torch import nn

from swift.model.models.qwen import (_build_qwen4_ple_offload_device_map, _HostEmbeddingProxy,
                                     _parse_qwen4_ple_cpu_offload, _pin_qwen4_exp_ple_ngram_on_host,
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
    assert not proxy.state_dict()


@pytest.mark.parametrize('frozen', [False, True])
def test_pin_ple_preserves_trainability(frozen):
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
    ids = torch.tensor([[1, 3, 1]])
    expected = embedding(ids).detach().clone()

    _pin_qwen4_exp_ple_ngram_on_host(model)

    actual = layer.ple.ple_embedding.ngram_embedding
    torch.testing.assert_close(actual(ids), expected)
    assert actual.weight.device.type == 'cpu'
    assert isinstance(actual, _HostEmbeddingProxy) == frozen
    assert actual.weight.requires_grad == (not frozen)
    assert any(p is actual.weight for p in model.parameters()) == (not frozen)
    assert any('ngram_embedding' in key for key in model.state_dict()) == (not frozen)
    if not frozen:
        actual(ids).sum().backward()
        assert actual.weight.grad is not None
        assert actual.weight.grad.abs().sum() > 0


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
    assert '0.weight' not in gathered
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


def _make_fake_qwen4_ple_model(ple_layer_idx: int = 1) -> nn.Module:
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = nn.Linear(4, 4)
    model.model.language_model = nn.Module()
    model.model.language_model.embed_tokens = nn.Embedding(16, 4)

    layers = []
    for idx in range(3):
        layer = nn.Module()
        layer.linear_attn = nn.Linear(4, 4)
        layer.mlp = nn.Linear(4, 4)
        if idx == ple_layer_idx:
            layer.ple = nn.Module()
            layer.ple.key_proj = nn.Linear(4, 4)
            layer.ple.ple_embedding = nn.Module()
            layer.ple.ple_embedding.ngram_embedding = nn.Embedding(8, 4)
            layer.ple.ple_embedding.layer_multipliers = nn.Parameter(torch.ones(4))
            layer.ple.ple_embedding.register_buffer('ngram_heads_offsets', torch.zeros(4, dtype=torch.long))
        layers.append(layer)
    model.model.language_model.layers = nn.ModuleList(layers)
    model.lm_head = nn.Linear(4, 16)
    return model


def test_parse_qwen4_ple_cpu_offload(monkeypatch):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    assert _parse_qwen4_ple_cpu_offload() is None

    monkeypatch.setenv('PLE_CPU_OFFLOAD', '1')
    assert _parse_qwen4_ple_cpu_offload() is True

    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '0')
    assert _parse_qwen4_ple_cpu_offload() is False

    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', 'true')
    assert _parse_qwen4_ple_cpu_offload() is True


def test_build_qwen4_ple_offload_device_map_mutually_exclusive():
    model = _make_fake_qwen4_ple_model(ple_layer_idx=1)
    dmap = _build_qwen4_ple_offload_device_map(model, 'cuda:0')
    assert dmap is not None
    ngram_key = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    assert dmap[ngram_key] == 'cpu'
    assert dmap['model.visual'] == 'cuda:0'
    assert dmap['model.language_model.layers.0'] == 'cuda:0'
    assert dmap['model.language_model.layers.2'] == 'cuda:0'
    assert dmap['model.language_model.layers.1.linear_attn'] == 'cuda:0'
    assert dmap['model.language_model.layers.1.ple.key_proj'] == 'cuda:0'
    assert dmap['model.language_model.layers.1.ple.ple_embedding.layer_multipliers'] == 'cuda:0'
    assert dmap['model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets'] == 'cuda:0'
    assert dmap['lm_head'] == 'cuda:0'
    assert '' not in dmap

    # Every key must be mutually exclusive so accelerate.dispatch_model never moves the CPU table back to GPU.
    keys = list(dmap.keys())
    for k1 in keys:
        for k2 in keys:
            if k1 != k2:
                assert not k2.startswith(f'{k1}.'), f'Overlapping device_map keys: {k1} and {k2}'

    # Every parameter and buffer in the model must be covered by exactly one key.
    for name, _ in list(model.named_parameters()) + list(model.named_buffers()):
        matches = [k for k in keys if name == k or name.startswith(f'{k}.')]
        assert len(matches) == 1, f'Tensor {name} matched {matches}'


def test_qwen4_loader_non_fsdp_ple_cpu_offload(monkeypatch):
    from types import SimpleNamespace
    from unittest import mock

    from swift.model.models.qwen import Qwen2VLLoader, Qwen4ExpLoader

    class FakeModelCls:

        def __new__(cls, config):
            return _make_fake_qwen4_ple_model(ple_layer_idx=1)

    loader = Qwen4ExpLoader.__new__(Qwen4ExpLoader)
    loader.auto_model_cls = FakeModelCls
    config = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[2]))
    captured = {}

    def fake_get_model(self_loader, model_dir, cfg, processor, model_kwargs):
        captured['device_map'] = model_kwargs.get('device_map')
        model = _make_fake_qwen4_ple_model(ple_layer_idx=1)
        model.config = cfg
        model.hf_device_map = model_kwargs.get('device_map')
        return model

    monkeypatch.delenv('ACCELERATE_USE_FSDP', raising=False)
    monkeypatch.delenv('FSDP_VERSION', raising=False)
    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '1')
    monkeypatch.setattr(Qwen2VLLoader, 'get_model', fake_get_model)

    with mock.patch('swift.model.models.qwen._disable_cudnn_sdpa_for_head_dim_256'), \
            mock.patch('swift.model.models.qwen._patch_qwen4_exp_ple_input_ids'), \
            mock.patch('swift.model.models.qwen._patch_qwen4_exp_qsa_indexer_no_grad') as mock_qsa, \
            mock.patch('accelerate.hooks.remove_hook_from_module') as mock_remove_hook:
        model = loader.get_model('/tmp/fake', config, None, {'device_map': 'cuda:0'})

    assert isinstance(captured['device_map'], dict)
    assert captured['device_map']['model.language_model.layers.1.ple.ple_embedding.ngram_embedding'] == 'cpu'
    assert not hasattr(model, 'hf_device_map')
    mock_qsa.assert_called_once()
    mock_remove_hook.assert_called_once_with(model, recurse=True)
    actual = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert isinstance(actual, _HostEmbeddingProxy)
    assert not actual.weight.requires_grad

    # When NGRAM_EMBEDDING_CPU_OFFLOAD is unset, non-FSDP device_map passes through untouched.
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    with mock.patch('swift.model.models.qwen._disable_cudnn_sdpa_for_head_dim_256'), \
            mock.patch('swift.model.models.qwen._patch_qwen4_exp_ple_input_ids'):
        model2 = loader.get_model('/tmp/fake', config, None, {'device_map': 'cuda:0'})
    assert captured['device_map'] == 'cuda:0'
    assert not isinstance(model2.model.language_model.layers[1].ple.ple_embedding.ngram_embedding, _HostEmbeddingProxy)
