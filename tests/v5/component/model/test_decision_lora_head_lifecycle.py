# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression tests for v5 decision LoRA adapter head setup, routing, and checkpoint loading."""
import json
import pytest
import torch
import torch.nn as nn
from types import SimpleNamespace

from swift.dev.builder.adapter import _local_task_head_kwargs
from swift.dev.callback.base import CallbackControl, CallbackState
from swift.dev.callback.decision_checkpoint import DecisionCheckpointCallback
from swift.dev.config import ModelConfig
from swift.dev.model.decision_head import JevVerbalizerHead, LayaHead
from swift.dev.model.loader.decision import (D3Loader, GenericDecisionLoader, H2OLoader, JevLoader, KevLoader,
                                             OmniJevLoader, StartLuxInstantLoader, StartLuxLoader, Thx02Loader)


def _jev_head(bias_val: float = 0.0, head_temp: float = 1.0, temps=(1.0, 1.0, 1.0)):
    head = JevVerbalizerHead(
        bias=[bias_val] * 24,
        verbalizer_ids=list(range(100, 124)),
        ranges={
            'noul': (0, 2),
            'choice': (8, 24),
            'score': (2, 8),
        },
        temperatures={
            'noul': temps[0],
            'choice': temps[1],
            'score': temps[2],
        },
    )
    head.head_temperature = torch.tensor(float(head_temp))
    return head


# --- 1. Transformers LoRA setup vs Megatron rejection -----------------------------------------


@pytest.mark.parametrize('model_type,loader_cls', [
    ('startlux_instant', StartLuxInstantLoader),
    ('thx02', Thx02Loader),
    ('h2o', H2OLoader),
    ('d3', D3Loader),
    ('kev', KevLoader),
    ('omnijev', OmniJevLoader),
])
def test_local_task_head_kwargs_allows_transformers_decision_families(model_type, loader_cls):
    mc = ModelConfig(model='dummy', model_type=model_type, task_type='decision')
    kwargs = _local_task_head_kwargs('decision', mc)
    assert kwargs == {
        'task': 'decision',
        'task_head_loader': (loader_cls.__module__, loader_cls.__name__),
    }


@pytest.mark.parametrize('loader_cls', [
    StartLuxInstantLoader,
    Thx02Loader,
    H2OLoader,
    D3Loader,
    KevLoader,
    OmniJevLoader,
])
def test_megatron_task_head_loader_still_rejects_transformers_only_families(loader_cls):
    loader = object.__new__(loader_cls)
    with pytest.raises(NotImplementedError):
        loader.megatron_task_head_loader()


@pytest.mark.parametrize('loader_cls', [
    JevLoader,
    StartLuxLoader,
    GenericDecisionLoader,
])
def test_megatron_task_head_loader_accepts_supported_families(loader_cls):
    loader = object.__new__(loader_cls)
    assert loader.megatron_task_head_loader() == (loader_cls.__module__, loader_cls.__name__)


@pytest.mark.parametrize('loader_cls', [
    StartLuxInstantLoader,
    Thx02Loader,
    H2OLoader,
    D3Loader,
    KevLoader,
    OmniJevLoader,
])
def test_megatron_build_task_head_rejects_transformers_only_families(loader_cls):
    with pytest.raises(NotImplementedError):
        loader_cls.megatron_build_task_head('/dummy', config=None, processor=None)


@pytest.mark.parametrize('loader_cls', [
    JevLoader,
    StartLuxLoader,
    GenericDecisionLoader,
])
def test_megatron_build_task_head_delegates_to_build_task_head(monkeypatch, loader_cls):
    sentinel = object()
    seen = []

    @classmethod
    def fake_build(cls, model_dir, config, processor):
        seen.append((cls, model_dir, config, processor))
        return sentinel

    monkeypatch.setattr(loader_cls, 'build_task_head', fake_build)
    assert loader_cls.megatron_build_task_head('/model', 'cfg', 'proc') is sentinel
    assert seen == [(loader_cls, '/model', 'cfg', 'proc')]


@pytest.mark.parametrize('loader_cls', [Thx02Loader, H2OLoader, KevLoader, D3Loader])
def test_task_forward_attach_scoring_head_mounts_both_head_aliases(loader_cls):

    class _DummyModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, 2))

        def forward(self, *args, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.zeros(1, 2, 2), hidden_states=[torch.zeros(1, 2, 2)])

    model = _DummyModel()
    head = _jev_head()
    loader = object.__new__(loader_cls)
    loader.attach_scoring_head(model, head)
    assert getattr(model, 'task_head', None) is model.scoring_head
    assert model.scoring_head is not None


# --- 2. Trained task_head.safetensors wins over sidecar scoring_head.safetensors / json -------


def test_task_head_slot_wins_over_stale_scoring_head_and_meta(tmp_path):
    from safetensors.torch import save_file

    trained_bias = torch.linspace(-2.0, 2.0, 24)
    stale_bias = torch.full((24, ), 9.0)
    save_file({'bias': stale_bias}, str(tmp_path / 'scoring_head.safetensors'))
    (tmp_path / 'scoring_head.json').write_text(
        json.dumps({
            'head_type': 'jev',
            'head_temperature': 9.5,
            'temperatures': {
                'noul': 8.0,
                'choice': 8.0,
                'score': 8.0,
            },
        }),
        encoding='utf-8',
    )
    save_file(
        {
            'task_head.bias': trained_bias.clone(),
            'task_head.verbalizer_ids': torch.arange(200, 224),
            'task_head.ranges': torch.tensor([[0, 2], [8, 24], [2, 8]]),
            'task_head.head_temperature': torch.tensor(1.75),
            'task_head.temperatures': torch.tensor([1.25, 0.75, 2.5]),
        },
        str(tmp_path / 'task_head.safetensors'),
    )

    head = _jev_head()
    assert head.load_pretrained(str(tmp_path)) is True
    assert torch.equal(head.bias.detach(), trained_bias)
    assert head.verbalizer_ids.tolist() == list(range(200, 224))
    assert float(head.head_temperature) == pytest.approx(1.75)
    assert head.temperatures.tolist() == pytest.approx([1.25, 0.75, 2.5])


def test_task_head_slot_preserves_non_buffer_json_meta(tmp_path):
    from safetensors.torch import save_file

    trained_head = LayaHead(hidden_size=4, temperatures=[1.2, 1.4, 1.6])
    with torch.no_grad():
        for p in trained_head.parameters():
            p.fill_(0.5)
    slot = {
        f'task_head.{name}': tensor.detach().clone().cpu()
        for name, tensor in list(trained_head.named_parameters()) + list(trained_head.named_buffers())
    }
    save_file(slot, str(tmp_path / 'task_head.safetensors'))
    (tmp_path / 'scoring_head.json').write_text(
        json.dumps({
            'head_type': 'laya',
            'hidden_size': 4,
            'temperatures': [9.0, 9.0, 9.0],
            'temperature_by_options': {
                '2': 1.15,
                '4': 1.35,
            },
        }),
        encoding='utf-8',
    )

    reloaded = LayaHead(hidden_size=4)
    assert reloaded.load_pretrained(str(tmp_path)) is True
    for p in reloaded.parameters():
        assert torch.allclose(p, torch.full_like(p, 0.5))
    assert reloaded.temperature.tolist() == pytest.approx([1.2, 1.4, 1.6])
    assert reloaded.temperature_by_options == {'2': 1.15, '4': 1.35}


def test_decision_checkpoint_callback_metadata_only_passes_dir_unchanged(tmp_path):

    class _Model:

        def __init__(self):
            self.calls = []

        def save_scoring_head_sidecar(self, checkpoint_dir, save_weights=False):
            self.calls.append((checkpoint_dir, save_weights))
            return True

    model = _Model()
    cb = DecisionCheckpointCallback(args=None)
    cb.bind(model, save_weights=False)
    cb.on_save(CallbackState(), CallbackControl(), checkpoint_dir=str(tmp_path))
    cb.on_save(CallbackState(), CallbackControl(), checkpoint_dir='oss://bucket/run/checkpoint-1')
    assert model.calls == [
        (str(tmp_path), False),
        ('oss://bucket/run/checkpoint-1', False),
    ]


def test_checkpoint_stage_saves_scoring_head_metadata_only(tmp_path):
    from swift.dev.webui.components.training import CheckpointStage

    class _Model:

        def __init__(self):
            self.sidecar_calls = []

        def save(self, name, output_dir, save_optimizer=False):
            ckpt = tmp_path / name
            ckpt.mkdir(parents=True, exist_ok=True)
            return str(ckpt)

        def save_scoring_head_sidecar(self, checkpoint_dir, save_weights=True):
            self.sidecar_calls.append((checkpoint_dir, save_weights))
            return True

    model = _Model()
    stage = CheckpointStage('ck', {'name': 'ckpt-1', 'output_dir': str(tmp_path)})
    stage.invoke({'model': model}, [])
    assert model.sidecar_calls == [(str(tmp_path / 'ckpt-1'), False)]


@pytest.mark.parametrize('prefix', ['task_head.', 'scoring_head.'])
def test_extract_head_state_from_full_finetune_single_and_sharded(tmp_path, prefix):
    from safetensors.torch import save_file

    trained_bias = torch.linspace(-1.0, 1.0, 24)
    meta = json.dumps({'head_type': 'jev'})

    single_dir = tmp_path / 'single'
    single_dir.mkdir()
    save_file(
        {
            f'{prefix}bias': trained_bias.clone(),
            'model.embed_tokens.weight': torch.zeros(2, 2),
        },
        str(single_dir / 'model.safetensors'),
    )
    (single_dir / 'scoring_head.json').write_text(meta, encoding='utf-8')
    head_single = _jev_head()
    assert head_single.load_pretrained(str(single_dir)) is True
    assert torch.equal(head_single.bias.detach(), trained_bias)

    sharded_dir = tmp_path / 'sharded'
    sharded_dir.mkdir()
    shard_name = 'model-00001-of-00002.safetensors'
    sharded_key = f'model.{prefix}bias'
    save_file({sharded_key: trained_bias.clone()}, str(sharded_dir / shard_name))
    (sharded_dir / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {
            sharded_key: shard_name,
            'lm_head.weight': 'model-00002.safetensors'
        }}),
        encoding='utf-8',
    )
    (sharded_dir / 'scoring_head.json').write_text(meta, encoding='utf-8')
    head_sharded = _jev_head()
    assert head_sharded.load_pretrained(str(sharded_dir)) is True
    assert torch.equal(head_sharded.bias.detach(), trained_bias)


# --- 3. Custom task_forward dispatchers honor decision_head without leaking it ----------------


def test_thx02_and_h2o_forwards_use_active_decision_head_without_leaking():
    seen_backbone_kwargs = []
    called_heads = []

    class _Backbone(nn.Module):

        def forward(self, *args, **kwargs):
            seen_backbone_kwargs.append(dict(kwargs))
            return SimpleNamespace(last_hidden_state=torch.ones(1, 3, 4))

    class _Host(nn.Module):

        def __init__(self):
            super().__init__()
            self.model = _Backbone()

        def forward(self, *args, **kwargs):
            raise AssertionError('patched forward should intercept')

    class _TagHead(nn.Module):

        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def forward(self, hidden_states, lm_logits, meta):
            called_heads.append(self.tag)
            return self.tag

    base_head = _TagHead('base')
    adapter_head = _TagHead('adapter')

    for loader_cls, forward_fn in (
        (Thx02Loader, Thx02Loader._thx02_forward),
        (H2OLoader, H2OLoader._h2o_forward),
    ):
        host = _Host()
        loader = object.__new__(loader_cls)
        loader._attach_task_forward(host, forward_fn, {'head': base_head})

        seen_backbone_kwargs.clear()
        called_heads.clear()
        out = host(
            decision_meta={'dummy': True},
            decision_head=adapter_head,
            input_ids=torch.zeros(1, 3, dtype=torch.long),
        )
        assert out == 'adapter'
        assert called_heads == ['adapter']
        assert 'decision_head' not in seen_backbone_kwargs[0]

        seen_backbone_kwargs.clear()
        called_heads.clear()
        out_default = host(
            decision_meta={'dummy': True},
            decision_head=None,
            input_ids=torch.zeros(1, 3, dtype=torch.long),
        )
        assert out_default == 'base'
        assert called_heads == ['base']
        assert 'decision_head' not in seen_backbone_kwargs[0]


def test_d3_forward_uses_active_decision_head_without_leaking():
    seen_lm_kwargs = []
    called_heads = []

    class _LM(nn.Module):

        def forward(self, **kwargs):
            seen_lm_kwargs.append(dict(kwargs))
            return SimpleNamespace(last_hidden_state=torch.ones(1, 4, 8))

    class _Host(nn.Module):

        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(language_model=_LM())

        def forward(self, *args, **kwargs):
            raise AssertionError('patched forward should intercept')

    class _TagHead(nn.Module):

        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def forward(self, hidden_states, lm_logits, meta):
            called_heads.append(self.tag)
            return self.tag

    base_head = _TagHead('base')
    adapter_head = _TagHead('adapter')
    host = _Host()
    loader = object.__new__(D3Loader)
    loader._attach_task_forward(host, D3Loader._d3_forward, {'head': base_head})

    out = host(
        decision_meta={'dummy': True},
        decision_head=adapter_head,
        input_ids=torch.zeros(1, 4, dtype=torch.long),
    )
    assert out == 'adapter'
    assert called_heads == ['adapter']
    assert 'decision_head' not in seen_lm_kwargs[0]


def test_kev_forward_and_attach_task_forward_use_active_decision_head():
    seen_origin_kwargs = []
    called_heads = []

    def _origin_forward(*args, **kwargs):
        seen_origin_kwargs.append(dict(kwargs))
        return SimpleNamespace(hidden_states=[torch.ones(1, 3, 4)])

    class _TagHead(nn.Module):

        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def forward(self, hidden_states, lm_logits, meta):
            called_heads.append(self.tag)
            return self.tag

    base_head = _TagHead('base')
    adapter_head = _TagHead('adapter')

    class _Host(nn.Module):

        def forward(self, *args, **kwargs):
            return _origin_forward(*args, **kwargs)

    host = _Host()
    loader = object.__new__(KevLoader)
    loader._attach_task_forward(
        host,
        KevLoader._kev_forward,
        {
            'head': base_head,
            'origin_forward': _origin_forward,
            'backbone_model': host,
        },
    )

    out = host(
        input_ids=torch.zeros(1, 3, dtype=torch.long),
        decision_meta={'dummy': True},
        decision_head=adapter_head,
    )
    assert out == 'adapter'
    assert called_heads == ['adapter']
    assert 'decision_head' not in seen_origin_kwargs[0]
