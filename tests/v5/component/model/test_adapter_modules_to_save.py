# Copyright (c) ModelScope Contributors. All rights reserved.
"""A seq_cls/reranker head must be listed in LoRA's modules_to_save or it is neither trained
nor saved; both candidate HF head names are listed and peft matches by endswith."""
import pytest
import torch
from twinkle.model.tasks import NATIVE_HEAD_MODULE_NAMES

from swift.dev.builder.adapter import _HEAD_SAVING_TASK_TYPES, _build_adapter_config, _lora_common_kwargs, apply_tuner
from swift.dev.config import ModelConfig, TunerConfig

# --- _lora_common_kwargs: the head-append seam --------------------------------------------------------


def test_seq_cls_appends_both_head_names():
    kwargs = _lora_common_kwargs(TunerConfig(), task_type='seq_cls')
    assert set(NATIVE_HEAD_MODULE_NAMES).issubset(set(kwargs['modules_to_save']))


@pytest.mark.parametrize('task_type', _HEAD_SAVING_TASK_TYPES)
def test_every_head_saving_task_type_appends(task_type):
    kwargs = _lora_common_kwargs(TunerConfig(), task_type=task_type)
    assert set(NATIVE_HEAD_MODULE_NAMES).issubset(set(kwargs['modules_to_save']))


def test_causal_lm_leaves_modules_to_save_unset():
    # The default path: no head, and an empty user list collapses to None (peft's "nothing extra").
    assert _lora_common_kwargs(TunerConfig(), task_type=None)['modules_to_save'] is None
    assert _lora_common_kwargs(TunerConfig(), task_type='causal_lm')['modules_to_save'] is None


def test_generative_reranker_is_excluded():
    # generative_reranker keeps the CausalLM vocab head -- no new module to save.
    assert _lora_common_kwargs(TunerConfig(), task_type='generative_reranker')['modules_to_save'] is None


def test_user_modules_to_save_are_preserved_and_not_duplicated():
    cfg = TunerConfig(modules_to_save=['score', 'embed_tokens'])
    kwargs = _lora_common_kwargs(cfg, task_type='seq_cls')
    saved = kwargs['modules_to_save']
    # 'score' was already there -> not duplicated; 'classifier' added; user's 'embed_tokens' kept.
    assert saved.count('score') == 1
    assert 'classifier' in saved
    assert 'embed_tokens' in saved


def test_cfg_modules_to_save_is_not_mutated():
    cfg = TunerConfig()
    _lora_common_kwargs(cfg, task_type='seq_cls')
    # The list is copied, not mutated, so a reused TunerConfig keeps exactly what the user set.
    assert cfg.modules_to_save == []


# --- _build_adapter_config: the head reaches the built peft config ------------------------------------


def test_lora_config_carries_head():
    config = _build_adapter_config(TunerConfig(), task_type='seq_cls')
    assert set(NATIVE_HEAD_MODULE_NAMES).issubset(set(config.modules_to_save))


def test_lora_config_without_task_type_has_no_head():
    config = _build_adapter_config(TunerConfig())
    assert not config.modules_to_save


def test_adapter_config_carries_head_for_head_tasks():
    """A head task puts the head module into modules_to_save so a fresh head is SAVED with the
    adapter instead of dropping to a random one on reload."""
    config = _build_adapter_config(TunerConfig(tuner='lora'), task_type='reranker')
    assert set(NATIVE_HEAD_MODULE_NAMES).issubset(set(config.modules_to_save))


def test_removed_adalora_tuner_fails_loudly():
    with pytest.raises(NotImplementedError, match='not supported by dev'):
        _build_adapter_config(TunerConfig(tuner='adalora'))


# --- apply_tuner: task_type is threaded to the model's adapter ----------------------------------------


class _RecordingModel:
    """Captures the peft config and the head kwargs handed to add_adapter_to_model."""

    def __init__(self):
        self.config = None
        self.kwargs = None

    def add_adapter_to_model(self, adapter_name, adapter_config, **kwargs):
        self.config = adapter_config
        self.kwargs = kwargs


@pytest.fixture
def tiny_qwen2_config(monkeypatch):
    """The family lookup builds a weightless model from the HF config; a tiny Qwen2 config keeps the
    test off any model download. Qwen2's seq_cls class names its head ``score`` without a bias."""
    from transformers import Qwen2Config

    import swift.dev.builder.model as builder_model

    config = Qwen2Config(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=16,
        vocab_size=32)
    monkeypatch.setattr(builder_model, '_build_hf_config', lambda model_config: config)
    return config


@pytest.mark.parametrize('task_type', ['seq_cls', 'reranker'])
def test_apply_tuner_binds_the_head_and_lists_it_for_saving(task_type, tiny_qwen2_config):
    """The model layer decides whether the head is the model's own or an attached one; swift only
    passes the task and lists the family's native head name in modules_to_save for the native case.
    Exactly that name: vLLM refuses a modules_to_save list naming a module the model lacks."""
    model = _RecordingModel()
    apply_tuner(
        model,
        TunerConfig(),
        task_type=task_type,
        model_config=ModelConfig(model='unused', task_type=task_type, num_labels=3))
    assert model.config.modules_to_save == ['score']
    assert model.kwargs['task'] == task_type
    assert model.kwargs['num_labels'] == 3


def test_apply_tuner_resolves_from_model_config_not_a_model_attribute(tiny_qwen2_config):
    """Reverse verification: a model attribute spelling a DIFFERENT family's head must be ignored.
    Under ray the driver-side remote_class handle never runs the component __init__, so attribute
    probes are absent there; the resolution must ride the ModelConfig standard path alone."""
    from transformers import BertConfig

    model = _RecordingModel()
    model.hf_config = BertConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    apply_tuner(
        model,
        TunerConfig(),
        task_type='seq_cls',
        model_config=ModelConfig(model='unused', task_type='seq_cls', num_labels=3))
    # BertConfig would resolve 'classifier'; the Qwen2 ModelConfig's 'score' must win.
    assert model.config.modules_to_save == ['score']


def test_apply_tuner_ignores_model_head_attribute_when_hf_config_absent(tiny_qwen2_config):
    """fix (5b1196a1c): under ray the driver-side handle has no hf_config and may expose a foreign
    family's head module (megatron ``output_layer``). The head name must still ride the ModelConfig
    standard path ('score'), never a probe of the model's own attributes."""
    import torch

    model = _RecordingModel()
    model.hf_config = None  # the ray handle never ran __init__
    model.output_layer = torch.nn.Linear(8, 3)  # a foreign family's head name on the instance
    apply_tuner(
        model,
        TunerConfig(),
        task_type='seq_cls',
        model_config=ModelConfig(model='unused', task_type='seq_cls', num_labels=3))
    assert model.config.modules_to_save == ['score'], 'must resolve from ModelConfig, not the output_layer attribute'


def test_a8_reverse_attribute_probe_picks_wrong_family(monkeypatch):
    """Reverse control: revert apply_tuner to the pre-fix attribute-preferring resolution (test-local
    source revert, product untouched). A foreign model.hf_config then wins and the wrong family's
    head name lands in modules_to_save -- the forward oracle would flip red."""
    import inspect
    import textwrap

    import swift.dev.builder.adapter as adapter_mod

    src = inspect.getsource(adapter_mod.apply_tuner)
    marker = ('    hf_config = None\n'
              '    if task_type in _HEAD_SAVING_TASK_TYPES and model_config is not None:')
    assert marker in src, 'fix absent from product source; the reverse control cannot be installed'
    old = ('    hf_config = getattr(model, \'hf_config\', None)\n'
           '    if hf_config is None and task_type in _HEAD_SAVING_TASK_TYPES and model_config is not None:')
    namespace = dict(vars(adapter_mod))
    reverted_src = 'from __future__ import annotations\n' + textwrap.dedent(src.replace(marker, old))
    exec(compile(reverted_src, '<reverted apply_tuner>', 'exec'), namespace)
    reverted = namespace['apply_tuner']
    monkeypatch.setattr(adapter_mod, 'apply_tuner', reverted)
    assert adapter_mod.apply_tuner is reverted, 'reverse control not installed'

    from transformers import BertConfig

    model = _RecordingModel()
    model.hf_config = BertConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    adapter_mod.apply_tuner(
        model,
        TunerConfig(),
        task_type='seq_cls',
        model_config=ModelConfig(model='unused', task_type='seq_cls', num_labels=3))
    # The reverted code reads the foreign BertConfig first -> 'classifier', not the Qwen2 'score'.
    assert model.config.modules_to_save == ['classifier'], 'attribute probe must pick the wrong family head'


def test_apply_tuner_seq_cls_requires_num_labels():
    with pytest.raises(ValueError, match='num_labels'):
        apply_tuner(
            _RecordingModel(),
            TunerConfig(),
            task_type='seq_cls',
            model_config=ModelConfig(model='unused', task_type='seq_cls'))


def test_apply_tuner_default_has_no_head():
    model = _RecordingModel()
    apply_tuner(model, TunerConfig())
    assert not model.config.modules_to_save


# --- the head actually survives a reload (Megatron-trained seq_cls LoRA -> transformers) --------
# The config lists every candidate head name (score/classifier/output_layer); peft matches by
# endswith and ignores names the loaded model lacks, so the saved head weight is restored.


class _TinySeqCls(torch.nn.Module):
    """A backbone Linear plus a ``score`` classification head, mirroring the HF seq_cls layout."""

    def __init__(self, hidden=8, num_labels=2):
        super().__init__()
        self.backbone = torch.nn.Linear(hidden, hidden, bias=False)
        self.score = torch.nn.Linear(hidden, num_labels, bias=False)

    def forward(self, x):
        return self.score(self.backbone(x))


def _trained_head_checkpoint(tmp_path, modules_to_save):
    import peft

    torch.manual_seed(0)
    model = _TinySeqCls()
    config = peft.LoraConfig(r=4, lora_alpha=8, target_modules=['backbone'], modules_to_save=modules_to_save)
    peft_model = peft.get_peft_model(model, config)
    # A known "trained" head value distinct from the fresh init.
    trained = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16.0
    head = peft_model.base_model.model.score
    target = head.modules_to_save.default.weight if modules_to_save else head.weight
    with torch.no_grad():
        target.copy_(trained)
    out = str(tmp_path / 'ckpt')
    peft_model.save_pretrained(out)
    return out, trained


def test_seq_cls_head_restored_on_reload(tmp_path):
    import peft

    # The product's head-saving rule for seq_cls (score/classifier/output_layer).
    kwargs = _lora_common_kwargs(TunerConfig(target_modules=['backbone']), task_type='seq_cls')
    ckpt, trained = _trained_head_checkpoint(tmp_path, kwargs['modules_to_save'])
    torch.manual_seed(123)
    fresh = _TinySeqCls()  # a different random head, as a cold transformers-side build would have
    assert not torch.equal(fresh.score.weight, trained)
    reloaded = peft.PeftModel.from_pretrained(fresh, ckpt, adapter_name='default', is_trainable=False)
    live = reloaded.base_model.model.score.modules_to_save.default.weight
    assert torch.equal(live, trained), 'the trained classification head must survive the reload bit-exactly'


def test_head_without_modules_to_save_is_not_restored(tmp_path):
    import peft

    # Reverse control: drop the head from modules_to_save and the reload keeps the fresh random head
    # -- proving the head-saving rule above is load-bearing, not a peft default.
    ckpt, trained = _trained_head_checkpoint(tmp_path, None)
    torch.manual_seed(123)
    fresh = _TinySeqCls()
    fresh_before = fresh.score.weight.detach().clone()
    reloaded = peft.PeftModel.from_pretrained(fresh, ckpt, adapter_name='default', is_trainable=False)
    assert torch.equal(reloaded.base_model.model.score.weight, fresh_before)
    assert not torch.equal(reloaded.base_model.model.score.weight, trained)
