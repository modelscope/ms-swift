# Copyright (c) ModelScope Contributors. All rights reserved.
"""Merging a seq_cls adapter whose trained head rides task_head.safetensors into a model that
builds its own classification head: the rows go into that head, so the merged dir stays a
standard ``*ForSequenceClassification``.
"""
import inspect
import os
import pytest
import textwrap
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import ParamWrapper
from safetensors.torch import load_file, save_file
from transformers import PretrainedConfig, PreTrainedModel
from types import SimpleNamespace

import swift.dev.model as devmodel
import swift.dev.recipe.export.merge_lora as merge_lora_mod
from swift.dev.config import ModelConfig, TunerConfig
from swift.dev.recipe.export.merge_lora import Merger, _restore_trained_head


def _sidecar(tmp_path, **tensors):
    path = str(tmp_path / 'task_head.safetensors')
    save_file(tensors, path)
    return path


def _native_head(num_labels=2, hidden=4):
    return torch.nn.Linear(hidden, num_labels)


def test_trained_rows_land_in_the_native_head(tmp_path):
    head = _native_head()
    path = _sidecar(
        tmp_path, **{
            'task_head.classifier.weight': torch.full((2, 4), 0.25),
            'task_head.classifier.bias': torch.tensor([0.5, -0.5])
        })

    _restore_trained_head(head, path)

    assert torch.equal(head.weight, torch.full((2, 4), 0.25))
    assert torch.equal(head.bias, torch.tensor([0.5, -0.5]))


def test_wider_trained_head_fills_the_first_rows(tmp_path):
    """A multi-LoRA slot trains a wider head than the deployment's num_labels; only the first rows count."""
    head = _native_head(num_labels=2)
    path = _sidecar(
        tmp_path, **{
            'task_head.classifier.weight': torch.arange(12, dtype=torch.float32).reshape(3, 4),
            'task_head.classifier.bias': torch.tensor([9.0, 8.0, 7.0])
        })

    _restore_trained_head(head, path)

    assert torch.equal(head.weight, torch.arange(8, dtype=torch.float32).reshape(2, 4))
    assert torch.equal(head.bias, torch.tensor([9.0, 8.0]))


def test_narrower_trained_head_is_rejected(tmp_path):
    head = _native_head(num_labels=3)
    path = _sidecar(tmp_path, **{'task_head.classifier.weight': torch.zeros(2, 4)})

    with pytest.raises(ValueError, match='num_labels does not match'):
        _restore_trained_head(head, path)


def test_head_without_the_named_parameter_is_rejected(tmp_path):
    head = _native_head()
    path = _sidecar(tmp_path, **{'task_head.classifier.weight': torch.zeros(2, 4)})

    with pytest.raises(ValueError, match=r'tensors named \.bias'):
        _restore_trained_head(head, path)


# --- fused-MoE merge: dropout reconstruction (fix6) ----------------------------------------------------
#
# Layout facts this fixture must respect (peft ParamWrapper): the features peft derives from a 3D
# [E, out, in] owner depend on the peft version -- < 0.20 reads [E, in, out] unless the owner is flagged
# `is_transposed`, 0.20 (#3165) aligns the flag with transformers and reads [E, out, in] by default. The
# bridge's export is always lora_A [r*E, in] / lora_B [out, r*E] (verified on a real Qwen3.5-35B-A3B
# adapter: [8192, 2048] / [1024, 8192]); the fixture builds an adapter with that layout and asserts it,
# whichever peft is installed.

# Fused-expert layout: [E=2, out=6, in=4] (the HF / megatron F.linear convention).
_E, _R, _IN, _OUT, _ALPHA = 2, 2, 4, 6, 4
_TARGET = 'experts.gate_up_proj'
_LORA_A_KEY = 'base_model.model.experts.lora_A.weight'
_LORA_B_KEY = 'base_model.model.experts.lora_B.weight'


class _FusedConfig(PretrainedConfig):
    model_type = 'tiny_fused'


class _FusedTiny(PreTrainedModel):
    config_class = _FusedConfig

    def __init__(self, config):
        super().__init__(config)
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.randn(_E, _OUT, _IN))
        self.lin = nn.Linear(_IN, _IN)

    def forward(self, x):
        return self.lin(x)


def _write_fused_adapter(path, dropout):
    """A target_parameters adapter trained on the fused expert with the bridge's export layout, with a
    NON-zero lora_B so the merge folds a real delta; the on-disk config carries the training ``dropout``
    (fix6 must reset it)."""
    torch.manual_seed(0)
    model = _FusedTiny(_FusedConfig())
    import peft
    from packaging.version import Version

    if Version(peft.__version__) < Version('0.20.0'):
        model.experts.is_transposed = True  # older peft reads [E, out, in] only when the owner is flagged
    peft_model = get_peft_model(model,
                                LoraConfig(r=_R, lora_alpha=_ALPHA, target_parameters=[_TARGET], lora_dropout=0.0))
    wrapper = next(m for _, m in peft_model.named_modules() if isinstance(m, ParamWrapper))
    # The fixture must carry the bridge's export layout, whatever peft version is installed.
    assert (wrapper.in_features, wrapper.out_features) == (_IN, _OUT)
    for _, module in peft_model.named_modules():
        if isinstance(module, ParamWrapper):
            torch.manual_seed(7)
            module.lora_B['default'].weight.data = torch.randn_like(module.lora_B['default'].weight)
    peft_model.save_pretrained(path)
    cfg_path = os.path.join(path, 'adapter_config.json')
    import json
    with open(cfg_path) as stream:
        config = json.load(stream)
    config['lora_dropout'] = dropout
    with open(cfg_path, 'w') as stream:
        json.dump(config, stream)


def _fused_delta(adapter_dir):
    """Independent oracle: the transposed LoRA delta einsum('ore,eri->eoi') * alpha/r from the saved weights."""
    state = load_file(os.path.join(adapter_dir, 'adapter_model.safetensors'))
    weight_a = state[_LORA_A_KEY].reshape(_E, _R, _IN)
    weight_b = state[_LORA_B_KEY].reshape(_OUT, _R, _E)
    return torch.einsum('ore,eri->eoi', weight_b, weight_a) * (_ALPHA / _R)


def _fused_merger(adapter_dir, base, monkeypatch):
    base.model_meta = SimpleNamespace(additional_saved_files=[])
    merger = Merger(ModelConfig(model='tiny'), TunerConfig(adapters=[adapter_dir]))
    monkeypatch.setattr(merger, '_load_base_model', lambda: (base, SimpleNamespace()))
    monkeypatch.setattr(merger, '_build_template', lambda processor, model: None)
    saved = {}
    monkeypatch.setattr(devmodel, 'save_checkpoint',
                        lambda model, processor, output_dir, **kw: saved.update(model=model))
    return merger, saved


def test_run_materialized_merges_fused_adapter_with_training_dropout(tmp_path, monkeypatch):
    """fix6: a fused-expert adapter whose config carries lora_dropout=0.05 must still merge -- the
    ParamWrapper refuses dropout!=0 at construction, so _run_materialized rebuilds the config with
    dropout=0.0. The merged expert equals base + the independent delta (bridge export layout)."""
    adapter_dir = str(tmp_path / 'adapter')
    os.makedirs(adapter_dir)
    _write_fused_adapter(adapter_dir, dropout=0.05)
    torch.manual_seed(1)
    base = _FusedTiny(_FusedConfig())
    base_param = base.experts.gate_up_proj.detach().clone()
    merger, saved = _fused_merger(adapter_dir, base, monkeypatch)

    merger._run_materialized(str(tmp_path / 'merged'))  # no ParamWrapper dropout ValueError

    merged = saved['model'].experts.gate_up_proj
    assert tuple(merged.shape) == (_E, _OUT, _IN)
    assert torch.allclose(merged, base_param + _fused_delta(adapter_dir), atol=1e-5)
    assert not torch.allclose(merged, base_param), 'a non-zero delta must actually fold into the base'


def test_a16_reverse_without_dropout_reset_fused_merge_raises(tmp_path, monkeypatch):
    """Reverse control for fix6: revert the config reconstruction (test-local source revert, product
    untouched) so PeftModel.from_pretrained reads the on-disk dropout=0.05; the ParamWrapper then raises."""
    adapter_dir = str(tmp_path / 'adapter')
    os.makedirs(adapter_dir)
    _write_fused_adapter(adapter_dir, dropout=0.05)
    base = _FusedTiny(_FusedConfig())
    merger, _ = _fused_merger(adapter_dir, base, monkeypatch)

    src = inspect.getsource(Merger._run_materialized)
    marker = 'peft_model = PeftModel.from_pretrained(model, adapter, config=merge_config)\n'
    assert marker in src, 'fix6 absent from product source; the reverse control cannot be installed'
    old = 'peft_model = PeftModel.from_pretrained(model, adapter)\n'
    namespace = dict(vars(merge_lora_mod))
    exec(
        compile('from __future__ import annotations\n' + textwrap.dedent(src.replace(marker, old)),
                '<reverted _run_materialized>', 'exec'), namespace)
    reverted = namespace['_run_materialized']
    monkeypatch.setattr(Merger, '_run_materialized', reverted)
    assert Merger._run_materialized is reverted, 'reverse control not installed'

    with pytest.raises(ValueError, match='does not work with lora_dropout'):
        merger._run_materialized(str(tmp_path / 'merged'))


def test_a17_reverse_inverted_expert_layout_flag_mismatches(tmp_path, monkeypatch):
    """Reverse control for the expert-layout flag: invert the peft-version decision (test-local source
    revert, product untouched) so the owner is flagged under exactly the wrong semantics for the installed
    peft; peft then derives the swapped features and loading the bridge-layout adapter hits a size mismatch
    -- the loud failure the version-aware flag prevents."""
    adapter_dir = str(tmp_path / 'adapter')
    os.makedirs(adapter_dir)
    _write_fused_adapter(adapter_dir, dropout=0.0)
    base = _FusedTiny(_FusedConfig())
    merger, _ = _fused_merger(adapter_dir, base, monkeypatch)

    src = inspect.getsource(Merger._run_materialized)
    marker = "Version(peft.__version__) < Version('0.20.0')"
    assert marker in src, 'version-aware flag absent from product source; the reverse control cannot be installed'
    namespace = dict(vars(merge_lora_mod))
    exec(
        compile(
            'from __future__ import annotations\n' + textwrap.dedent(src.replace(marker, marker.replace('<', '>='))),
            '<inverted _run_materialized>', 'exec'), namespace)
    inverted = namespace['_run_materialized']
    monkeypatch.setattr(Merger, '_run_materialized', inverted)
    assert Merger._run_materialized is inverted, 'reverse control not installed'

    with pytest.raises(RuntimeError, match='size mismatch'):
        merger._run_materialized(str(tmp_path / 'merged'))
