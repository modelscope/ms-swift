# Copyright (c) ModelScope Contributors. All rights reserved.
"""Ulysses SP attention guards (``_check_sp_hf_feasibility``) and the shared attention resolver.

Review regressions: validation must judge the kernel the build actually runs
(``resolve_effective_attn_impl``, shared with swift/dev/builder/model.py), and the NPU non-packed
guard's error must name the two configurations that actually run instead of suggesting packing
(packing implies padding_free, which the padding_free guard rejects for the same kernel
requirement) or listing FA3/FA4.
"""
import pytest

from swift.dev.config import DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig
from swift.dev.config.validate import _check_sp_hf_feasibility


def _feasibility(model_config=None, *, padding_free=False, packing=False):
    """Direct _check_sp_hf_feasibility call (sp=2, hf backend): the attention guards run BEFORE
    the divisibility/world checks, so no launcher or process group is needed here."""
    _check_sp_hf_feasibility(
        model_config or ModelConfig(model='dummy'),
        TemplateConfig(template='qwen2_5', padding_free=padding_free),
        DatasetConfig(dataset=['dummy'], packing=packing),
        DistributedConfig(),
        False,
        2,
    )


def test_resolve_effective_attn_impl_matches_the_builder():
    """The shared builder/validation resolver: attn_impl wins (aliased to transformers' spelling);
    model_kwargs attn_implementation is the fallback the build keeps; both unset -> the default."""
    from swift.dev.builder.model import resolve_effective_attn_impl

    assert resolve_effective_attn_impl(ModelConfig(attn_impl='flash_attn')) == 'flash_attention_2'
    assert resolve_effective_attn_impl(ModelConfig(attn_impl='flash_attention_2')) == 'flash_attention_2'
    assert resolve_effective_attn_impl(
        ModelConfig(model_kwargs={'attn_implementation': 'flash_attention_2'})) == 'flash_attention_2'
    assert resolve_effective_attn_impl(ModelConfig()) is None
    # Precedence documents the builder's conflict guard: these two together fail at build time
    # (model_kwargs disagrees with the explicit kwarg), so 'sdpa' never silently loses here.
    assert resolve_effective_attn_impl(
        ModelConfig(attn_impl='sdpa', model_kwargs={'attn_implementation': 'flash_attention_2'})) == 'sdpa'


def test_sp_padding_free_honors_model_kwargs_fa2():
    """FA2 through model_kwargs alone must pass the padding_free guard: the build keeps that
    attn_implementation, so a truly unset attention stays the only rejected spelling here."""
    _feasibility(ModelConfig(model='dummy', model_kwargs={'attn_implementation': 'flash_attention_2'}),
                 padding_free=True)
    with pytest.raises(ValueError, match='flash attention kernel'):
        _feasibility(padding_free=True)


def test_sp_nonpacked_npu_guard_offers_two_working_paths(monkeypatch):
    """The NPU non-packed guard names the TWO configurations that actually run -- FA2+SP, or
    SP=1 with the sdpa/eager config kept -- instead of the packing suggestion (packing implies
    padding_free, which the padding_free guard rejects for the same kernel) or the FA3/FA4 list
    (FA3 is CUDA-only in twinkle SP, FA4 is not wired for Ulysses)."""
    monkeypatch.setattr('swift.dev.config.validate._on_npu', lambda: True)
    with pytest.raises(ValueError, match='--attn_impl flash_attention_2'):
        _feasibility(ModelConfig(model='dummy', attn_impl='sdpa'))
    with pytest.raises(ValueError, match='--sequence_parallel_size 1'):
        _feasibility(ModelConfig(model='dummy', attn_impl='eager'))
    with pytest.raises(ValueError, match='packing is NOT an alternative'):
        _feasibility(ModelConfig(model='dummy'))
    # The guard is NPU-gated: CUDA behavior stays permissive (nothing rejected here).
    monkeypatch.setattr('swift.dev.config.validate._on_npu', lambda: False)
    _feasibility(ModelConfig(model='dummy', attn_impl='sdpa'))


def test_sp_nonpacked_npu_guard_honors_model_kwargs_fa2(monkeypatch):
    """FA2 configured via model_kwargs alone (attn_impl left empty) must PASS the NPU guard --
    validation shares the builder's attention parsing, so the kernel it judges is the kernel the
    build runs, not the raw (unset) attn_impl."""
    monkeypatch.setattr('swift.dev.config.validate._on_npu', lambda: True)
    _feasibility(ModelConfig(model='dummy', model_kwargs={'attn_implementation': 'flash_attention_2'}))
    # Explicit sdpa stays rejected on NPU (the crash this guard exists for).
    with pytest.raises(ValueError, match='flash attention'):
        _feasibility(ModelConfig(model='dummy', attn_impl='sdpa'))
