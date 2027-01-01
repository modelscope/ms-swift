import os
import pytest
import sys
import torch
import types
from unittest.mock import patch

from swift.model.npu_patch import model as npu_model


def _torch_npu_importable():
    try:
        import torch_npu  # noqa: F401
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _torch_npu_importable(), reason='swift.model.npu_patch.model requires torch_npu')

_MODELING_MODULE = 'transformers.models.qwen3_5.modeling_qwen3_5'


class _RecordingAscendc:

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return 'ascendc_output', None


def _fake_modeling_module():
    module = types.ModuleType(_MODELING_MODULE)
    module.torch_chunk_gated_delta_rule = 'original_torch_entry'
    return module


def _inputs(num_k_heads=16, num_v_heads=32):
    batch, seq, head_dim = 2, 128, 128
    query = torch.randn(batch, seq, num_k_heads, head_dim)
    key = torch.randn(batch, seq, num_k_heads, head_dim)
    value = torch.randn(batch, seq, num_v_heads, head_dim)
    g = torch.randn(batch, seq, num_v_heads)
    beta = torch.rand(batch, seq, num_v_heads)
    return query, key, value, g, beta


def test_leaves_transformers_entry_untouched_without_the_switch():
    module = _fake_modeling_module()
    ascendc = _RecordingAscendc()
    with patch.dict(sys.modules, {_MODELING_MODULE: module}), \
            patch.object(npu_model, '_load_ascendc_gdn', return_value=ascendc) as loader, \
            patch.dict(os.environ, {}, clear=True):
        npu_model._patch_qwen3_5_linear_attention_ascendc()

    assert module.torch_chunk_gated_delta_rule == 'original_torch_entry'
    loader.assert_not_called()


@pytest.mark.parametrize('value', ['triton', 'AscendC', 'ASCENDC'])
def test_only_the_ascendc_value_enables_the_patch(value):
    module = _fake_modeling_module()
    with patch.dict(sys.modules, {_MODELING_MODULE: module}), \
            patch.object(npu_model, '_load_ascendc_gdn', return_value=_RecordingAscendc()), \
            patch.dict(os.environ, {npu_model._NPU_GDN_IMPLEMENTATION_ENV: value}):
        npu_model._patch_qwen3_5_linear_attention_ascendc()

    patched = module.torch_chunk_gated_delta_rule != 'original_torch_entry'
    assert patched == (value.lower() == 'ascendc')


def test_falls_back_when_the_ascendc_stack_is_missing():
    module = _fake_modeling_module()
    with patch.dict(sys.modules, {_MODELING_MODULE: module}), \
            patch.object(npu_model, '_load_ascendc_gdn', return_value=None), \
            patch.object(npu_model.logger, 'warning') as warning, \
            patch.dict(os.environ, {npu_model._NPU_GDN_IMPLEMENTATION_ENV: 'ascendc'}):
        npu_model._patch_qwen3_5_linear_attention_ascendc()

    assert module.torch_chunk_gated_delta_rule == 'original_torch_entry'
    warning.assert_called_once()
    assert 'fall back to the default linear attention implementation' in warning.call_args.args[0]


def test_patches_the_transformers_entry_and_adapts_the_layout():
    module = _fake_modeling_module()
    ascendc = _RecordingAscendc()
    with patch.dict(sys.modules, {_MODELING_MODULE: module}), \
            patch.object(npu_model, '_load_ascendc_gdn', return_value=ascendc), \
            patch.dict(os.environ, {npu_model._NPU_GDN_IMPLEMENTATION_ENV: 'ascendc'}):
        npu_model._patch_qwen3_5_linear_attention_ascendc()

    query, key, value, g, beta = _inputs()
    initial_state = torch.randn(2, 32, 128, 128)
    output = module.torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=None,
    )

    assert output == ('ascendc_output', None)
    (call, ) = ascendc.calls
    # [B, T, H, D] -> [B, H, T, D], with q/k repeated onto the value heads
    assert call['q'].shape == call['k'].shape == call['v'].shape == (2, 32, 128, 128)
    expected_q = query.repeat_interleave(2, dim=2).transpose(1, 2)
    assert torch.equal(call['q'], expected_q)
    assert torch.equal(call['v'], value.transpose(1, 2))
    # grouped heads: q/k head h is repeated onto value heads [2h, 2h + 1], in order
    query = torch.arange(16.0).view(1, 1, 16, 1).expand(2, 128, 16, 128)
    patched = module.torch_chunk_gated_delta_rule
    patched(query, query, value, g, beta)
    repeated = ascendc.calls[-1]['q'][:, :, 0, 0]
    assert torch.equal(repeated[0], torch.arange(16.0).repeat_interleave(2))
    # the remaining arguments are forwarded unchanged
    assert call['g'] is g and call['beta'] is beta
    assert call['initial_state'] is initial_state
    assert call['chunk_size'] == 64
    assert call['output_final_state'] is True
    assert call['use_qk_l2norm_in_kernel'] is True
    assert call['cu_seqlens'] is None
