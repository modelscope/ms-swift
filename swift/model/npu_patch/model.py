# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import inspect
import torch
import torch.nn.functional as F
from functools import wraps
from torch import nn
from transformers.utils import is_torch_npu_available

from swift.utils.logger import get_logger
from .utils import apply_patch_map, get_cann_mhc_ops, import_optional_module, supports_cann_mhc

if is_torch_npu_available():
    import torch_npu
    from transformers.models.qwen2 import modeling_qwen2
    from transformers.models.qwen3 import modeling_qwen3
    from transformers.models.qwen3_moe import modeling_qwen3_moe
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe

logger = get_logger()

# ---------------------------------------------------------------------------
# Common NPU helpers
# ---------------------------------------------------------------------------


def _resolve_unsqueeze_dim(position_ids=None, unsqueeze_dim=1):
    if isinstance(position_ids, int) and unsqueeze_dim == 1:
        return position_ids
    return unsqueeze_dim


def _get_hidden_size(module, hidden_states: torch.Tensor) -> int:
    return getattr(module, 'hidden_size', getattr(module, 'hidden_dim', hidden_states.shape[-1]))


_SILU_ACT_NAMES = frozenset({'SiLUActivation', 'SiLU'})
# CANN `npu_geglu` approximate modes verified against PyTorch F.gelu:
#   approximate=0 -> exact erf GELU (F.gelu(..., approximate='none'))
#   approximate=1 -> tanh GELU approximation (F.gelu(..., approximate='tanh'))
_TANH_GELU_ACT_NAMES = frozenset({'GELUTanh', 'PytorchGELUTanh', 'NewGELUActivation'})
_ERF_GELU_ACT_NAMES = frozenset({'GELUActivation'})


def _is_silu_activation(module) -> bool:
    act_fn = getattr(module, 'act_fn', None) or getattr(module, 'activation_fn', None)
    return act_fn is None or act_fn.__class__.__name__ in _SILU_ACT_NAMES


def _resolve_geglu_approximate(module) -> int | None:
    """Resolve CANN ``npu_geglu`` ``approximate`` mode from an MLP/Experts activation."""
    act_fn = getattr(module, 'act_fn', None) or getattr(module, 'activation_fn', None)
    if act_fn is None:
        return 1
    cls_name = act_fn.__class__.__name__
    if cls_name in _TANH_GELU_ACT_NAMES:
        return 1
    if cls_name in _ERF_GELU_ACT_NAMES:
        return 0
    if cls_name == 'GELU':
        return 1 if getattr(act_fn, 'approximate', 'none') == 'tanh' else 0
    return None


def npu_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Standard RMSNorm forward via ``npu_rms_norm`` with optional ``with_scale=False`` (Gemma4)."""
    input_dtype = hidden_states.dtype
    eps = getattr(self, 'variance_epsilon', getattr(self, 'eps', 1e-6))
    weight = getattr(self, 'weight', None)
    use_scale = weight is not None and getattr(self, 'with_scale', True)
    if hidden_states.device.type != 'npu':
        x_f = hidden_states.to(torch.float32)
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
        if use_scale:
            return (normed * weight.to(torch.float32)).to(input_dtype)
        return normed.to(input_dtype)

    scale = weight.to(input_dtype) if use_scale else hidden_states.new_ones(hidden_states.shape[-1])
    return torch_npu.npu_rms_norm(hidden_states, scale, epsilon=eps)[0]


def npu_zero_centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Zero-centered RMSNorm (``scale = 1.0 + weight``) via ``npu_rms_norm``.

    Supports optional ``group_size`` (Qwen4-MoE / Qwen4-Exp) and avoids
    ``torch_npu.npu_gemma_rms_norm`` which lacks autograd backward on CANN 9.2.1.
    """
    eps = getattr(self, 'eps', getattr(self, 'variance_epsilon', 1e-6))
    group_size = getattr(self, 'group_size', None)
    if hidden_states.device.type != 'npu':
        x_f = hidden_states.float()
        if group_size is not None:
            x_f = x_f.reshape(*x_f.shape[:-1], -1, group_size)
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
        if group_size is not None:
            normed = normed.flatten(-2)
        return (normed * (1.0 + self.weight.float())).type_as(hidden_states)

    scale = (1.0 + self.weight.float()).to(hidden_states.dtype)
    if group_size is not None:
        grouped = hidden_states.reshape(*hidden_states.shape[:-1], -1, group_size)
        ones = hidden_states.new_ones(group_size)
        return torch_npu.npu_rms_norm(grouped, ones, epsilon=eps)[0].flatten(-2) * scale
    return torch_npu.npu_rms_norm(hidden_states, scale, epsilon=eps)[0]


def npu_gated_rms_norm_forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """Gated RMSNorm forward (Qwen3.5 / Qwen4-MoE / Qwen4-Exp) with configurable activation."""
    input_dtype = hidden_states.dtype
    eps = getattr(self, 'variance_epsilon', getattr(self, 'eps', 1e-6))
    if hidden_states.device.type == 'npu':
        hidden_states = torch_npu.npu_rms_norm(hidden_states, self.weight.to(input_dtype), epsilon=eps)[0]
    else:
        x_f = hidden_states.to(torch.float32)
        hidden_states = self.weight * (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)).to(input_dtype)
    if gate is not None:
        activation = getattr(self, 'activation', 'silu')
        if activation == 'silu':
            hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        else:
            from transformers.activations import ACT2FN
            hidden_states = hidden_states * ACT2FN[activation](gate.to(torch.float32))
    return hidden_states.to(input_dtype)


class NpuRMSNorm(nn.Module):

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        return torch_npu.npu_rms_norm(hidden_states, self.weight, epsilon=self.variance_epsilon)[0]

    def extra_repr(self):
        return f'{tuple(self.weight.shape)}, eps={self.variance_epsilon}'


class NpuGmmFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, group_list, split_size):
        ctx.save_for_backward(x, weight)
        ctx.group_list = group_list
        ctx.split_size = split_size

        outputs = torch_npu.npu_grouped_matmul([x], [weight], group_list=group_list, group_type=0, split_item=2)
        return outputs[0]

    @staticmethod
    def backward(ctx, grad_outputs):
        x, weight = ctx.saved_tensors
        group_list = ctx.group_list
        wt = weight.permute(0, 2, 1)
        xt = x.permute(1, 0)
        dx = torch_npu.npu_grouped_matmul([grad_outputs], [wt], group_list=group_list, group_type=0, split_item=2)
        split_size = ctx.split_size
        xt_list = torch.split(xt, split_size, dim=1)
        grad_outputs_list = torch.split(grad_outputs, split_size, dim=0)
        with torch.npu.amp.autocast(enabled=False):
            dw = torch.stack([torch.matmul(xt_list[i], grad_outputs_list[i]) for i in range(len(xt_list))])

        return dx[0], dw, None, None


class GmmFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, group_list):
        ctx.save_for_backward(x, weight)
        ctx.group_list = group_list

        fwd_output = torch_npu.npu_grouped_matmul([x], [weight],
                                                  bias=None,
                                                  group_list=group_list,
                                                  split_item=2,
                                                  group_type=0,
                                                  group_list_type=1)[0]
        return fwd_output

    @staticmethod
    def backward(ctx, grad_output):
        input_tensor, weight = ctx.saved_tensors
        group_list = ctx.group_list

        weight = torch.transpose(weight, 1, 2)
        grad_input = torch_npu.npu_grouped_matmul([grad_output], [weight],
                                                  bias=None,
                                                  group_list=group_list,
                                                  split_item=2,
                                                  group_type=0,
                                                  group_list_type=1)[0]
        grad_weight = torch_npu.npu_grouped_matmul(
            [input_tensor.T],
            [grad_output],
            bias=None,
            group_list=group_list,
            split_item=3,
            group_type=2,
            group_list_type=1,
        )[0]
        return grad_input, grad_weight, None


def npu_xing4_0_experts_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                                top_k_weights: torch.Tensor) -> torch.Tensor:
    num_tokens, hidden_dim = hidden_states.shape
    top_k = top_k_index.shape[-1]
    expert_ids, order = torch.sort(top_k_index.reshape(-1))
    permuted_states = hidden_states[order // top_k]
    tokens_per_expert = torch.histc(
        expert_ids.float(), bins=self.num_experts, min=0, max=self.num_experts - 1).to(torch.int64)

    # Xing4 stores [E, 2I, H] / [E, H, I]; inferring the layout is ambiguous when H == 2I.
    gate_up_weight = self.gate_up_proj.transpose(1, 2)
    down_weight = self.down_proj.transpose(1, 2)
    gate, up = GmmFunction.apply(permuted_states.to(gate_up_weight.dtype), gate_up_weight, tokens_per_expert).chunk(
        2, dim=-1)
    output = GmmFunction.apply((self.act_fn(gate) * up).to(down_weight.dtype), down_weight, tokens_per_expert)
    # Preserve the router's FP32 weighting and accumulation before the final output cast.
    output = output * top_k_weights.reshape(-1)[order, None]
    inverse_order = torch.empty_like(order)
    inverse_order[order] = torch.arange(order.numel(), device=hidden_states.device)
    return output[inverse_order].view(num_tokens, top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)


def _normalize_packed_expert_weights(module, input_dtype: torch.dtype, hidden_dim: int):
    gate_up_proj = module.gate_up_proj.to(input_dtype)
    down_proj = module.down_proj.to(input_dtype)
    is_transposed = getattr(module, 'is_transposed', None)

    if is_transposed is False:
        return gate_up_proj.transpose(1, 2), down_proj.transpose(1, 2)
    if is_transposed is True:
        return gate_up_proj, down_proj

    if gate_up_proj.shape[1] == hidden_dim:
        gate_up_weight = gate_up_proj
    elif gate_up_proj.shape[2] == hidden_dim:
        gate_up_weight = gate_up_proj.transpose(1, 2)
    else:
        raise RuntimeError(f'Unsupported gate_up_proj shape for NPU MoE patch: {tuple(gate_up_proj.shape)}.')

    if down_proj.shape[2] == hidden_dim:
        down_weight = down_proj
    elif down_proj.shape[1] == hidden_dim:
        down_weight = down_proj.transpose(1, 2)
    else:
        raise RuntimeError(f'Unsupported down_proj shape for NPU MoE patch: {tuple(down_proj.shape)}.')

    return gate_up_weight, down_weight


def npu_packed_moe_experts_forward(
    self,
    hidden_states: torch.Tensor,
    router_indices_or_routing_weights: torch.Tensor,
    routing_weights_or_router_indices: torch.Tensor,
) -> torch.Tensor:
    if router_indices_or_routing_weights.dtype in {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}:
        router_indices = router_indices_or_routing_weights
        routing_weights = routing_weights_or_router_indices
    else:
        routing_weights = router_indices_or_routing_weights
        router_indices = routing_weights_or_router_indices

    output_shape = hidden_states.shape
    hidden_dim = output_shape[-1]
    hidden_states = hidden_states.reshape(-1, hidden_dim)

    if routing_weights.shape != router_indices.shape:
        routing_weights = torch.gather(routing_weights, dim=-1, index=router_indices.to(torch.long))
    routing_weights = routing_weights.to(hidden_states.dtype)
    router_indices = router_indices.to(torch.int32)

    permuted_hidden_states, row_ids_map = torch_npu.npu_moe_token_permute(hidden_states, router_indices)
    tokens_per_expert = torch.bincount(router_indices.reshape(-1), minlength=self.num_experts).to(torch.int64)
    gate_up_weight, down_weight = _normalize_packed_expert_weights(self, hidden_states.dtype, hidden_dim)

    intermediate_hidden_states = GmmFunction.apply(permuted_hidden_states, gate_up_weight, tokens_per_expert)
    if _is_silu_activation(self):
        intermediate_activations = torch_npu.npu_swiglu(intermediate_hidden_states, dim=-1)
    else:
        geglu_approx = _resolve_geglu_approximate(self)
        if geglu_approx is not None:
            intermediate_activations = torch_npu.npu_geglu(
                intermediate_hidden_states, dim=-1, approximate=geglu_approx, activate_left=True)[0]
        else:
            act_fn = getattr(self, 'act_fn', None) or getattr(self, 'activation_fn', F.silu)
            gate, up = intermediate_hidden_states.chunk(2, dim=-1)
            intermediate_activations = act_fn(gate) * up
    output = GmmFunction.apply(intermediate_activations, down_weight, tokens_per_expert)
    next_states = torch_npu.npu_moe_token_unpermute(output, row_ids_map, probs=routing_weights)
    return next_states.view(*output_shape)


def _topk_from_router_logits(module, hidden_states: torch.Tensor, router_logits: torch.Tensor):
    routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float)
    routing_weights, router_indices = torch.topk(routing_weights, module.top_k, dim=-1)
    if getattr(module, 'norm_topk_prob', True):
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
    routing_weights = routing_weights.to(hidden_states.dtype)
    return routing_weights, router_indices


# ---------------------------------------------------------------------------
# Qwen2/Qwen3 dense patch
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_npu_rotary_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    is_partial = rotary_dim < x.shape[-1]
    x_rot = x[..., :rotary_dim] if is_partial else x
    if x.device.type == 'npu':
        if cos.dtype != x_rot.dtype:
            cos = cos.to(x_rot.dtype)
        if sin.dtype != x_rot.dtype:
            sin = sin.to(x_rot.dtype)
        # CANN DoRotateHalfTiling fails (EZ1008/561103) when broadcasting batch=1 cos/sin
        # onto B>1 inputs whose half-head width is not 32B-aligned (D * elem_size % 64 != 0).
        if cos.shape[0] == 1 and x_rot.shape[0] > 1 and (rotary_dim * x_rot.element_size()) % 64 != 0:
            cos = cos.expand(x_rot.shape[0], *cos.shape[1:]).contiguous()
            sin = sin.expand(x_rot.shape[0], *sin.shape[1:]).contiguous()
        x_embed = torch_npu.npu_rotary_mul(x_rot, cos, sin).to(x.dtype)
    else:
        x_embed = ((x_rot * cos) + (_rotate_half(x_rot) * sin)).to(x.dtype)
    if is_partial:
        return torch.cat((x_embed, x[..., rotary_dim:]), dim=-1)
    return x_embed


def npu_apply_rotary_pos_emb(q, k=None, cos=None, sin=None, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding via ``npu_rotary_mul`` (full, partial, or single-tensor ``k=None``)."""
    unsqueeze_dim = _resolve_unsqueeze_dim(position_ids, unsqueeze_dim)
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = _apply_npu_rotary_single(q, cos, sin)
    if k is None:
        return q_embed
    return q_embed, _apply_npu_rotary_single(k, cos, sin)


def npu_apply_rotary_pos_emb_single(x, cos, sin, unsqueeze_dim=1):
    """Single-tensor RoPE for models with signature ``apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1)``."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return _apply_npu_rotary_single(x, cos, sin)


def npu_swiglu_forward(self, hidden_state):
    """Fused SwiGLU for separate (``gate_proj``/``up_proj``) or fused (``gate_up_proj``) MLPs."""
    if hidden_state.device.type != 'npu' or not _is_silu_activation(self):
        act_fn = getattr(self, 'act_fn', None) or getattr(self, 'activation_fn', F.silu)
        if hasattr(self, 'gate_up_proj'):
            gate, up = self.gate_up_proj(hidden_state).chunk(2, dim=-1)
        else:
            gate, up = self.gate_proj(hidden_state), self.up_proj(hidden_state)
        return self.down_proj(act_fn(gate) * up)
    if hasattr(self, 'gate_up_proj'):
        gate_up = self.gate_up_proj(hidden_state)
    else:
        gate_up = torch.cat((self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1)
    return self.down_proj(torch_npu.npu_swiglu(gate_up, dim=-1))


def npu_geglu_forward(self, hidden_state):
    """Fused GeGLU via ``torch_npu.npu_geglu`` (with ``activate_left=True``) and safe eager fallback."""
    approx = _resolve_geglu_approximate(self)
    if hidden_state.device.type != 'npu' or approx is None:
        act_fn = getattr(self, 'act_fn', None) or getattr(self, 'activation_fn', None)
        if hasattr(self, 'gate_up_proj'):
            gate, up = self.gate_up_proj(hidden_state).chunk(2, dim=-1)
        else:
            gate, up = self.gate_proj(hidden_state), self.up_proj(hidden_state)
        activated = F.gelu(gate, approximate='tanh') * up if act_fn is None else act_fn(gate) * up
        return self.down_proj(activated)
    if hasattr(self, 'gate_up_proj'):
        gate_up = self.gate_up_proj(hidden_state)
    else:
        gate_up = torch.cat((self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1)
    # activate_left=True applies GELU to the left half (gate) and multiplies by the right half (up).
    activated = torch_npu.npu_geglu(gate_up, dim=-1, approximate=approx, activate_left=True)[0]
    return self.down_proj(activated)


QWEN2_PATCHES = {
    'Qwen2RMSNorm': NpuRMSNorm,
    'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    'Qwen2MLP.forward': npu_swiglu_forward,
}

QWEN3_PATCHES = {
    'Qwen3RMSNorm': NpuRMSNorm,
    'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    'Qwen3MLP.forward': npu_swiglu_forward,
}

# ---------------------------------------------------------------------------
# OLMo 3 dense patch
# ---------------------------------------------------------------------------

# Keep native FP32 RoPE: OLMo 3's YaRN-scaled cos/sin also exceed npu_rotary_mul's
# documented range. Attention keeps the native per-layer sliding/full masks.


def npu_olmo3_rms_norm_forward(self, hidden_states):
    input_dtype = hidden_states.dtype
    if hidden_states.device.type == 'npu' and input_dtype == self.weight.dtype:
        return torch_npu.npu_rms_norm(hidden_states, self.weight, epsilon=self.variance_epsilon)[0]
    # Older CANN kernels require matching input/gamma dtypes. Keep FP32 norm weights
    # used by PEFT/FSDP and preserve OLMo 3's cast-after-multiply semantics.
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    return (self.weight * hidden_states).to(input_dtype)


def npu_olmo3_mlp_forward(self, hidden_states):
    if hidden_states.device.type == 'npu' and self.config.hidden_act == 'silu':
        return npu_swiglu_forward(self, hidden_states)
    return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


OLMO3_PATCHES = {
    'Olmo3RMSNorm.forward': npu_olmo3_rms_norm_forward,
    'Olmo3MLP.forward': npu_olmo3_mlp_forward,
}

# ---------------------------------------------------------------------------
# Qwen3-VL dense patch
# ---------------------------------------------------------------------------

QWEN3_VL_PATCHES = {
    'Qwen3VLTextRMSNorm': NpuRMSNorm,
    'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    'Qwen3VLTextMLP.forward': npu_swiglu_forward,
}

# ---------------------------------------------------------------------------
# Qwen3.5 dense patch
# ---------------------------------------------------------------------------


class NpuQwen3_5RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        scale = (1.0 + self.weight).to(dtype=x.dtype)
        return torch_npu.npu_rms_norm(x, scale, epsilon=self.eps)[0]

    def extra_repr(self):
        return f'{tuple(self.weight.shape)}, eps={self.eps}'


npu_apply_rotary_pos_emb_qwen3_5 = npu_apply_rotary_pos_emb

_TRANSFORMERS_FLA_PROBE_MODULES = ('transformers.utils', 'transformers.utils.import_utils')


def _is_flash_linear_attention_importable_on_npu() -> bool:
    try:
        from fla.modules import FusedRMSNormGated  # noqa: F401
        try:
            from fla.modules.causal_conv1d import causal_conv1d  # noqa: F401
        except ImportError:
            from fla.modules.convolution import causal_conv1d  # noqa: F401
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule  # noqa: F401
        return True
    except Exception:
        return False


def _patch_transformers_flash_linear_attention_available_for_npu() -> None:
    for module_name in _TRANSFORMERS_FLA_PROBE_MODULES:
        module = import_optional_module(module_name)
        if module is None:
            continue
        original = getattr(module, 'is_flash_linear_attention_available', None)
        if getattr(original, '_ms_swift_npu_patched', False):
            continue

        def _is_flash_linear_attention_available(_original=original) -> bool:
            try:
                if callable(_original) and _original():
                    return True
            except Exception:
                pass
            return _is_flash_linear_attention_importable_on_npu()

        _is_flash_linear_attention_available._ms_swift_npu_patched = True
        setattr(module, 'is_flash_linear_attention_available', _is_flash_linear_attention_available)


QWEN3_5_PATCHES = {
    'Qwen3_5RMSNorm': NpuQwen3_5RMSNorm,
    'apply_rotary_pos_emb': npu_apply_rotary_pos_emb_qwen3_5,
    'Qwen3_5MLP.forward': npu_swiglu_forward,
}

QWEN3_5_OPTIONAL_PATCHES = {
    'Qwen3_5RMSNormGated.forward': npu_gated_rms_norm_forward,
}

# ---------------------------------------------------------------------------
# Qwen3-MoE patch
# ---------------------------------------------------------------------------


def _qwen3_moe_forward_transformers_457(self, hidden_states: torch.Tensor,
                                        router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)

    routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
    routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
    if getattr(self, 'norm_topk_prob', False):
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    routing_weights = routing_weights.to(hidden_states.dtype)

    expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

    input_dtype = hidden_states.dtype
    up_weight_list = [expert.up_proj.weight.t().to(input_dtype) for expert in self.experts]
    gate_weight_list = [expert.gate_proj.weight.t().to(input_dtype) for expert in self.experts]
    down_weight_list = [expert.down_proj.weight.t().to(input_dtype) for expert in self.experts]
    w1 = torch.stack(up_weight_list)
    w2 = torch.stack(gate_weight_list)
    w3 = torch.stack(down_weight_list)

    routing_map = selected_experts
    flatten_indices = routing_map.view(-1)
    sorted_indices = torch.sort(flatten_indices.float(), stable=True)[1]
    permuted_tokens = hidden_states.index_select(0, sorted_indices // self.top_k)

    tokens_per_experts = torch.sum(expert_mask, dim=(1, 2))
    group_list = torch.cumsum(tokens_per_experts, dim=0)

    cpu_group_list = group_list.to('cpu', non_blocking=False)
    cpu_group_list = [0] + cpu_group_list.tolist()
    split_size = [cpu_group_list[i + 1] - cpu_group_list[i] for i in range(len(cpu_group_list) - 1)]

    up_res = NpuGmmFunction.apply(permuted_tokens, w1, group_list, split_size)
    gate_res = NpuGmmFunction.apply(permuted_tokens, w2, group_list, split_size)
    act_res = torch_npu.npu_swiglu(torch.cat([gate_res, up_res], dim=-1))
    down_res = NpuGmmFunction.apply(act_res, w3, group_list, split_size)

    num_unpermuted_tokens = routing_weights.numel()
    unpermuted_tokens = torch.zeros(
        [num_unpermuted_tokens, down_res.shape[-1]],
        dtype=down_res.dtype,
        device=down_res.device,
    )
    unpermuted_tokens.index_copy_(0, sorted_indices, down_res)
    unpermuted_tokens = unpermuted_tokens.reshape(-1, self.top_k, down_res.size(-1))
    unpermuted_tokens = unpermuted_tokens * routing_weights.unsqueeze(-1)
    final_hidden_states = unpermuted_tokens.sum(dim=1).to(hidden_states.dtype)
    final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)

    return final_hidden_states, router_logits


def _qwen3_moe_forward_transformers_5(self, hidden_states: torch.Tensor, routing_weights: torch.Tensor,
                                      selected_experts: torch.Tensor) -> torch.Tensor:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    final_hidden_states = self.experts(hidden_states, selected_experts, routing_weights)
    return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)


def npu_qwen3_moe_sparse_block_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_dim = hidden_states.shape[-1]
    gate_output = self.gate(hidden_states.view(-1, hidden_dim))

    if isinstance(gate_output, tuple):
        # Transformers 5.x: gate is a router module and returns
        # (router_logits, routing_weights, selected_experts).
        _, routing_weights, selected_experts = gate_output
        return _qwen3_moe_forward_transformers_5(self, hidden_states, routing_weights, selected_experts)

    # Transformers 4.57.x: gate is nn.Linear and returns router logits.
    return _qwen3_moe_forward_transformers_457(self, hidden_states, gate_output)


QWEN3_MOE_PATCHES = {
    'Qwen3MoeRMSNorm': NpuRMSNorm,
    'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    'Qwen3MoeSparseMoeBlock.forward': npu_qwen3_moe_sparse_block_forward,
}

QWEN3_MOE_TRANSFORMERS_5_PATCHES = {
    'Qwen3MoeExperts.forward': npu_packed_moe_experts_forward,
}

# ---------------------------------------------------------------------------
# Qwen3-VL-MoE patch
# ---------------------------------------------------------------------------


def _qwen3_vl_moe_forward_transformers_457(self, hidden_states: torch.Tensor,
                                           router_logits: torch.Tensor) -> torch.Tensor:
    batch_size = hidden_states.shape[0]
    hidden_size = _get_hidden_size(self, hidden_states)
    hidden_states = hidden_states.reshape(-1, hidden_size)

    routing_weights, router_indices = _topk_from_router_logits(self, hidden_states, router_logits)
    hidden_states = hidden_states.reshape(batch_size, -1, hidden_size)
    return self.experts(hidden_states, routing_weights, router_indices)


def _qwen3_vl_moe_forward_transformers_5(self, hidden_states: torch.Tensor, routing_weights: torch.Tensor,
                                         selected_experts: torch.Tensor) -> torch.Tensor:
    batch_size, sequence_length, hidden_size = hidden_states.shape
    hidden_states = hidden_states.reshape(-1, hidden_size)
    routed_out = self.experts(hidden_states, selected_experts, routing_weights)
    return routed_out.reshape(batch_size, sequence_length, hidden_size)


def npu_qwen3_vl_moe_sparse_block_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_size = _get_hidden_size(self, hidden_states)
    gate_output = self.gate(hidden_states.reshape(-1, hidden_size))

    if isinstance(gate_output, tuple):
        # Transformers 5.x: gate is a router module and returns
        # (router_logits, routing_weights, selected_experts).
        _, routing_weights, selected_experts = gate_output
        return _qwen3_vl_moe_forward_transformers_5(self, hidden_states, routing_weights, selected_experts)

    # Transformers 4.57.x: gate is nn.Linear and experts use the old
    # (hidden_states, routing_weights, router_indices) call order.
    return _qwen3_vl_moe_forward_transformers_457(self, hidden_states, gate_output)


QWEN3_VL_MOE_PATCHES = {
    'Qwen3VLMoeTextExperts.forward': npu_packed_moe_experts_forward,
    'Qwen3VLMoeTextSparseMoeBlock.forward': npu_qwen3_vl_moe_sparse_block_forward,
    'Qwen3VLMoeTextRMSNorm': NpuRMSNorm,
    'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
}

# ---------------------------------------------------------------------------
# Qwen3.5-MoE patch
# ---------------------------------------------------------------------------


def _add_shared_expert(self, hidden_states: torch.Tensor, expert_output: torch.Tensor) -> torch.Tensor:
    if not (hasattr(self, 'shared_expert') and hasattr(self, 'shared_expert_gate')):
        return expert_output

    shared_expert_output = self.shared_expert(hidden_states)
    shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output
    return expert_output + shared_expert_output


def _qwen3_5_moe_forward_transformers_5(self, hidden_states: torch.Tensor, routing_weights: torch.Tensor,
                                        selected_experts: torch.Tensor) -> torch.Tensor:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    expert_output = self.experts(hidden_states, selected_experts, routing_weights)
    expert_output = _add_shared_expert(self, hidden_states, expert_output)
    return expert_output.reshape(batch_size, sequence_length, hidden_dim)


def _qwen3_5_moe_forward_linear_gate(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    routing_weights, selected_experts = _topk_from_router_logits(self, hidden_states, router_logits)
    expert_output = self.experts(hidden_states, selected_experts, routing_weights)
    expert_output = _add_shared_expert(self, hidden_states, expert_output)
    return expert_output.reshape(batch_size, sequence_length, hidden_dim)


def npu_qwen3_5_moe_sparse_block_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_dim = hidden_states.shape[-1]
    gate_output = self.gate(hidden_states.view(-1, hidden_dim))

    if isinstance(gate_output, tuple):
        # Transformers 5.x: Qwen3.5-MoE has packed experts plus shared expert.
        _, routing_weights, selected_experts = gate_output
        return _qwen3_5_moe_forward_transformers_5(self, hidden_states, routing_weights, selected_experts)

    return _qwen3_5_moe_forward_linear_gate(self, hidden_states, gate_output)


QWEN3_5_MOE_PATCHES = {
    'Qwen3_5MoeRMSNorm': NpuQwen3_5RMSNorm,
    'apply_rotary_pos_emb': npu_apply_rotary_pos_emb_qwen3_5,
    'Qwen3_5MoeMLP.forward': npu_swiglu_forward,
    'Qwen3_5MoeExperts.forward': npu_packed_moe_experts_forward,
    'Qwen3_5MoeSparseMoeBlock.forward': npu_qwen3_5_moe_sparse_block_forward,
}

QWEN3_5_MOE_OPTIONAL_PATCHES = {
    'Qwen3_5MoeRMSNormGated.forward': npu_gated_rms_norm_forward,
}

# ---------------------------------------------------------------------------
# Expanded optional family patches (Qwen4, Gemma1-4, Llama-style families)
# ---------------------------------------------------------------------------

# Each entry: (group_name, module_path, optional_patches, wrapped_experts_classes).
# All entries are applied optionally so older/newer transformers releases never fail on import.
# GLM4 interleaved RoPE fails CANN tiling (EZ1008) and is intentionally excluded from NPU RoPE.
_OPTIONAL_MODEL_PATCH_SPECS = (
    ('qwen4_exp', 'transformers.models.qwen4_exp.modeling_qwen4_exp', {
        'Qwen4ExpTextRMSNorm.forward': npu_zero_centered_rms_norm_forward,
        'Qwen4ExpTextRMSNormGated.forward': npu_gated_rms_norm_forward,
        'Qwen4ExpTextMLP.forward': npu_swiglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ('Qwen4ExpTextExperts', )),
    ('qwen4_moe', 'transformers.models.qwen4_moe.modeling_qwen4_moe', {
        'Qwen4MoeTextRMSNorm.forward': npu_zero_centered_rms_norm_forward,
        'Qwen4MoeTextRMSNormGated.forward': npu_gated_rms_norm_forward,
        'Qwen4MoeTextMLP.forward': npu_swiglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ('Qwen4MoeTextExperts', )),
    ('gemma', 'transformers.models.gemma.modeling_gemma', {
        'GemmaRMSNorm.forward': npu_zero_centered_rms_norm_forward,
        'GemmaMLP.forward': npu_geglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
    ('gemma2', 'transformers.models.gemma2.modeling_gemma2', {
        'Gemma2RMSNorm.forward': npu_zero_centered_rms_norm_forward,
        'Gemma2MLP.forward': npu_geglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
    ('gemma3', 'transformers.models.gemma3.modeling_gemma3', {
        'Gemma3RMSNorm.forward': npu_zero_centered_rms_norm_forward,
        'Gemma3MLP.forward': npu_geglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
    ('gemma4', 'transformers.models.gemma4.modeling_gemma4', {
        'Gemma4RMSNorm.forward': npu_rms_norm_forward,
        'Gemma4TextMLP.forward': npu_geglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb_single,
    }, ('Gemma4TextExperts', )),
    ('llama', 'transformers.models.llama.modeling_llama', {
        'LlamaRMSNorm.forward': npu_rms_norm_forward,
        'LlamaMLP.forward': npu_swiglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
    ('mistral', 'transformers.models.mistral.modeling_mistral', {
        'MistralRMSNorm.forward': npu_rms_norm_forward,
        'MistralMLP.forward': npu_swiglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
    ('mixtral', 'transformers.models.mixtral.modeling_mixtral', {
        'MixtralRMSNorm.forward': npu_rms_norm_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ('MixtralExperts', )),
    ('phi3', 'transformers.models.phi3.modeling_phi3', {
        'Phi3RMSNorm.forward': npu_rms_norm_forward,
        'Phi3MLP.forward': npu_swiglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
    ('glm4', 'transformers.models.glm4.modeling_glm4', {
        'Glm4RMSNorm.forward': npu_rms_norm_forward,
        'Glm4MLP.forward': npu_swiglu_forward,
    }, ()),
    ('olmo2', 'transformers.models.olmo2.modeling_olmo2', {
        'Olmo2RMSNorm.forward': npu_rms_norm_forward,
        'Olmo2MLP.forward': npu_swiglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
    ('granite', 'transformers.models.granite.modeling_granite', {
        'GraniteRMSNorm.forward': npu_rms_norm_forward,
        'GraniteMLP.forward': npu_swiglu_forward,
        'apply_rotary_pos_emb': npu_apply_rotary_pos_emb,
    }, ()),
)


def _wrap_packed_moe_experts(experts_cls) -> None:
    original_forward = experts_cls.forward
    if getattr(original_forward, '_ms_swift_npu_patched', False):
        return

    @wraps(original_forward)
    def patched_forward(self, hidden_states, *args, **kwargs):
        if hidden_states.device.type == 'npu' and not getattr(self, '_is_expert_parallel', False):
            return npu_packed_moe_experts_forward(self, hidden_states, *args, **kwargs)
        return original_forward(self, hidden_states, *args, **kwargs)

    patched_forward._ms_swift_npu_patched = True
    apply_patch_map(experts_cls, {'forward': patched_forward})


# ---------------------------------------------------------------------------
# GLM-5.3-Flash mHC patch
# ---------------------------------------------------------------------------


def _glm5_next_native_post(residual, comb, h_out, post):
    # Preserve the HF rounding points for the reference comparison.
    dtype = residual.dtype
    mixed = comb.to(dtype).transpose(-1, -2) @ residual
    return post.to(dtype).unsqueeze(-1) * h_out.unsqueeze(-2) + mixed


def _glm5_next_decoder_forward(original, merge):
    # Transformers inlines both residual merges in this method.
    def decoder_forward(self,
                        hidden_states,
                        attention_mask=None,
                        position_ids=None,
                        past_key_values=None,
                        use_cache=False,
                        position_embeddings=None,
                        prev_topk_indices=None,
                        **kwargs):
        residual = hidden_states
        post, comb, hidden_states = self.attn_hc(hidden_states)
        hidden_states = self.input_layernorm(hidden_states)
        topk_indices = None
        if self.block_type == 'linear_attention':
            hidden_states = self.self_attn(
                hidden_states=hidden_states, cache_params=past_key_values, attention_mask=attention_mask, **kwargs)
        else:
            hidden_states, _, topk_indices = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices,
                **kwargs)
        residual = merge(residual, comb, hidden_states, post)
        post, comb, hidden_states = self.ffn_hc(residual)
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return merge(residual, comb, hidden_states, post), topk_indices

    if inspect.unwrap(original) is not original or original.__closure__:
        return None
    params = inspect.signature(original).parameters.values()
    native_params = [param.replace(annotation=inspect.Parameter.empty) for param in params]
    if native_params != list(inspect.signature(decoder_forward).parameters.values()):
        return None
    return wraps(original)(decoder_forward)


def _glm5_next_mhc_pre(cann_pre, original):

    @wraps(original)
    def fused(self, hidden_streams):
        x = hidden_streams
        if self.hc_sinkhorn_iters != 20 or not supports_cann_mhc(x, self.hc_mult, x.shape[-1]):
            return original(self, x)
        h_in, post, comb = cann_pre(x.contiguous(), self.fn.float(), self.scale.float(), self.base.float(),
                                    self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps, self.input_norm.eps)
        return post, comb.unflatten(-1, (self.hc_mult, self.hc_mult)), h_in

    return fused


def _glm5_next_mhc_post(cann_post):

    def fused(residual, comb, h_out, post):
        if h_out.dtype != residual.dtype or not supports_cann_mhc(residual, *residual.shape[-2:]):
            return _glm5_next_native_post(residual, comb, h_out, post)
        return cann_post(residual.contiguous(),
                         comb.float().contiguous(), h_out.contiguous(),
                         post.float().contiguous())

    return fused


def _get_glm5_next_mhc_patches(glm):
    ops = get_cann_mhc_ops()
    hyper_connection = getattr(glm, 'Glm5NextTextHyperConnection', None)
    decoder = getattr(glm, 'Glm5NextTextDecoderLayer', None)
    if ops is None or hyper_connection is None or decoder is None:
        return {}
    pre, post = ops
    forward = _glm5_next_decoder_forward(decoder.forward, _glm5_next_mhc_post(post))
    if forward is None:
        logger.debug('Skipping CANN mHC for an unsupported GLM-5.3 decoder forward.')
        return {}
    return {
        'Glm5NextTextHyperConnection.forward': _glm5_next_mhc_pre(pre, hyper_connection.forward),
        'Glm5NextTextDecoderLayer.forward': forward
    }


# ---------------------------------------------------------------------------
# Patch table and apply entry
# ---------------------------------------------------------------------------


def _build_patch_map(root, patches: dict[str, object], optional_patches: dict[str, object] | None = None):
    patch_map = dict(patches)
    for path, value in (optional_patches or {}).items():
        current = root
        for part in path.split('.'):
            if not hasattr(current, part):
                break
            current = getattr(current, part)
        else:
            patch_map[path] = value
    return patch_map


_APPLIED = False


def apply_patch() -> None:
    global _APPLIED
    if _APPLIED or not is_torch_npu_available():
        return

    patch_groups = [
        ('qwen2', modeling_qwen2, QWEN2_PATCHES, {}),
        ('qwen3', modeling_qwen3, QWEN3_PATCHES, {}),
        ('qwen3_vl', modeling_qwen3_vl, QWEN3_VL_PATCHES, {}),
        ('qwen3_moe', modeling_qwen3_moe, QWEN3_MOE_PATCHES, QWEN3_MOE_TRANSFORMERS_5_PATCHES),
        ('qwen3_vl_moe', modeling_qwen3_vl_moe, QWEN3_VL_MOE_PATCHES, {}),
    ]

    _patch_transformers_flash_linear_attention_available_for_npu()

    modeling_qwen3_5 = import_optional_module('transformers.models.qwen3_5.modeling_qwen3_5')
    modeling_qwen3_5_moe = import_optional_module('transformers.models.qwen3_5_moe.modeling_qwen3_5_moe')
    modeling_olmo3 = import_optional_module('transformers.models.olmo3.modeling_olmo3')

    if modeling_olmo3 is not None:
        patch_groups.append(('olmo3', modeling_olmo3, OLMO3_PATCHES, {}))

    # Transformers initializes FLA's fused norm with torch.cuda.current_device().
    # Keep only that operation on the native Qwen3.5 path; GDN comes from FLA.
    for module in (modeling_qwen3_5, modeling_qwen3_5_moe):
        if module is not None:
            setattr(module, 'FusedRMSNormGated', None)

    if modeling_qwen3_5 is not None:
        patch_groups.append(('qwen3_5', modeling_qwen3_5, QWEN3_5_PATCHES, QWEN3_5_OPTIONAL_PATCHES))

    if modeling_qwen3_5_moe is not None:
        patch_groups.append(('qwen3_5_moe', modeling_qwen3_5_moe, QWEN3_5_MOE_PATCHES, QWEN3_5_MOE_OPTIONAL_PATCHES))

    modeling_glm5_next = import_optional_module('transformers.models.glm5_next.modeling_glm5_next')
    if modeling_glm5_next is not None:
        patch_groups.append(('glm5_next', modeling_glm5_next, _get_glm5_next_mhc_patches(modeling_glm5_next), {}))

    for group_name, module_path, optional_patches, wrapped_experts in _OPTIONAL_MODEL_PATCH_SPECS:
        module = import_optional_module(module_path)
        if module is None:
            continue
        patch_groups.append((group_name, module, {}, optional_patches))
        for experts_name in wrapped_experts:
            experts_cls = getattr(module, experts_name, None)
            if experts_cls is not None:
                _wrap_packed_moe_experts(experts_cls)

    for _group_name, module, patches, optional_patches in patch_groups:
        apply_patch_map(module, _build_patch_map(module, patches, optional_patches))

    from ..models.xing4_0 import Xing4_0Experts

    original_forward = Xing4_0Experts.forward

    @wraps(original_forward)
    def xing4_forward(self, hidden_states, *args, **kwargs):
        # Preserve the original forward for expert-sharded configurations.
        if (hidden_states.device.type == 'npu' and self.config._experts_implementation == 'grouped_mm'
                and self.num_experts == self.config.n_routed_experts):
            return npu_xing4_0_experts_forward(self, hidden_states, *args, **kwargs)
        return original_forward(self, hidden_states, *args, **kwargs)

    apply_patch_map(Xing4_0Experts, {'forward': xing4_forward})

    _APPLIED = True
