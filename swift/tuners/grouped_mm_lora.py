# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Dict, List, Optional, Tuple

_ACTIVE_GROUPED_MM_MODULE_SPECS: ContextVar[Optional[Dict[int, Dict[str, List[nn.Module]]]]] = ContextVar(
    'swift_active_grouped_mm_module_specs', default=None)
_ACTIVE_GROUPED_MM_WEIGHT_SPECS: ContextVar[Optional[Dict[int, List[nn.Module]]]] = ContextVar(
    'swift_active_grouped_mm_weight_specs', default=None)

_ALLOWED_COMPUTE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_WIDE_BMM_THRESHOLD_ENV = 'SWIFT_GROUPED_MM_WIDE_BMM_THRESHOLD'
_DEFAULT_WIDE_BMM_AVG_TOKENS = 256


def _get_wide_bmm_threshold() -> int:
    raw = os.environ.get(_WIDE_BMM_THRESHOLD_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_WIDE_BMM_AVG_TOKENS
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_WIDE_BMM_AVG_TOKENS


def _maybe_gather_ds_params(params: List[torch.Tensor]):
    if any(hasattr(p, 'ds_id') for p in params):
        from peft.utils.integrations import gather_params_ctx
        return gather_params_ctx(params)
    return nullcontext()


def _is_16byte_aligned(dim: int, dtype: torch.dtype) -> bool:
    return (dim * dtype.itemsize) % 16 == 0


def _extract_grouped_lora_factors(
    wrapper: nn.Module,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    num_experts: int,
    is_transposed: bool,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(lhs, rhs)` with shapes `(E, in_dim, r)` and `(E, r, out_dim)` matching `ParamWrapper.get_delta_weight`.

    `ParamWrapper` computes `einsum('o r e, e r i -> e o i', B, A)` when `_did_swap_in_out_features` is True and
    `einsum('o r e, e r i -> e i o', B, A)` otherwise (including `peft < 0.19.1` where the flag was absent or inverted
    relative to `is_transposed`). Combining `_did_swap_in_out_features` with `is_transposed` via XOR selects the exact
    factor order for `(x @ lhs) @ rhs` across all PEFT versions, including square `in_dim == out_dim` projections.
    """
    a_er_f = w_a.reshape(num_experts, -1, w_a.shape[-1])
    b_ef_r = w_b.reshape(w_b.shape[0], -1, num_experts).permute(2, 0, 1)
    if bool(getattr(wrapper, '_did_swap_in_out_features', False)) != bool(is_transposed):
        lhs = a_er_f.transpose(1, 2)
        rhs = b_ef_r.transpose(1, 2)
    else:
        lhs = b_ef_r
        rhs = a_er_f
    return lhs.to(dtype=dtype).contiguous(), rhs.to(dtype=dtype).contiguous()


class _WideBmmGroupedLinearFn(torch.autograd.Function):
    """High-arithmetic-intensity CUDA grouped linear + LoRA without persistent 3D weight deltas.

    When average routed tokens per expert is large (`M_avg >= threshold`, e.g. long-context or
    multi-sequence packed batches without EP), activation-side low-rank `grouped_mm` launches two
    skinny `N=r` grouped GEMMs per projection at low arithmetic intensity (~30 FLOPs/Byte).
    Instead, this custom autograd function forms a single transient `[E, in_dim, out_dim]` buffer
    via fused `baddbmm_`, executes one wide `grouped_mm`, and immediately discards the 3D buffer
    rather than saving it in `ctx.save_for_backward` (keeping cross-layer 3D delta memory strictly
    zero even without activation checkpointing). Backward uses two wide `grouped_mm` calls (`dX`
    and `dW_eff`) plus `bmm` projections onto `dA` and `dB`.
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        weight: torch.Tensor,
        offs: torch.Tensor,
        is_transposed: bool,
        scales: Tuple[float, ...],
        grouped_mm_fn,
        *ab_tensors: torch.Tensor,
    ) -> torch.Tensor:
        num_adapters = len(scales)
        a_list = ab_tensors[:num_adapters]
        b_list = ab_tensors[num_adapters:]
        inp_c = inp.contiguous()

        w_t = weight if is_transposed else weight.transpose(1, 2)
        w_eff = w_t.clone() if w_t.is_contiguous() else w_t.contiguous()
        for a, b, s in zip(a_list, b_list, scales):
            w_eff.baddbmm_(a, b, beta=1.0, alpha=s)

        out = grouped_mm_fn(inp_c, w_eff, offs=offs)
        del w_eff

        ctx.save_for_backward(inp_c, weight, offs, *a_list, *b_list)
        ctx.is_transposed = is_transposed
        ctx.scales = scales
        ctx.num_adapters = num_adapters
        ctx.grouped_mm_fn = grouped_mm_fn
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        inp_c, weight, offs = saved[0], saved[1], saved[2]
        n = ctx.num_adapters
        a_list = saved[3:3 + n]
        b_list = saved[3 + n:]
        is_transposed = ctx.is_transposed
        scales = ctx.scales
        grouped_mm_fn = ctx.grouped_mm_fn

        grad_out_c = grad_out.contiguous()
        grad_inp = None
        grad_weight = None
        grad_a: List[Optional[torch.Tensor]] = [None] * n
        grad_b: List[Optional[torch.Tensor]] = [None] * n

        if ctx.needs_input_grad[0]:
            w_rev_base = weight.transpose(1, 2) if is_transposed else weight
            w_eff_rev = w_rev_base.clone() if w_rev_base.is_contiguous() else w_rev_base.contiguous()
            for a, b, s in zip(a_list, b_list, scales):
                w_eff_rev.baddbmm_(b.transpose(1, 2), a.transpose(1, 2), beta=1.0, alpha=s)
            grad_inp = grouped_mm_fn(grad_out_c, w_eff_rev, offs=offs)
            del w_eff_rev

        need_w_grad = ctx.needs_input_grad[1]
        need_ab_grads = any(ctx.needs_input_grad[6 + i] for i in range(2 * n))
        if need_w_grad or need_ab_grads:
            # `inp_c` is `[T, in_dim]` contiguous, so `inp_c.transpose(0, 1)` has major stride `in_dim`
            # (guaranteed 16-byte aligned even when total routed tokens `T` is odd).
            dw_t = grouped_mm_fn(inp_c.transpose(0, 1), grad_out_c, offs=offs)
            if need_ab_grads:
                for i, (a, b, s) in enumerate(zip(a_list, b_list, scales)):
                    if ctx.needs_input_grad[6 + i]:
                        grad_a[i] = torch.bmm(dw_t, b.transpose(1, 2)) * s
                    if ctx.needs_input_grad[6 + n + i]:
                        grad_b[i] = torch.bmm(a.transpose(1, 2), dw_t) * s
            if need_w_grad:
                grad_weight = dw_t if is_transposed else dw_t.transpose(1, 2).contiguous()
            del dw_t

        return (grad_inp, grad_weight, None, None, None, None, *grad_a, *grad_b)


def _try_run_wide_bmm_grouped_linear(
    inp_g: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    bias: Optional[torch.Tensor],
    is_transposed: bool,
    wrappers: List[nn.Module],
    grouped_mm_fn,
) -> Optional[torch.Tensor]:
    if bias is not None or not inp_g.is_cuda or inp_g.ndim != 2 or weight.ndim != 3:
        return None
    dt = weight.dtype
    if dt not in (torch.bfloat16, torch.float16) or inp_g.dtype != dt:
        return None

    num_experts = weight.shape[0]
    in_dim = weight.shape[1] if is_transposed else weight.shape[2]
    out_dim = weight.shape[2] if is_transposed else weight.shape[1]
    if inp_g.shape[1] != in_dim:
        return None
    if not (_is_16byte_aligned(in_dim, dt) and _is_16byte_aligned(out_dim, dt)):
        return None

    threshold = _get_wide_bmm_threshold()
    if threshold <= 0 or inp_g.shape[0] < num_experts * threshold:
        return None

    active_specs: List[Tuple[nn.Module, torch.Tensor, torch.Tensor, float]] = []
    for wrapper in wrappers:
        for active_adapter in wrapper.active_adapters:
            if active_adapter not in wrapper.lora_A:
                continue
            w_a = wrapper.lora_A[active_adapter].weight
            w_b = wrapper.lora_B[active_adapter].weight
            if hasattr(w_a, 'ds_id') or hasattr(w_b, 'ds_id'):
                return None
            active_specs.append((wrapper, w_a, w_b, float(wrapper.scaling[active_adapter])))

    if not active_specs:
        return None

    a_list: List[torch.Tensor] = []
    b_list: List[torch.Tensor] = []
    scales: List[float] = []
    for wrapper, w_a, w_b, scaling in active_specs:
        a_3d, b_3d = _extract_grouped_lora_factors(wrapper, w_a, w_b, num_experts, is_transposed, dt)
        a_list.append(a_3d)
        b_list.append(b_3d)
        scales.append(scaling)

    need_grad = torch.is_grad_enabled() and (inp_g.requires_grad or weight.requires_grad
                                             or any(t.requires_grad for t in a_list) or any(t.requires_grad
                                                                                            for t in b_list))
    if not need_grad:
        w_t = weight if is_transposed else weight.transpose(1, 2)
        w_eff = w_t.clone() if w_t.is_contiguous() else w_t.contiguous()
        for a, b, s in zip(a_list, b_list, scales):
            w_eff.baddbmm_(a, b, beta=1.0, alpha=s)
        return grouped_mm_fn(inp_g.contiguous(), w_eff, offs=offs)

    return _WideBmmGroupedLinearFn.apply(inp_g, weight, offs, is_transposed, tuple(scales), grouped_mm_fn, *a_list,
                                         *b_list)


def _run_grouped_mm_lowrank(
    inp_g: torch.Tensor,
    a_3d: torch.Tensor,
    b_3d: torch.Tensor,
    offsets: torch.Tensor,
    grouped_mm_fn,
    fallback_op,
) -> torch.Tensor:
    """Compute `(inp_g @ A_e) @ B_e` per routed expert group using `grouped_mm`.

    PyTorch's `grouped_mm` kernel requires inner/outer matrix strides to be multiples of 16 bytes
    (e.g. rank `r` divisible by 8 in bf16/fp16 or 4 in fp32). When `r` is smaller or unaligned
    (such as `r=1, 2, 4, 12` in bf16), zero-padding the low-rank axis to the next 16-byte boundary
    keeps execution on the hardware grouped GEMM kernel while remaining mathematically identical.
    """
    dt = a_3d.dtype
    in_dim, rank = a_3d.shape[1], a_3d.shape[2]
    out_dim = b_3d.shape[2]
    align = max(1, 16 // dt.itemsize)

    if (not _is_16byte_aligned(in_dim, dt) or not _is_16byte_aligned(out_dim, dt)) and fallback_op is not None:
        mid = fallback_op(inp_g.to(dt), a_3d, offs=offsets)
        out = fallback_op(mid, b_3d, offs=offsets)
        if out.requires_grad:
            out.register_hook(lambda g: g.contiguous())
        return out

    if rank % align != 0:
        pad_r = align - (rank % align)
        a_3d = F.pad(a_3d, (0, pad_r))
        b_3d = F.pad(b_3d, (0, 0, 0, pad_r))

    mid = grouped_mm_fn(inp_g, a_3d, offs=offsets)
    out = grouped_mm_fn(mid, b_3d, offs=offsets)
    if out.requires_grad:
        out.register_hook(lambda g: g.contiguous())
    return out


def _apply_grouped_lora_deltas(
    proj_out: torch.Tensor,
    inp_g: torch.Tensor,
    wrappers: List[nn.Module],
    offsets: torch.Tensor,
    num_experts: int,
    is_transposed: bool,
    grouped_mm_fn,
    fallback_op,
) -> torch.Tensor:
    for wrapper in wrappers:
        base_param = wrapper.get_param()
        compute_dt = base_param.dtype if base_param.dtype in _ALLOWED_COMPUTE_DTYPES else proj_out.dtype
        for active_adapter in wrapper.active_adapters:
            if active_adapter not in wrapper.lora_A:
                continue
            lora_a_mod = wrapper.lora_A[active_adapter]
            lora_b_mod = wrapper.lora_B[active_adapter]
            scaling = wrapper.scaling[active_adapter]
            with _maybe_gather_ds_params([lora_a_mod.weight, lora_b_mod.weight]):
                w_a = lora_a_mod.weight
                w_b = lora_b_mod.weight
                a_3d, b_3d = _extract_grouped_lora_factors(wrapper, w_a, w_b, num_experts, is_transposed, compute_dt)
                delta = _run_grouped_mm_lowrank(inp_g, a_3d, b_3d, offsets, grouped_mm_fn, fallback_op)
            proj_out = proj_out + (delta * scaling).to(proj_out.dtype)
    return proj_out


@contextmanager
def _activate_module_specs(base_layer: nn.Module, specs: Dict[str, List[nn.Module]]):
    prev = _ACTIVE_GROUPED_MM_MODULE_SPECS.get()
    updated = dict(prev) if prev is not None else {}
    updated[id(base_layer)] = specs
    token = _ACTIVE_GROUPED_MM_MODULE_SPECS.set(updated)
    try:
        yield
    finally:
        _ACTIVE_GROUPED_MM_MODULE_SPECS.reset(token)


@contextmanager
def _activate_weight_specs(base_layer_id: int, weight_specs: Dict[int, List[nn.Module]]):
    prev_mod = _ACTIVE_GROUPED_MM_MODULE_SPECS.get()
    trimmed_mod = {k: v for k, v in (prev_mod or {}).items() if k != base_layer_id} or None
    mod_token = _ACTIVE_GROUPED_MM_MODULE_SPECS.set(trimmed_mod)
    prev_w = _ACTIVE_GROUPED_MM_WEIGHT_SPECS.get()
    merged_w = dict(prev_w) if prev_w is not None else {}
    merged_w.update(weight_specs)
    w_token = _ACTIVE_GROUPED_MM_WEIGHT_SPECS.set(merged_w)
    try:
        yield
    finally:
        _ACTIVE_GROUPED_MM_WEIGHT_SPECS.reset(w_token)
        _ACTIVE_GROUPED_MM_MODULE_SPECS.reset(mod_token)


def _collect_chain_and_check_eligibility(
    outer_wrapper: nn.Module,
    param_wrapper_cls: type,
    registered_grouped_fn,
    x: torch.Tensor,
    args: Tuple,
    kwargs: Dict,
) -> Optional[Tuple[nn.Module, List[nn.Module]]]:
    if kwargs.get('adapter_names', None) is not None:
        return None
    if not isinstance(x, torch.Tensor) or x.device.type == 'npu':
        return None
    has_routing_args = (len(args) == 2 and not kwargs) or (len(args) + len(kwargs) == 2
                                                           and set(kwargs).issubset({'top_k_index', 'top_k_weights'}))
    if not has_routing_args:
        return None

    wrappers: List[nn.Module] = []
    curr = outer_wrapper
    while isinstance(curr, param_wrapper_cls):
        wrappers.append(curr)
        curr = curr.base_layer
    base_layer = curr

    # Respect custom instance-level forward overrides (e.g. NPU patches or test monkey-patches).
    if 'forward' in getattr(base_layer, '__dict__', {}):
        return None
    config = getattr(base_layer, 'config', None)
    if getattr(config, '_experts_implementation', None) != 'grouped_mm':
        return None

    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    if ALL_EXPERTS_FUNCTIONS.get('grouped_mm') is not registered_grouped_fn:
        return None

    num_experts = getattr(base_layer, 'num_experts', None)
    if not isinstance(num_experts, int) or num_experts <= 1:
        return None

    expected_up = 'gate_up_proj' if getattr(base_layer, 'has_gate', True) else 'up_proj'
    valid_params = {expected_up, 'down_proj'}
    for w in wrappers:
        if getattr(w, 'parameter_name', None) not in valid_params:
            return None
        if getattr(w, 'num_experts', None) != num_experts:
            return None
        if w.get_param().ndim != 3:
            return None
        if any(bool(v) for v in getattr(w, 'lora_bias', {}).values()):
            return None

    return base_layer, wrappers


def patch_grouped_mm_param_wrapper() -> bool:
    """Patch PEFT `ParamWrapper.forward` for zero-persistent-delta `grouped_mm` 3D MoE expert LoRA.

    By default, PEFT's `ParamWrapper` (`target_parameters`) materializes the full 3D dense weight delta
    `einsum('o r e, e r i -> e o i', B, A)` (`[num_experts, out, in]`) and registers `nn.utils.parametrize`
    on every forward and activation-checkpoint recompute pass (~60 GiB extra persistent autograd tensors on
    40-layer 256-expert MoEs when uncheckpointed, plus nested parametrization hazards).

    When the wrapped module is a Transformers `@use_experts_implementation` 3D MoE experts block running with
    `_experts_implementation == 'grouped_mm'`, this patch delegates directly to Transformers' own
    `grouped_mm_experts_forward` (preserving EP sentinel masking, post-expert norms, and FP32 router reduction
    across Transformers 5.x releases) while intercepting `_grouped_linear` with an adaptive dual-path:
      1. Low/medium token density (`M_avg < threshold`, CPU, FP32, or unaligned dims): activation-side
         Split-LoRA `(x_sorted @ A_e) @ B_e * scaling` on routed token groups.
      2. High token density on CUDA BF16/FP16 (`M_avg >= threshold`, default `256`, configurable via
         `SWIFT_GROUPED_MM_WIDE_BMM_THRESHOLD`; set `0` to force activation-side): `_WideBmmGroupedLinearFn`
         fuses a transient `baddbmm_` + 1 wide `grouped_mm` (without saving any 3D `w_eff` in autograd).
    """
    try:
        from peft.tuners.lora.layer import ParamWrapper
        from transformers.integrations import moe as hf_moe
    except ImportError:
        return False

    required_attrs = ('ALL_EXPERTS_FUNCTIONS', '_grouped_linear', '_grouped_mm')
    if not all(hasattr(hf_moe, attr) for attr in required_attrs):
        return False
    # Yield automatically if a future PEFT release natively implements activation-side MoE expert LoRA (peft#4244).
    if hasattr(ParamWrapper, '_activate_lora_experts_forward'):
        return False
    if hasattr(ParamWrapper, '_swift_forward_origin'):
        return True

    orig_grouped_fn = hf_moe.ALL_EXPERTS_FUNCTIONS.get('grouped_mm')
    if orig_grouped_fn is None:
        return False

    orig_grouped_linear = hf_moe._grouped_linear
    fallback_op = getattr(getattr(torch.ops, 'transformers', None), 'grouped_mm_fallback', None)

    def _grouped_linear_with_lora(
        input: torch.Tensor,
        weight: torch.Tensor,
        offs: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        is_transposed: bool = False,
    ) -> torch.Tensor:
        weight_specs = _ACTIVE_GROUPED_MM_WEIGHT_SPECS.get()
        if not weight_specs or input.numel() == 0:
            return orig_grouped_linear(input, weight, offs, bias=bias, is_transposed=is_transposed)
        wrappers = weight_specs.get(id(weight))
        if not wrappers:
            return orig_grouped_linear(input, weight, offs, bias=bias, is_transposed=is_transposed)
        wide_out = _try_run_wide_bmm_grouped_linear(input, weight, offs, bias, is_transposed, wrappers,
                                                    hf_moe._grouped_mm)
        if wide_out is not None:
            return wide_out
        out = orig_grouped_linear(input, weight, offs, bias=bias, is_transposed=is_transposed)
        return _apply_grouped_lora_deltas(out, input, wrappers, offs, weight.shape[0], is_transposed,
                                          hf_moe._grouped_mm, fallback_op)

    def _grouped_mm_experts_trampoline(self: nn.Module, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        active_mod_map = _ACTIVE_GROUPED_MM_MODULE_SPECS.get()
        mod_specs = active_mod_map.get(id(self)) if active_mod_map is not None else None
        if not mod_specs or hidden_states.numel() == 0:
            return orig_grouped_fn(self, hidden_states, *args, **kwargs)
        # Resolve live parameter tensors inside `forward` (after any FSDP2 / ZeRO-3 unshard pre-hooks).
        weight_specs = {
            id(getattr(self, pname)): wrappers
            for pname, wrappers in mod_specs.items() if hasattr(self, pname)
        }
        if not weight_specs:
            return orig_grouped_fn(self, hidden_states, *args, **kwargs)
        with _activate_weight_specs(id(self), weight_specs):
            return orig_grouped_fn(self, hidden_states, *args, **kwargs)

    hf_moe._grouped_linear = _grouped_linear_with_lora
    hf_moe.ALL_EXPERTS_FUNCTIONS['grouped_mm'] = _grouped_mm_experts_trampoline
    ParamWrapper._swift_forward_origin = ParamWrapper.forward

    def _param_wrapper_grouped_mm_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        eligible = _collect_chain_and_check_eligibility(self, ParamWrapper, _grouped_mm_experts_trampoline, x, args,
                                                        kwargs)
        if eligible is None:
            return ParamWrapper._swift_forward_origin(self, x, *args, **kwargs)

        base_layer, wrappers = eligible
        specs: Dict[str, List[nn.Module]] = {}
        for w in wrappers:
            w._check_forward_args(x, *args, **kwargs)
            if w.disable_adapters:
                if w.merged:
                    w.unmerge()
                continue
            if w.merged:
                continue
            if any(a in w.lora_A for a in w.active_adapters):
                specs.setdefault(w.parameter_name, []).append(w)

        if not specs:
            return base_layer(x, *args, **kwargs)

        with _activate_module_specs(base_layer, specs):
            return base_layer(x, *args, **kwargs)

    ParamWrapper.forward = _param_wrapper_grouped_mm_forward
    return True
