"""Compatibility shim for fla_npu AscendC custom ops.

MindSpeed-MM's FSDP Qwen3.5 GDN path calls torch.ops.npu.npu_* entries.  Some
fla_npu wheels expose those ops as ctypes entries through
fla_npu.ops.ascendc._get_direct_op() instead of registering them directly.
This module registers the direct entries on torch.ops.npu before MindSpeed-MM
uses them.

Newer wheels may also remove kwargs that older MindSpeed-MM call sites pass,
for example npu_chunk_gated_delta_rule_fwd_h no longer accepts save_new_value /
use_exp2 / transpose_state_layout.  The shim drops kwargs not accepted by the
local op signature, logging once per op so the call site can be checked for
semantic equivalence.
"""
import functools
import inspect

import torch
import torch_npu  # noqa: F401  torch_npu must be imported before fla_npu
import fla_npu  # noqa: F401
from fla_npu.ops import ascendc as _ascendc

_OPS = (
    "npu_recompute_w_u_fwd",
    "npu_chunk_gated_delta_rule_fwd_h",
    "npu_chunk_fwd_o",
    "npu_chunk_bwd_dv_local",
    "npu_chunk_gated_delta_rule_bwd_dhu",
    "npu_chunk_bwd_dqkwg",
    "npu_prepare_wy_repr_bwd_da",
    "npu_prepare_wy_repr_bwd_full",
)

_logged = set()


def _adapt(op, name):
    """Drop kwargs that the local fla_npu op signature no longer accepts."""
    try:
        params = inspect.signature(op).parameters
    except (TypeError, ValueError):
        return op
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return op
    accepted = set(params)

    @functools.wraps(op)
    def wrapper(*args, **kwargs):
        dropped = [k for k in kwargs if k not in accepted]
        if dropped and name not in _logged:
            _logged.add(name)
            print("[flanpu_compat] %s: drop kwargs %s not accepted by fla_npu %s" % (
                name, dropped, getattr(fla_npu, "__version__", "?")), flush=True)
        return op(*args, **{k: v for k, v in kwargs.items() if k in accepted})

    return wrapper


def install():
    _ascendc._prepare_direct_runtime()
    ns = torch.ops.npu
    installed = []
    for name in _OPS:
        op = _ascendc._get_direct_op(name)
        op = _adapt(op, name)
        try:
            setattr(ns, name, op)
            installed.append(name)
        except Exception as exc:  # noqa: BLE001
            print("[flanpu_compat] FAILED to patch torch.ops.npu.%s: %r" % (name, exc), flush=True)
    print("[flanpu_compat] patched %d/%d torch.ops.npu ops from fla_npu %s: %s" % (
        len(installed), len(_OPS), getattr(fla_npu, "__version__", "?"), ",".join(installed)), flush=True)
    return installed
