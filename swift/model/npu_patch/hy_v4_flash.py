# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from functools import wraps

from .utils import apply_patch_map, import_optional_module


def _emulate_fp8_round_trip(x):
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448
    values = (x.detach() / scale).clamp(-448, 448).float()
    # E4M3FN has three fraction bits and a fixed step below the smallest normal.
    exponent = values.abs().clamp_min(2**-6).view(torch.int32) & 0x7f800000
    step = exponent.view(torch.float32) / 8
    rounded = (torch.round(values / step) * step).to(x.dtype) * scale
    return x + (rounded - x).detach()


def apply_patch() -> None:
    hy4 = import_optional_module('transformers.models.hy_v4_flash.modeling_hy_v4_flash')
    original = getattr(hy4, '_fp8_round_trip', None)
    if original is None:
        return

    @wraps(original)
    def fp8_round_trip(x):
        if x.device.type == 'npu' and torch.npu.get_device_name(x.device).startswith(('Ascend910_93', 'Ascend910B2C')):
            return _emulate_fp8_round_trip(x)
        return original(x)

    apply_patch_map(hy4, {'_fp8_round_trip': fp8_round_trip})
