# Copyright (c) ModelScope Contributors. All rights reserved.
from contextlib import nullcontext
from twinkle.utils import to_device  # noqa: F401
from typing import List, Tuple


def visible_device_count() -> int:
    """How many accelerator devices this process sees (cuda > npu > mps > 0)."""
    import torch
    from transformers.utils import is_torch_mps_available
    from twinkle.utils import torch_util

    if torch_util.is_npu_available():
        return torch.npu.device_count()
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    if is_torch_mps_available():
        return 1
    return 0


def get_n_params_grads(model) -> Tuple[List[int], List[int]]:
    """Per-parameter element counts and trainable-element counts.

    Under DeepSpeed ZeRO-3 each parameter is sharded, so it is gathered inside ``GatheredParameters``
    before counting.
    """
    from transformers.integrations import is_deepspeed_zero3_enabled
    n_params, n_grads = [], []
    for p in model.parameters():
        if is_deepspeed_zero3_enabled():
            import deepspeed
            context = deepspeed.zero.GatheredParameters(p)
        else:
            context = nullcontext()
        with context:
            n_params.append(p.numel())
            n_grads.append(p.numel() if p.requires_grad else 0)
    return n_params, n_grads
