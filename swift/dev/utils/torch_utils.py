# Copyright (c) ModelScope Contributors. All rights reserved.
"""Torch helpers; ``to_device`` is twinkle's (re-exported under the name dev's callers import)."""
from contextlib import nullcontext
from typing import List, Tuple

from twinkle.utils import to_device  # noqa: F401

def get_n_params_grads(model) -> Tuple[List[int], List[int]]:
    """Per-parameter element counts and trainable-element counts (copied from ``swift.utils``).

    Under DeepSpeed ZeRO-3 each parameter is sharded, so it is gathered inside
    ``GatheredParameters`` before counting; otherwise counting is direct.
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
