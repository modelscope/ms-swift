# Copyright (c) ModelScope Contributors. All rights reserved.
"""MiniCPM-V-4.7's merger under DeepSpeed ZeRO-3.

ZeRO-3 shards the merger, so its forward returns a tuple of shards instead of one tensor. v4
registered a forward hook that concatenates them back; the hook is installed only when ZeRO-3 is
active, so a plain load stays untouched.
"""
import torch
from twinkle.patch import Patch


class MiniCPMV47MergerLeafPatch(Patch):
    """Concatenate the merger's sharded output under ZeRO-3; ``unpatch`` removes the hook."""

    def __init__(self):
        self._handle = None

    def __call__(self, module, *args, **kwargs):
        from transformers.integrations import is_deepspeed_zero3_enabled

        if not is_deepspeed_zero3_enabled():
            return module
        merger = module.model.merger
        self._handle = merger.register_forward_hook(
            lambda mod, inputs, output: (torch.cat(output, dim=0), ))
        return module

    def unpatch(self, module, *args, **kwargs):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return module
