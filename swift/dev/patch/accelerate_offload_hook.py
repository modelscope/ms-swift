# Copyright (c) ModelScope Contributors. All rights reserved.
"""Skip accelerate's offload hooks so `device_map` keeps real tensors instead of meta stubs.

Apply ONLY around loading a model you will not run a forward pass on: with the hooks gone an
offloaded model's forward would read meta tensors. Rebinding the ``big_modeling`` attribute does
not affect callers importing the function from ``accelerate.hooks`` directly.
"""
from twinkle.patch import Patch

_MARKER = '_swift_skip_offload_hook'


class AccelerateSkipOffloadHookPatch(Patch):
    """Neuter ``big_modeling.attach_align_device_hook_on_blocks`` for the duration of a model load."""

    def __init__(self):
        self._origin = None

    def __call__(self, module=None, *args, **kwargs):
        from accelerate import big_modeling

        # Nested apply, or another instance owns the active replacement: leave it in place so
        # whoever installed it stays responsible for restoring the real one.
        if getattr(big_modeling.attach_align_device_hook_on_blocks, _MARKER, False):
            return module

        def attach_align_device_hook_on_blocks(*args, **kwargs):
            # The original attaches hooks in place and returns None; doing nothing is equivalent
            # except that the parameters keep their real data.
            return

        setattr(attach_align_device_hook_on_blocks, _MARKER, True)
        self._origin = big_modeling.attach_align_device_hook_on_blocks
        big_modeling.attach_align_device_hook_on_blocks = attach_align_device_hook_on_blocks
        return module

    def unpatch(self, module=None, *args, **kwargs):
        if self._origin is None:
            return module
        from accelerate import big_modeling

        # Only take back what we installed; a later patcher owns anything else.
        if getattr(big_modeling.attach_align_device_hook_on_blocks, _MARKER, False):
            big_modeling.attach_align_device_hook_on_blocks = self._origin
        self._origin = None
        return module
