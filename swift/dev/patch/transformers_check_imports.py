# Copyright (c) ModelScope Contributors. All rights reserved.
"""Skip the dependency pre-flight check for ``trust_remote_code`` models.

``check_imports`` lexically rejects remote code importing optional packages (e.g. flash-attn with
an eager fallback); this keeps only its return value, ``get_relative_imports(filename)``. A
genuinely missing required dependency then fails inside forward instead of at load -- apply
per-model around the actual load, never globally.
"""
from typing import List

from twinkle.patch import Patch

_MARKER = '_swift_ignore_check_imports'


class TransformersIgnoreCheckImportsPatch(Patch):
    """Neuter ``dynamic_module_utils.check_imports`` for the duration of a model load."""

    def __init__(self):
        self._origin = None

    def __call__(self, module=None, *args, **kwargs):
        import transformers.dynamic_module_utils as td

        # Nested apply, or another instance owns the active replacement: leave it in
        # place so whoever installed it stays responsible for restoring the real one.
        if getattr(td.check_imports, _MARKER, False):
            return module

        def check_imports(filename) -> List[str]:
            from transformers.dynamic_module_utils import get_relative_imports
            return get_relative_imports(filename)

        setattr(check_imports, _MARKER, True)
        self._origin = td.check_imports
        td.check_imports = check_imports
        return module

    def unpatch(self, module=None, *args, **kwargs):
        if self._origin is None:
            return module
        import transformers.dynamic_module_utils as td

        # Only take back what we installed; a later patcher owns anything else.
        if getattr(td.check_imports, _MARKER, False):
            td.check_imports = self._origin
        self._origin = None
        return module
