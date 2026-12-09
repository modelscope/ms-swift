# Copyright (c) ModelScope Contributors. All rights reserved.
"""Serialize the remote-code module cache write for ``trust_remote_code`` models.

transformers' cache copy is only thread-safe; concurrent ranks can import a file another is still
writing (truncated-source SyntaxError under cold cache). Wrap ``get_cached_module_file`` in a
``processing_lock`` keyed per (repo, module file); ``sticky=True`` so a rank arriving after the file
is in place proceeds instead of waiting for a new round.
"""
from twinkle.patch import Patch
from twinkle.utils.parallel import processing_lock

_MARKER = '_swift_locked_dynamic_module'


class TransformersDynamicModulePatch(Patch):
    """Put ``dynamic_module_utils.get_cached_module_file`` behind ``processing_lock``."""

    def __init__(self):
        self._origin = None

    def __call__(self, module=None, *args, **kwargs):
        import transformers.dynamic_module_utils as td

        # Nested apply, or another instance owns the active replacement: leave it in place so
        # whoever installed it stays responsible for restoring the real one.
        if getattr(td.get_cached_module_file, _MARKER, False):
            return module

        origin = td.get_cached_module_file

        def get_cached_module_file(pretrained_model_name_or_path, module_file, *args, **kwargs):
            key = f'dynamic_module:{pretrained_model_name_or_path}:{module_file}'
            with processing_lock(key, sticky=True):
                return origin(pretrained_model_name_or_path, module_file, *args, **kwargs)

        setattr(get_cached_module_file, _MARKER, True)
        self._origin = origin
        td.get_cached_module_file = get_cached_module_file
        return module

    def unpatch(self, module=None, *args, **kwargs):
        if self._origin is None:
            return module
        import transformers.dynamic_module_utils as td

        # Only take back what we installed; a later patcher owns anything else.
        if getattr(td.get_cached_module_file, _MARKER, False):
            td.get_cached_module_file = self._origin
        self._origin = None
        return module
