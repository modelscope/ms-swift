# Copyright (c) ModelScope Contributors. All rights reserved.
"""WeMM-Embedding's own forward and save paths.

* ``inner.forward``: the remote code exposes two forwards (``forward`` for DeepSpeed and
  ``origin_forward``); an ``inputs_embeds``-only call must take the original one.
* ``save_pretrained`` rewrites ``config.json``'s ``architectures`` back to
  ``Qwen3_5ForConditionalGeneration``, so an exported checkpoint loads through the plain path.
* The checkpoint's own ``architectures`` is reset on the live config for the same reason.

v4 additionally replaced the top-level ``forward`` with a call into the checkpoint's ``embedding``
head. v5's embedding task already swaps the output head for a feature-extraction hook and pools in
the processor, so that replacement is deliberately not applied here -- installing both would leave
the readout to whichever patch ran last.
"""
import json
import os
from types import MethodType

from twinkle.patch import Patch

_ARCHITECTURES = ['Qwen3_5ForConditionalGeneration']


class WeMMEmbeddingPatch(Patch):
    """Route ``inputs_embeds`` calls to ``origin_forward`` and keep the exported config loadable."""

    def __init__(self):
        self._inner = None
        self._origin_inner_forward = None
        self._origin_save_pretrained = None

    def __call__(self, module, *args, **kwargs):
        module.config.architectures = list(_ARCHITECTURES)

        inner = getattr(module, 'model', None) or module
        visual = getattr(inner, 'visual', None)
        if visual is not None and hasattr(inner, 'origin_forward'):
            deepspeed_forward = inner.forward.__func__
            original_forward = inner.origin_forward.__func__

            def wemm_forward(self, *args, **kwargs):
                if kwargs.get('input_ids') is None and kwargs.get('inputs_embeds') is not None:
                    return original_forward(self, *args, **kwargs)
                return deepspeed_forward(self, *args, **kwargs)

            self._inner = inner
            self._origin_inner_forward = inner.forward
            inner.forward = MethodType(wemm_forward, inner)

        origin_save_pretrained = module.save_pretrained

        def save_pretrained(*args, **kwargs):
            result = origin_save_pretrained(*args, **kwargs)
            module.config.architectures = list(_ARCHITECTURES)
            if len(args) > 1:
                save_dir = args[1]
            else:
                save_dir = kwargs.get('save_directory') or kwargs.get('output_dir')
                if save_dir is None and args:
                    save_dir = args[0]
            if save_dir:
                config_path = os.path.join(str(save_dir), 'config.json')
                if os.path.exists(config_path):
                    with open(config_path, 'r', encoding='utf-8') as f:
                        saved_config = json.load(f)
                    saved_config['architectures'] = list(_ARCHITECTURES)
                    with open(config_path, 'w', encoding='utf-8') as f:
                        json.dump(saved_config, f, indent=2, ensure_ascii=False)
            return result

        self._origin_save_pretrained = origin_save_pretrained
        module.save_pretrained = save_pretrained
        return module

    def unpatch(self, module, *args, **kwargs):
        if self._inner is not None and self._origin_inner_forward is not None:
            self._inner.forward = self._origin_inner_forward
            self._inner = None
            self._origin_inner_forward = None
        if self._origin_save_pretrained is not None:
            module.save_pretrained = self._origin_save_pretrained
            self._origin_save_pretrained = None
        return module
