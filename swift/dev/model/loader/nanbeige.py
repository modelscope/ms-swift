# Copyright (c) ModelScope Contributors. All rights reserved.
"""Nanbeige4.3 support (looped decoder run for `num_loops` passes over the same layers).

The released remote code targets transformers 4.5x. Under transformers 5 `from_pretrained` builds
the model on the meta device and materialises non-persistent buffers with `to_empty()`, so
`RotaryEmbedding.inv_freq` keeps uninitialised memory and the first forward returns NaN (the base
loader recomputes it). The released config also sets `use_cache=false`: both loops reuse the same
decoder layers, so one KV slot per layer cannot represent both passes. Both are handled after
loading instead of patching the remote modeling file.
"""
from __future__ import annotations

import torch

from .base import ModelLoader, register_model


def _release_rotary_caches(model) -> int:
    """Release the cos/sin caches of every rotary module; returns how many there are.

    The remote forward rebuilds cos/sin per call, so the precomputed 524288-entry caches are never
    read -- only resident.
    """
    count = 0
    for module in model.modules():
        inv_freq = getattr(module, 'inv_freq', None)
        recomputeable = getattr(module, 'rope_init_fn', None) is not None or (hasattr(module, 'dim')
                                                                              and hasattr(module, 'base'))
        if not recomputeable or not isinstance(inv_freq, torch.Tensor):
            continue
        for name in ('_cos_cached', '_sin_cached'):
            if getattr(module, name, None) is not None:
                setattr(module, name, torch.zeros(0, device=inv_freq.device, dtype=inv_freq.dtype))
        count += 1
    return count


@register_model
class NanbeigeLoader(ModelLoader):
    """Nanbeige4.3: remote-code ``modeling_nanbeige.py``, exported by transformers 4.5x.

    transformers>=5 loads the weights on the meta device and only materialises persistent buffers,
    leaving the non-persistent RoPE ``inv_freq`` at uninitialised memory (the base loader recomputes
    it); ``use_cache`` must also stay off because the looped decoder runs the same layers twice.
    """

    model_type = 'nanbeige'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['NanbeigeForCausalLM']
    template = 'nanbeige'
    additional_saved_files = ['generation_config.json']
    tags = ['text-generation']
    models = ['nanbeige/Nanbeige4.3-3B']

    def process_model(self, model):
        model = super().process_model(model)
        if model is None:
            return model
        scaling = getattr(model.config, 'rope_scaling', None) or {}
        rope_type = scaling.get('rope_type', scaling.get('type', 'default'))
        if rope_type != 'default':
            raise NotImplementedError(f'Nanbeige RoPE scaling ({rope_type}) is not restored by the loader; '
                                      'only the released default RoPE is supported.')
        count = _release_rotary_caches(model)
        if count == 0:
            raise RuntimeError('Nanbeige loader found no RotaryEmbedding buffer to recompute.')
        # transformers>=5 expects `{target: source}`; the remote class still declares a list and the
        # released config does not tie embeddings, which breaks `save_pretrained` after a merge.
        model._tied_weights_keys = {}
        model.config.use_cache = False
        if getattr(model, 'generation_config', None) is not None:
            model.generation_config.use_cache = False
        return model
