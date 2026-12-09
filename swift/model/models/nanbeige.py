# Copyright (c) ModelScope Contributors. All rights reserved.
"""Nanbeige4.3 support (looped decoder run for `num_loops` passes over the same layers).

The released remote code targets transformers 4.5x. Under transformers 5 `from_pretrained`
builds the model on the meta device and materialises non-persistent buffers with
`to_empty()`, so `RotaryEmbedding.inv_freq` keeps uninitialised memory and the first forward
returns NaN. The released config also sets `use_cache=false`: both loops reuse the same decoder
layers, so one KV slot per layer cannot represent both passes. Both facts are handled after
loading instead of patching the remote modeling file.
"""
import torch

from swift.template import TemplateType
from ..constant import LLMModelType
from ..model_meta import Model, ModelGroup, ModelMeta
from ..register import ModelLoader, register_model


@torch.no_grad()
def _restore_rotary_buffers(model) -> int:
    count = 0
    for module in model.modules():
        inv_freq = getattr(module, 'inv_freq', None)
        if not isinstance(inv_freq, torch.Tensor) or not hasattr(module, 'dim') or not hasattr(module, 'base'):
            continue
        # Reproduce the remote `__init__`: fp32 on CPU, then the same dtype cast as from_pretrained.
        restored = 1.0 / (module.base**(torch.arange(0, module.dim, 2, dtype=torch.int64).float() / module.dim))
        if restored.shape != inv_freq.shape:
            raise ValueError(f'Nanbeige RoPE shape mismatch: {restored.shape} vs {inv_freq.shape}.')
        module.inv_freq = restored.to(device=inv_freq.device, dtype=inv_freq.dtype)
        # The remote forward rebuilds cos/sin per call; the precomputed 524288-entry caches are unused.
        for name in ('_cos_cached', '_sin_cached'):
            if getattr(module, name, None) is not None:
                setattr(module, name, torch.zeros(0, device=inv_freq.device, dtype=inv_freq.dtype))
        count += 1
    return count


class NanbeigeLoader(ModelLoader):

    def get_model(self, model_dir, config, processor, model_kwargs):
        model = super().get_model(model_dir, config, processor, model_kwargs)
        if model is None or self.return_dummy_model:
            return model
        scaling = getattr(config, 'rope_scaling', None) or {}
        rope_type = scaling.get('rope_type', scaling.get('type', 'default'))
        if rope_type != 'default':
            raise NotImplementedError(f'Nanbeige RoPE scaling ({rope_type}) is not restored by the loader; '
                                      'only the released default RoPE is supported.')
        count = _restore_rotary_buffers(model)
        if count == 0:
            raise RuntimeError('Nanbeige loader found no RotaryEmbedding buffers to restore.')
        # transformers>=5 expects `{target: source}`; the remote class still declares a list and the
        # released config does not tie embeddings, which breaks `save_pretrained` after a merge.
        model._tied_weights_keys = {}
        model.config.use_cache = False
        return model

    def _init_generation_config(self, model, model_dir):
        super()._init_generation_config(model, model_dir)
        if getattr(model, 'generation_config', None) is not None:
            model.generation_config.use_cache = False


register_model(
    ModelMeta(
        LLMModelType.nanbeige,
        [ModelGroup([
            Model('nanbeige/Nanbeige4.3-3B', 'Nanbeige/Nanbeige4.3-3B'),
        ])],
        NanbeigeLoader,
        template=TemplateType.nanbeige,
        architectures=['NanbeigeForCausalLM'],
        additional_saved_files=['generation_config.json'],
        tags=['text'],
    ))
