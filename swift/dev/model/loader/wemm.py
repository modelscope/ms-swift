# Copyright (c) ModelScope Contributors. All rights reserved.
"""WeMM-Video: a Qwen3.5/3.6 backbone plus a Whisper + Q-Former audio tower, shipped as
trust-remote-code classes (``WeMMVideoForConditionalGeneration``).

The checkpoint's remote code targets transformers 5.2. Newer releases removed a few APIs it
calls during load/forward; the compatibility shims below restore only those symbols on the
remote classes, leaving the installed transformers untouched for other models.
"""
from __future__ import annotations

import importlib
from contextlib import contextmanager

import torch
from transformers import PreTrainedModel

from .base import ModelArch, ModelLoader, register_model
from .qwen import _disable_cudnn_sdpa_for_head_dim_256


@contextmanager
def _compat_use_kernelized_func():
    """Let remote code written for transformers 5.2 import under newer releases.

    ``@use_kernelized_func(fn)`` now refuses to decorate ``fn`` unless ``fn`` is itself marked
    with ``@use_kernel_forward_from_hub``. The check runs while the remote module is imported, and
    only selects a hub kernel: falling back to the eager function is the supported behavior.
    """
    import transformers.integrations as integrations

    origin = getattr(integrations, 'use_kernelized_func', None)
    if origin is None:
        yield
        return

    def use_kernelized_func(*args, **kwargs):
        try:
            decorator = origin(*args, **kwargs)
        except ValueError:
            return lambda fn: fn

        def wrap(fn):
            try:
                return decorator(fn)
            except ValueError:
                return fn

        return wrap

    integrations.use_kernelized_func = use_kernelized_func
    try:
        yield
    finally:
        integrations.use_kernelized_func = origin


def _invert_attention_mask(self, encoder_attention_mask: torch.Tensor) -> torch.Tensor:
    """The transformers<5 implementation that the remote BertModel still calls."""
    if encoder_attention_mask.dim() == 3:
        extended = encoder_attention_mask[:, None, :, :]
    elif encoder_attention_mask.dim() == 2:
        extended = encoder_attention_mask[:, None, None, :]
    else:
        extended = encoder_attention_mask
    extended = extended.to(dtype=self.dtype)
    return (1.0 - extended) * torch.finfo(self.dtype).min


def _get_query_offset(self, layer_idx: int) -> int:
    """Cache protocol method added after transformers 5.2, used by ``masking_utils``."""
    return self.get_seq_length(layer_idx)


def _compat_remote_model(model: PreTrainedModel) -> None:
    module_name = type(model).__module__
    package = module_name.rsplit('.', 1)[0]
    try:
        bert_module = importlib.import_module(f'{package}.h5_modeling_bert')
    except ImportError:
        bert_module = None
    bert_model = getattr(bert_module, 'BertModel', None)
    if bert_model is not None and not hasattr(bert_model, 'invert_attention_mask'):
        bert_model.invert_attention_mask = _invert_attention_mask

    try:
        modeling_module = importlib.import_module(module_name)
    except ImportError:
        return
    # The remote forward picks Liger from import availability alone. That loss ignores swift's
    # loss_scale and has crashed in the fused kernel during smoke training; the standard CE path
    # keeps swift's own loss handling authoritative.
    if hasattr(modeling_module, '_has_liger_kernel'):
        modeling_module._has_liger_kernel = False
    for cache_name in ('Qwen3_5DynamicCache', 'Qwen3_5MoeDynamicCache'):
        cache_cls = getattr(modeling_module, cache_name, None)
        if cache_cls is not None and not hasattr(cache_cls, 'get_query_offset'):
            cache_cls.get_query_offset = _get_query_offset


@register_model
class WeMMVideoLoader(ModelLoader):
    model_type = 'wemm_video'
    # The auto_map only declares AutoModel/AutoModelForImageTextToText; the CausalLM default
    # cannot resolve WeMMVideoForConditionalGeneration.
    model_cls = 'transformers:AutoModelForImageTextToText'
    trust_remote_code = True
    architectures = ['WeMMVideoForConditionalGeneration']
    template = 'wemm_video'
    requires = ['transformers>=5.2.0', 'torchcodec', 'soundfile', 'scipy']
    tags = ['vision', 'video', 'audio']
    is_multimodal = True
    keeps_rope_parameters = True
    models = [
        ('WeChat-Vision/WeMM-Video-2B', 'tencent/WeMM-Video-2B'),
        ('WeChat-Vision/WeMM-Video-4B', 'tencent/WeMM-Video-4B'),
        ('WeChat-Vision/WeMM-Video-9B', 'tencent/WeMM-Video-9B'),
        ('WeChat-Vision/WeMM-Video-35BA3B', 'tencent/WeMM-Video-35BA3B'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner=['model.visual.merger', 'model.audio.audio_proj'],
            vision_tower=['model.visual', 'model.audio'],
        )

    def prepare(self, model_dir, **kwargs):
        from twinkle.patch import apply_context

        from swift.dev.patch.transformers_dynamic_module import TransformersDynamicModulePatch

        with apply_context(None, TransformersDynamicModulePatch()), _compat_use_kernelized_func():
            config, processor = super().prepare(model_dir, **kwargs)
            self._compat_preimport_remote_modeling(config, model_dir)
        return config, processor

    @staticmethod
    def _compat_preimport_remote_modeling(config, model_dir):
        # Dummy/meta builds (merge, quantize) call AutoModelForImageTextToText.from_config directly;
        # import the remote module once here under the shim so that call reuses the cached module.
        auto_map = getattr(config, 'auto_map', None) or {}
        class_ref = auto_map.get('AutoModelForImageTextToText') or auto_map.get('AutoModel')
        if not class_ref:
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        repo_id = getattr(config, '_name_or_path', None) or model_dir
        get_class_from_dynamic_module(class_ref, repo_id)

    def build_model(self, model_dir, config, processor, **kwargs):
        _disable_cudnn_sdpa_for_head_dim_256(config)
        with _compat_use_kernelized_func():
            model = super().build_model(model_dir, config, processor, **kwargs)
            _compat_remote_model(model)
        return model

    def build_model_from_config(self, config, processor, **kwargs):
        with _compat_use_kernelized_func():
            model = super().build_model_from_config(config, processor, **kwargs)
            _compat_remote_model(model)
        return model

    def process_model(self, model):
        model = super().process_model(model)
        _disable_cudnn_sdpa_for_head_dim_256(model.config)
        _compat_remote_model(model)
        return model
