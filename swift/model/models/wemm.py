# Copyright (c) ModelScope Contributors. All rights reserved.
"""WeMM-Video: a Qwen3.5/3.6 backbone plus a Whisper + Q-Former audio tower, shipped as
trust-remote-code classes (``WeMMVideoForConditionalGeneration``).

The checkpoint's remote code targets transformers 5.2. Newer releases removed a few APIs it
calls during load/forward; the compatibility shims below restore only those symbols on the
remote classes, leaving the installed transformers untouched for other models.
"""
import importlib
from contextlib import contextmanager

import torch
from transformers import PreTrainedModel

from swift.template import TemplateType
from ..constant import MLLMModelType
from ..model_arch import MLLMModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..register import ModelLoader, register_model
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
    bert_module = importlib.import_module(f'{package}.h5_modeling_bert')
    bert_model = getattr(bert_module, 'BertModel', None)
    if bert_model is not None and not hasattr(bert_model, 'invert_attention_mask'):
        bert_model.invert_attention_mask = _invert_attention_mask

    modeling_module = importlib.import_module(module_name)
    # The remote forward picks Liger from import availability alone. That loss ignores swift's
    # loss_scale and has crashed in the fused kernel during smoke training; the standard CE path
    # keeps swift's own loss handling authoritative.
    if hasattr(modeling_module, '_has_liger_kernel'):
        modeling_module._has_liger_kernel = False
    for cache_name in ('Qwen3_5DynamicCache', 'Qwen3_5MoeDynamicCache'):
        cache_cls = getattr(modeling_module, cache_name, None)
        if cache_cls is not None and not hasattr(cache_cls, 'get_query_offset'):
            cache_cls.get_query_offset = _get_query_offset


class WeMMVideoLoader(ModelLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        # The auto_map only declares AutoModel/AutoModelForImageTextToText; the CausalLM default
        # cannot resolve WeMMVideoForConditionalGeneration.
        from transformers import AutoModelForImageTextToText
        self.auto_model_cls = self.auto_model_cls or AutoModelForImageTextToText
        _disable_cudnn_sdpa_for_head_dim_256(config)
        with _compat_use_kernelized_func():
            model = super().get_model(model_dir, config, processor, model_kwargs)
        _compat_remote_model(model)
        return model


def _models() -> ModelGroup:
    return ModelGroup([
        Model('WeChat-Vision/WeMM-Video-2B', 'tencent/WeMM-Video-2B'),
        Model('WeChat-Vision/WeMM-Video-4B', 'tencent/WeMM-Video-4B'),
        Model('WeChat-Vision/WeMM-Video-9B', 'tencent/WeMM-Video-9B'),
        Model('WeChat-Vision/WeMM-Video-35BA3B', 'tencent/WeMM-Video-35BA3B'),
    ])


register_model(
    ModelMeta(
        MLLMModelType.wemm_video,
        [_models()],
        WeMMVideoLoader,
        template=TemplateType.wemm_video,
        model_arch=MLLMModelArch.wemm_video,
        architectures=['WeMMVideoForConditionalGeneration'],
        requires=['transformers>=5.2.0', 'torchcodec', 'soundfile', 'scipy'],
        tags=['vision', 'video', 'audio'],
    ))
