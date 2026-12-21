# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from transformers import AutoProcessor
from twinkle.patch import apply_context

from swift.dev.patch import TransformersIgnoreCheckImportsPatch
from .base import ModelArch, ModelLoader, register_model


@register_model
class MinimaxM2Loader(ModelLoader):
    model_type = 'minimax_m2'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['MiniMaxM2ForCausalLM']
    template = 'minimax_m2'
    requires = ['transformers==4.57.1']
    models = [('MiniMax/MiniMax-M2', 'MiniMaxAI/MiniMax-M2')]


@register_model
class MinimaxM2_1Loader(MinimaxM2Loader):
    model_type = 'minimax_m2_1'
    architectures = []
    template = 'minimax_m2_1'
    models = [('MiniMax/MiniMax-M2.1', 'MiniMaxAI/MiniMax-M2.1')]


@register_model
class MinimaxM2_5Loader(MinimaxM2Loader):
    model_type = 'minimax_m2_5'
    architectures = []
    template = 'minimax_m2_5'
    models = [('MiniMax/MiniMax-M2.5', 'MiniMaxAI/MiniMax-M2.5')]


@register_model
class MinimaxM2_7Loader(MinimaxM2Loader):
    model_type = 'minimax_m2_7'
    architectures = []
    template = 'minimax_m2_7'
    models = [('MiniMax/MiniMax-M2.7', 'MiniMaxAI/MiniMax-M2.7')]


@register_model
class MinimaxM3VLLoader(ModelLoader):
    """MiniMax-M3 vision-language. The model code ships in-tree (generic
    ``AutoModelForImageTextToText``), but its *processor* is remote-code and must be built with
    ``trust_remote_code=True``."""

    model_type = 'minimax_m3_vl'
    model_cls = 'transformers:AutoModelForImageTextToText'
    architectures = ['MiniMaxM3SparseForConditionalGeneration']
    template = 'minimax_m3_vl'
    tags = ['vision', 'video']
    is_multimodal = True
    models = [('MiniMax/MiniMax-M3', 'MiniMaxAI/MiniMax-M3')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.multi_modal_projector',
            vision_tower='model.vision_tower',
        )

    def build_processor(self, model_dir, config, **kwargs):
        kwargs['trust_remote_code'] = True
        return AutoProcessor.from_pretrained(model_dir, **kwargs)


@register_model
class MiniMaxVLLoader(ModelLoader):
    """MiniMax-VL-01: remote-code ``MiniMaxVL01ForConditionalGeneration``. Does not support training.

    ``build_model`` ignores transformers' import check: the checkpoint's ``modeling_*.py`` declares
    imports the dependency checker rejects, so without it the dynamic-module import fails outright.
    ``build_processor`` re-attaches the three helpers the template calls
    (``MiniMaxVL01ProcessorKwargs`` / ``get_hw_multiple_of`` / ``get_num_token``) from the checkpoint's
    ``processing_minimax_vl_01`` module, which does not expose them on the processor instance.
    """

    model_type = 'minimax_vl'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiniMaxVL01ForConditionalGeneration']
    template = 'minimax_vl'
    tags = ['vision']
    is_multimodal = True
    is_moe = True
    models = [('MiniMax/MiniMax-VL-01', 'MiniMaxAI/MiniMax-VL-01')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['language_model'],
            aligner=['multi_modal_projector'],
            vision_tower=['vision_tower'],
        )

    @classmethod
    def compat_meta_model(cls, config, model_dir):
        cls.compat_torch_fx_flag()
        cls.compat_tie_weights(config, model_dir)

    @staticmethod
    def compat_non_persistent_buffers(model) -> None:
        # The remote text model sets self.slopes as a plain tensor attribute, so 5.x meta loading leaves it meta
        # and forward's slopes.to(device) raises; rebuild it through the class's own ALiBi slope builder.
        import torch

        for module in model.modules():
            slopes = getattr(module, 'slopes', None)
            builder = getattr(type(module), '_build_slope_tensor', None)
            if not isinstance(slopes, torch.Tensor) or slopes.device.type != 'meta' or builder is None:
                continue
            n_heads = getattr(getattr(module, 'config', None), 'num_attention_heads', None)
            if n_heads is None:
                continue
            device = next((p.device for p in module.parameters() if p.device.type != 'meta'), torch.device('cpu'))
            module.slopes = builder(n_heads).to(device)
        ModelLoader.compat_non_persistent_buffers(model)

    def build_model(self, model_dir: str, config, processor, **kwargs):
        with apply_context(None, TransformersIgnoreCheckImportsPatch()):
            return super().build_model(model_dir, config, processor, **kwargs)

    def process_model(self, model):
        model = super().process_model(model)
        self._patch_lightning_attention_training(model)
        return model

    @staticmethod
    def _patch_lightning_attention_training(model):
        # Two remote-code training gaps: LightningAttention.forward returns None in training (route it through
        # inference()'s differentiable block-decay path), and the checkpointing call drops slope_rate (restore it).
        import torch
        import types

        text_model = next((m for m in model.modules() if type(m).__name__ == 'MiniMaxText01Model'), None)
        slopes = getattr(text_model, 'slopes', None)
        if text_model is not None and isinstance(slopes, torch.Tensor):
            layers = text_model.layers
            n = len(layers)
            for idx, layer in enumerate(layers):
                factor = (1 - idx / (n - 1) + 1e-5) if n > 1 else 1.0
                attn = getattr(layer, 'self_attn', None)
                if attn is not None:
                    attn._slope_rate_override = (slopes.to(torch.float32) * factor).detach()

        for module in model.modules():
            if type(module).__name__ != 'MiniMaxText01LightningAttention':
                continue

            def _forward(self,
                         hidden_states,
                         attn_mask=None,
                         output_attentions=False,
                         past_key_value=None,
                         use_cache=False,
                         slope_rate=None,
                         **kwargs):
                if slope_rate is None:
                    slope_rate = getattr(self, '_slope_rate_override', None)
                    if slope_rate is not None:
                        slope_rate = slope_rate.to(hidden_states.device)
                return self.inference(hidden_states, attn_mask, output_attentions, past_key_value, use_cache,
                                      slope_rate)

            module.forward = types.MethodType(_forward, module)

    def process_config(self, config):
        config = super().process_config(config)
        # The remote _supports_sdpa property reads self.language_model, unset during 5.x __init__'s attn probe;
        # eager skips that probe, and an explicit flash request still wins (written after this).
        if getattr(config, '_attn_implementation', None) in (None, 'sdpa'):
            config._attn_implementation = 'eager'
        return config

    def build_processor(self, model_dir: str, config, **kwargs):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        with apply_context(None, TransformersIgnoreCheckImportsPatch()):
            processor = super().build_processor(model_dir, config, **kwargs)
            for name in ('MiniMaxVL01ProcessorKwargs', 'get_hw_multiple_of', 'get_num_token'):
                setattr(processor, name, get_class_from_dynamic_module(f'processing_minimax_vl_01.{name}', model_dir))
        return processor
