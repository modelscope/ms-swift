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

    def build_config(self, model_dir: str, **kwargs):
        self.compat_torch_fx_flag()
        config = super().build_config(model_dir, **kwargs)
        self.compat_tie_weights(config, model_dir)
        return config

    def build_model(self, model_dir: str, config, processor, **kwargs):
        self.compat_torch_fx_flag()
        self.compat_tie_weights(config, model_dir)
        with apply_context(None, TransformersIgnoreCheckImportsPatch()):
            return super().build_model(model_dir, config, processor, **kwargs)

    def process_config(self, config):
        config = super().process_config(config)
        # The remote class exposes _supports_sdpa as a property reading self.language_model, which is
        # unset during 5.x PreTrainedModel.__init__'s attn dispatch probe; eager skips that probe.
        # An explicit flash request still wins (postprocess_load_config writes it after this).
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
