# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import ModelArch, ModelLoader, register_model


@register_model
class HY4FlashLoader(ModelLoader):
    model_type = 'hy_v4_flash'
    model_cls = 'transformers.models.hy_v4_flash.modeling_hy_v4_flash:HYV4FlashForConditionalGeneration'
    architectures = ['HYV4FlashForConditionalGeneration']
    template = 'hy_v4_flash'
    is_moe = True
    is_multimodal = True
    tags = ['vision', 'video']
    models = [('Tencent-Hunyuan/Hy4-flash', 'tencent/Hy4-flash')]

    def process_config(self, config):
        config.output_router_logits = False
        return config

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model=['model.language_model', 'lm_head'], vision_tower='model.vision_tower')
