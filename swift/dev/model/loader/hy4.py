# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import ModelArch, ModelLoader, register_model


@register_model
class HY4FlashLoader(ModelLoader):
    model_type = 'hy_v4_flash'
    model_cls = 'transformers.models.hy_v4_flash.modeling_hy_v4_flash:HYV4FlashForConditionalGeneration'
    architectures = ['HYV4FlashForConditionalGeneration']
    template = 'hy_v4_flash'
    requires = ['transformers>=5.23.0']
    is_moe = True
    is_multimodal = True
    tags = ['vision', 'video']
    models = [
        ('Tencent-Hunyuan/Hy4-flash', 'tencent/Hy4-flash'),
        ('Tencent-Hunyuan/Hy4-flash-FP8', 'tencent/Hy4-flash-FP8'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            vision_tower='model.vision_tower',
            moe_block='HYV4FlashMoE',
        )

    def process_config(self, config):
        text_config = getattr(config, 'text_config', config)
        if getattr(text_config, 'output_router_logits', False):
            text_config.output_router_logits = False
        return config

    def build_model(self, model_dir, config, processor, **kwargs):
        kwargs.setdefault('attn_implementation', 'eager')
        return super().build_model(model_dir, config, processor, **kwargs)
