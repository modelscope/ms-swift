# Copyright (c) ModelScope Contributors. All rights reserved.

from transformers import PreTrainedModel

from swift.template import TemplateType
from ..constant import MLLMModelType
from ..model_arch import ModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..register import ModelLoader, register_model


class HunyuanVLLoader(ModelLoader):

    def get_config(self, model_dir: str):
        self.attn_impl = self.attn_impl or 'eager'
        return super().get_config(model_dir)

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import HunYuanVLForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or HunYuanVLForConditionalGeneration
        return super().get_model(model_dir, *args, **kwargs)


register_model(
    ModelMeta(
        MLLMModelType.hunyuan_ocr,
        [
            ModelGroup([
                Model('Tencent-Hunyuan/HunyuanOCR', 'tencent/HunyuanOCR'),
            ]),
        ],
        HunyuanVLLoader,
        template=TemplateType.hunyuan_ocr,
        architectures=['HunYuanVLForConditionalGeneration'],
        model_arch=ModelArch.hunyuan_vl,
        requires=['transformers>=4.49.0'],
    ))


class HYV4FlashLoader(ModelLoader):

    def get_config(self, model_dir: str):
        self.attn_impl = self.attn_impl or 'eager'
        config = super().get_config(model_dir)
        text_config = getattr(config, 'text_config', config)
        if getattr(text_config, 'output_router_logits', False):
            text_config.output_router_logits = False
        return config

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers.models.hy_v4_flash.modeling_hy_v4_flash import HYV4FlashForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or HYV4FlashForConditionalGeneration
        return super().get_model(model_dir, config, processor, model_kwargs)


register_model(
    ModelMeta(
        MLLMModelType.hy_v4_flash,
        [
            ModelGroup([
                Model('Tencent-Hunyuan/Hy4-flash', 'tencent/Hy4-flash'),
                Model('Tencent-Hunyuan/Hy4-flash-FP8', 'tencent/Hy4-flash-FP8'),
            ]),
        ],
        HYV4FlashLoader,
        template=TemplateType.hy_v4_flash,
        architectures=['HYV4FlashForConditionalGeneration'],
        model_arch=ModelArch.hy_v4_flash,
        requires=['transformers>=5.23.0'],
        tags=['vision', 'video'],
    ))
