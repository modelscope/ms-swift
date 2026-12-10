# Copyright (c) ModelScope Contributors. All rights reserved.
# LFM3 runs its 13 short-conv layers through plain F.conv1d (the hub causal_conv1d kernels
# only cover widths 2-4), so it trains without any extra kernels.
from transformers import PreTrainedModel

from swift.template import TemplateType
from ..constant import LLMModelType, MLLMModelType
from ..model_arch import MLLMModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..register import ModelLoader, register_model


class LFM3VLLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        # The checkpoint's auto_map (and transformers' own mapping) registers LFM3-VL under
        # AutoModelForImageTextToText only; the AutoModelForCausalLM default cannot load it.
        from transformers import AutoModelForImageTextToText
        self.auto_model_cls = self.auto_model_cls or AutoModelForImageTextToText
        return super().get_model(model_dir, *args, **kwargs)


register_model(
    ModelMeta(
        LLMModelType.lfm3,
        [
            ModelGroup([
                Model('LiquidAI/LFM3-1.7B', 'LiquidAI/LFM3-1.7B'),
                Model('LiquidAI/LFM3-1.7B-Base', 'LiquidAI/LFM3-1.7B-Base'),
            ])
        ],
        ModelLoader,
        template=TemplateType.lfm3,
        architectures=['Lfm3ForCausalLM'],
        requires=['transformers>=5.23'],
        tags=['text'],
    ))

register_model(
    ModelMeta(
        MLLMModelType.lfm3_vl,
        [ModelGroup([
            Model('LiquidAI/LFM3-VL-2B', 'LiquidAI/LFM3-VL-2B'),
        ])],
        LFM3VLLoader,
        template=TemplateType.lfm3_vl,
        model_arch=MLLMModelArch.lfm3_vl,
        architectures=['Lfm3VlForConditionalGeneration'],
        requires=['transformers>=5.23'],
        tags=['vision', 'video'],
    ))
