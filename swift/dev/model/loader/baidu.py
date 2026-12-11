# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


@register_model
class Ernie4_5Loader(ModelLoader):
    model_type = 'ernie4_5'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Ernie4_5_ForCausalLM']
    template = 'ernie'
    models = [
        ('PaddlePaddle/ERNIE-4.5-0.3B-Base-PT', 'baidu/ERNIE-4.5-0.3B-PT'),
        ('PaddlePaddle/ERNIE-4.5-0.3B-PT', 'baidu/ERNIE-4.5-0.3B-PT'),
    ]


@register_model
class Ernie4_5MoeLoader(ModelLoader):
    model_type = 'ernie4_5_moe'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Ernie4_5_MoeForCausalLM']
    template = 'ernie'
    models = [
        ('PaddlePaddle/ERNIE-4.5-21B-A3B-Base-PT', 'baidu/ERNIE-4.5-21B-A3B-Base-PT'),
        ('PaddlePaddle/ERNIE-4.5-21B-A3B-PT', 'baidu/ERNIE-4.5-21B-A3B-PT'),
        ('PaddlePaddle/ERNIE-4.5-300B-A47B-Base-PT', 'baidu/ERNIE-4.5-300B-A47B-Base-PT'),
        ('PaddlePaddle/ERNIE-4.5-300B-A47B-PT', 'baidu/ERNIE-4.5-300B-A47B-PT'),
    ]


@register_model
class Ernie4_5MoeThinkingLoader(Ernie4_5MoeLoader):
    """The ERNIE-4.5 MoE Thinking checkpoint, which uses the ``ernie_thinking`` chat format."""

    model_type = 'ernie4_5_moe_thinking'
    architectures = []
    template = 'ernie_thinking'
    models = [('PaddlePaddle/ERNIE-4.5-21B-A3B-Thinking', 'baidu/ERNIE-4.5-21B-A3B-Thinking')]


@register_model
class PaddleOCR1_5Loader(ModelLoader):
    """PaddleOCR-VL-1.5/1.6: remote-code family; the transformers-native ``paddleocr_vl``
    implementation does not match these checkpoints. Must use ``AutoModelForCausalLM``: the
    checkpoint's ``auto_map`` does not cover ``AutoModelForImageTextToText``, which would silently
    fall back to the broken in-tree class. No ``architectures`` entry; resolution is by checkpoint id.
    """

    model_type = 'paddleocr_vl'
    model_cls = 'transformers:AutoModelForCausalLM'
    template = 'paddle_ocr_1_5'
    requires = ['transformers>=5.0']
    is_multimodal = True
    tags = ['vision']
    trust_remote_code = True
    models = [
        ('PaddlePaddle/PaddleOCR-VL-1.5', 'PaddlePaddle/PaddleOCR-VL-1.5'),
        ('PaddlePaddle/PaddleOCR-VL-1.6', 'PaddlePaddle/PaddleOCR-VL-1.6'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        # Remote-code layout is flat: visual / mlp_AR / model / lm_head sit directly on the top module.
        return ModelArch(
            language_model=['model', 'lm_head'],
            aligner='mlp_AR',
            vision_tower='visual',
        )


@register_model
class ErnieVLLoader(ModelLoader):
    """ERNIE-4.5-VL: a MoE VLM whose checkpoints ship their own configuration/modeling code.

    ``MOEAllGatherLayerV2`` is the ZeRO-3 leaf, declared via ``ModelArch.moe_block`` (matched by
    class name, no dynamic import). ``add_image_preprocess`` needs both model and processor, so it
    runs in ``build_model`` rather than ``process_model``.
    """

    model_type = 'ernie_vl'
    # The published auto_map registers AutoConfig / AutoModel / AutoModelForCausalLM only, so
    # AutoModelForImageTextToText cannot resolve the remote config class.
    model_cls = 'transformers:AutoModel'
    architectures = ['Ernie4_5_VLMoeForConditionalGeneration']
    template = 'ernie_vl'
    # The published checkpoints carry auto_map pointing at configuration_ernie4_5_vl /
    # modeling_ernie4_5_vl, so the config load needs remote code. twinkle's actor ctor calls
    # build_config(model_id) with no kwargs, where only this declaration can supply the flag.
    trust_remote_code = True
    requires = ['transformers>=4.52', 'moviepy']
    is_multimodal = True
    tags = ['vision']
    is_moe = True
    models = [
        ('PaddlePaddle/ERNIE-4.5-VL-28B-A3B-PT', 'baidu/ERNIE-4.5-VL-28B-A3B-PT'),
        ('PaddlePaddle/ERNIE-4.5-VL-424B-A47B-PT', 'baidu/ERNIE-4.5-VL-424B-A47B-PT'),
        ('PaddlePaddle/ERNIE-4.5-VL-28B-A3B-Base-PT', 'baidu/ERNIE-4.5-VL-28B-A3B-Base-PT'),
        ('PaddlePaddle/ERNIE-4.5-VL-424B-A47B-Base-PT', 'baidu/ERNIE-4.5-VL-424B-A47B-Base-PT'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model', 'lm_head'],
            aligner='model.resampler_model',
            vision_tower='vision_model',
            moe_block=['MOEAllGatherLayerV2'],
        )

    def build_model(self, model_dir, config, processor, **kwargs):
        model = super().build_model(model_dir, config, processor, **kwargs)
        model.add_image_preprocess(processor)
        return model

    def process_config(self, config):
        config = super().process_config(config)
        # Ernie4_5_VLMoEConfig.__init__ declares moe_use_hard_gate=True and assigns it, then calls
        # super().__init__(**kwargs); the parent Ernie4_5_MoEConfig.__init__ declares the same
        # parameter with default False and reassigns it, so the VL default is always clobbered.
        # With hard_gate False the modeling code passes gate=None into MOELayer, whose
        # use_correction_bias branch then reads self.gate.config and dies with
        # "'NoneType' object has no attribute 'config'". Restore the VL default only when the
        # checkpoint itself did not declare the key, so an explicit choice is still honoured.
        import json
        import os

        if getattr(config, 'moe_use_hard_gate', None) is not False:
            return config
        path = os.path.join(getattr(config, '_name_or_path', '') or '', 'config.json')
        try:
            with open(path, encoding='utf-8') as f:
                declared = json.load(f)
        except (OSError, ValueError):
            return config
        if 'moe_use_hard_gate' not in declared:
            config.moe_use_hard_gate = True
        return config


@register_model
class ErnieVLThinkingLoader(ErnieVLLoader):
    """Thinking checkpoint: same architecture, ``ernie_vl_thinking`` chat format."""

    model_type = 'ernie_vl_thinking'
    architectures = []  # template variant: reverse-lookup must land on `ernie_vl`
    template = 'ernie_vl_thinking'
    models = [('PaddlePaddle/ERNIE-4.5-VL-28B-A3B-Thinking', 'baidu/ERNIE-4.5-VL-28B-A3B-Thinking')]
