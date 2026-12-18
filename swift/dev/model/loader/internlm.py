# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


@register_model
class InternLMLoader(ModelLoader):
    model_type = 'internlm'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True  # InternLMForCausalLM ships in the checkpoint's modeling_*.py
    architectures = ['InternLMForCausalLM']
    template = 'internlm'
    models = [
        ('Shanghai_AI_Laboratory/internlm-chat-7b', 'internlm/internlm-chat-7b'),
        ('Shanghai_AI_Laboratory/internlm-7b', 'internlm/internlm-7b'),
        'Shanghai_AI_Laboratory/internlm-chat-7b-8k',
        ('Shanghai_AI_Laboratory/internlm-20b', 'internlm/internlm-20b'),
        ('Shanghai_AI_Laboratory/internlm-chat-20b', 'internlm/internlm-chat-20b'),
    ]


@register_model
class InternLM2Loader(ModelLoader):
    model_type = 'internlm2'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['InternLM2ForCausalLM']
    template = 'internlm2'
    requires = ['transformers>=4.38']
    models = [
        ('Shanghai_AI_Laboratory/internlm2-chat-1_8b', 'internlm/internlm2-chat-1_8b'),
        ('Shanghai_AI_Laboratory/internlm2-1_8b', 'internlm/internlm2-1_8b'),
        ('Shanghai_AI_Laboratory/internlm2-chat-1_8b-sft', 'internlm/internlm2-chat-1_8b-sft'),
        ('Shanghai_AI_Laboratory/internlm2-base-7b', 'internlm/internlm2-base-7b'),
        ('Shanghai_AI_Laboratory/internlm2-7b', 'internlm/internlm2-7b'),
        ('Shanghai_AI_Laboratory/internlm2-chat-7b', 'internlm/internlm2-chat-7b'),
        ('Shanghai_AI_Laboratory/internlm2-chat-7b-sft', 'internlm/internlm2-chat-7b-sft'),
        ('Shanghai_AI_Laboratory/internlm2-base-20b', 'internlm/internlm2-base-20b'),
        ('Shanghai_AI_Laboratory/internlm2-20b', 'internlm/internlm2-20b'),
        ('Shanghai_AI_Laboratory/internlm2-chat-20b', 'internlm/internlm2-chat-20b'),
        ('Shanghai_AI_Laboratory/internlm2-chat-20b-sft', 'internlm/internlm2-chat-20b-sft'),
        # math
        ('Shanghai_AI_Laboratory/internlm2-math-7b', 'internlm/internlm2-math-7b'),
        ('Shanghai_AI_Laboratory/internlm2-math-base-7b', 'internlm/internlm2-math-base-7b'),
        ('Shanghai_AI_Laboratory/internlm2-math-base-20b', 'internlm/internlm2-math-base-20b'),
        ('Shanghai_AI_Laboratory/internlm2-math-20b', 'internlm/internlm2-math-20b'),
        # 2.5
        ('Shanghai_AI_Laboratory/internlm2_5-1_8b-chat', 'internlm/internlm2_5-1_8b-chat'),
        ('Shanghai_AI_Laboratory/internlm2_5-1_8b', 'internlm/internlm2_5-1_8b'),
        ('Shanghai_AI_Laboratory/internlm2_5-7b', 'internlm/internlm2_5-7b'),
        ('Shanghai_AI_Laboratory/internlm2_5-7b-chat', 'internlm/internlm2_5-7b-chat'),
        ('Shanghai_AI_Laboratory/internlm2_5-7b-chat-1m', 'internlm/internlm2_5-7b-chat-1m'),
        ('Shanghai_AI_Laboratory/internlm2_5-20b', 'internlm/internlm2_5-20b'),
        ('Shanghai_AI_Laboratory/internlm2_5-20b-chat', 'internlm/internlm2_5-20b-chat'),
    ]


@register_model
class InternLM3Loader(ModelLoader):
    model_type = 'internlm3'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['InternLM3ForCausalLM']
    template = 'internlm2'
    requires = ['transformers>=4.48']
    models = [('Shanghai_AI_Laboratory/internlm3-8b-instruct', 'internlm/internlm3-8b-instruct')]

    @staticmethod
    def compat_loss_kwargs():
        """internlm3 remote code imports ``LossKwargs`` from ``transformers.utils``; 5.x removed this
        4.x loss-kwargs TypedDict. Re-provide it so the vendored import (and its TypedDict subclassing
        alongside FlashAttentionKwargs) resolves."""
        import transformers.utils as utils
        if hasattr(utils, 'LossKwargs'):
            return
        from typing import Optional, TypedDict

        class LossKwargs(TypedDict, total=False):
            num_items_in_batch: Optional[int]

        utils.LossKwargs = LossKwargs
        import transformers.utils.generic as generic
        if not hasattr(generic, 'LossKwargs'):
            generic.LossKwargs = LossKwargs

    def build_config(self, model_dir, **kwargs):
        self.compat_loss_kwargs()
        return super().build_config(model_dir, **kwargs)

    def build_model(self, model_dir, config, processor, **kwargs):
        self.compat_loss_kwargs()
        return super().build_model(model_dir, config, processor, **kwargs)

    def build_processor(self, model_dir, config, **kwargs):
        self.compat_loss_kwargs()
        return super().build_processor(model_dir, config, **kwargs)


@register_model
class InternVLLoader(ModelLoader):
    model_type = 'internvl'
    model_cls = 'transformers:AutoModelForImageTextToText'
    architectures = ['InternVLForConditionalGeneration']
    template = 'internvl_hf'
    # Highest floor across the merged groups (the GPT-OSS-hf checkpoint needs >=4.55.0); dev's
    # per-model_type `requires` takes the strictest, per the per-group-requires convention.
    requires = ['transformers>=4.55.0', 'timm']
    tags = ['vision', 'video']
    is_multimodal = True
    models = [
        'OpenGVLab/InternVL3-1B-hf',
        'OpenGVLab/InternVL3-2B-hf',
        'OpenGVLab/InternVL3-8B-hf',
        'OpenGVLab/InternVL3-9B-hf',
        'OpenGVLab/InternVL3-14B-hf',
        'OpenGVLab/InternVL3-38B-hf',
        'OpenGVLab/InternVL3-78B-hf',
        'OpenGVLab/InternVL3_5-1B-HF',
        'OpenGVLab/InternVL3_5-2B-HF',
        'OpenGVLab/InternVL3_5-4B-HF',
        'OpenGVLab/InternVL3_5-8B-HF',
        'OpenGVLab/InternVL3_5-14B-HF',
        'OpenGVLab/InternVL3_5-38B-HF',
        'OpenGVLab/InternVL3_5-30B-A3B-HF',
        'OpenGVLab/InternVL3_5-241B-A28B-HF',
        'OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview-HF',
    ]

    @property
    def model_arch(self) -> ModelArch:
        # transformers>=4.52 layout: model.* prefix.
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.multi_modal_projector',
            vision_tower='model.vision_tower',
        )


@register_model
class InternLM2RewardLoader(ModelLoader):
    """InternLM2 reward model: remote-code ``InternLM2ForRewardModel`` (absent from transformers 5.5);
    the checkpoint's ``auto_map`` points ``AutoModel`` at the reward class, so it loads via
    ``AutoModel`` + trust_remote_code. ``is_reward`` gives the num_labels=1 seq_cls default."""

    model_type = 'internlm2_reward'
    model_cls = 'transformers:AutoModel'
    trust_remote_code = True
    architectures = ['InternLM2ForRewardModel']
    template = 'internlm2_reward'
    is_reward = True
    requires = ['transformers>=4.38']
    models = [
        ('Shanghai_AI_Laboratory/internlm2-1_8b-reward', 'internlm/internlm2-1_8b-reward'),
        ('Shanghai_AI_Laboratory/internlm2-7b-reward', 'internlm/internlm2-7b-reward'),
        ('Shanghai_AI_Laboratory/internlm2-20b-reward', 'internlm/internlm2-20b-reward'),
    ]


# InternVL-Chat (remote-code, non -hf): other chat formats are family-qualified subclasses with
# architectures=[] so `InternVLChatModel` reverse-lookup stays on the base; distinct from `internvl` (-hf).


@register_model
class InternVLChatLoader(ModelLoader):
    """InternVL-Chat: remote-code ``InternVLChatModel`` -- an outer wrapper whose real LLM hangs off
    ``model.language_model``, so ``process_model`` proxies the top-level calls there.
    ``processor_cls`` is pinned to ``AutoTokenizer``: these checkpoints ship a
    ``preprocessor_config.json`` that would otherwise select ``AutoProcessor``, while the template
    does its own image preprocessing and needs the plain tokenizer."""

    model_type = 'internvl_chat'
    model_cls = 'transformers:AutoModel'
    processor_cls = 'transformers:AutoTokenizer'
    trust_remote_code = True
    architectures = ['InternVLChatModel']
    template = 'internvl'
    requires = ['transformers>=4.35', 'timm']
    tags = ['vision']
    is_multimodal = True
    models = [
        'OpenGVLab/Mini-InternVL-Chat-2B-V1-5',
        ('AI-ModelScope/InternVL-Chat-V1-5', 'OpenGVLab/InternVL-Chat-V1-5'),
        ('AI-ModelScope/InternVL-Chat-V1-5-int8', 'OpenGVLab/InternVL-Chat-V1-5-int8'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model=['language_model'], aligner=['mlp1'], vision_tower=['vision_model'])

    def process_model(self, model):
        model = super().process_model(model)
        self.delegate_to_submodel(model, 'language_model')
        return model


@register_model
class InternVLChat2Loader(InternVLChatLoader):
    model_type = 'internvl_chat_v2'
    architectures = []  # template variant; `InternVLChatModel` stays owned by `internvl_chat`
    template = 'internvl2'
    requires = ['transformers>=4.36', 'timm']
    tags = ['vision', 'video']
    models = [
        'OpenGVLab/InternVL2-1B',
        'OpenGVLab/InternVL2-2B',
        'OpenGVLab/InternVL2-8B',
        'OpenGVLab/InternVL2-26B',
        'OpenGVLab/InternVL2-40B',
        'OpenGVLab/InternVL2-Llama3-76B',
        'OpenGVLab/InternVL2-2B-AWQ',
        'OpenGVLab/InternVL2-8B-AWQ',
        'OpenGVLab/InternVL2-26B-AWQ',
        'OpenGVLab/InternVL2-40B-AWQ',
        'OpenGVLab/InternVL2-Llama3-76B-AWQ',
        'OpenGVLab/InternVL2-8B-MPO',
        'OpenGVLab/InternVL2-Pretrain-Models:InternVL2-1B-Pretrain',
        'OpenGVLab/InternVL2-Pretrain-Models:InternVL2-2B-Pretrain',
        'OpenGVLab/InternVL2-Pretrain-Models:InternVL2-4B-Pretrain',
        'OpenGVLab/InternVL2-Pretrain-Models:InternVL2-8B-Pretrain',
        'OpenGVLab/InternVL2-Pretrain-Models:InternVL2-26B-Pretrain',
        'OpenGVLab/InternVL2-Pretrain-Models:InternVL2-40B-Pretrain',
        'OpenGVLab/InternVL2-Pretrain-Models:InternVL2-Llama3-76B-Pretrain',
    ]


@register_model
class InternVLChat2_5Loader(InternVLChatLoader):
    """InternVL2.5 and InternVL3: same ``internvl2_5`` template, merged under the stricter floor."""

    model_type = 'internvl_chat_v2_5'
    architectures = []
    template = 'internvl2_5'
    requires = ['transformers>=4.37.2', 'timm']
    tags = ['vision', 'video']
    models = [
        'OpenGVLab/InternVL2_5-1B',
        'OpenGVLab/InternVL2_5-2B',
        'OpenGVLab/InternVL2_5-4B',
        'OpenGVLab/InternVL2_5-8B',
        'OpenGVLab/InternVL2_5-26B',
        'OpenGVLab/InternVL2_5-38B',
        'OpenGVLab/InternVL2_5-78B',
        'OpenGVLab/InternVL2_5-4B-AWQ',
        'OpenGVLab/InternVL2_5-8B-AWQ',
        'OpenGVLab/InternVL2_5-26B-AWQ',
        'OpenGVLab/InternVL2_5-38B-AWQ',
        'OpenGVLab/InternVL2_5-78B-AWQ',
        'OpenGVLab/InternVL2_5-1B-MPO',
        'OpenGVLab/InternVL2_5-2B-MPO',
        'OpenGVLab/InternVL2_5-4B-MPO',
        'OpenGVLab/InternVL2_5-8B-MPO',
        'OpenGVLab/InternVL2_5-26B-MPO',
        'OpenGVLab/InternVL2_5-38B-MPO',
        'OpenGVLab/InternVL2_5-78B-MPO',
        # InternVL3 (same template, stricter floor)
        'OpenGVLab/InternVL3-1B-Pretrained',
        'OpenGVLab/InternVL3-2B-Pretrained',
        'OpenGVLab/InternVL3-8B-Pretrained',
        'OpenGVLab/InternVL3-9B-Pretrained',
        'OpenGVLab/InternVL3-14B-Pretrained',
        'OpenGVLab/InternVL3-38B-Pretrained',
        'OpenGVLab/InternVL3-78B-Pretrained',
        'OpenGVLab/InternVL3-1B-Instruct',
        'OpenGVLab/InternVL3-2B-Instruct',
        'OpenGVLab/InternVL3-8B-Instruct',
        'OpenGVLab/InternVL3-9B-Instruct',
        'OpenGVLab/InternVL3-14B-Instruct',
        'OpenGVLab/InternVL3-38B-Instruct',
        'OpenGVLab/InternVL3-78B-Instruct',
        'OpenGVLab/InternVL3-1B',
        'OpenGVLab/InternVL3-2B',
        'OpenGVLab/InternVL3-8B',
        'OpenGVLab/InternVL3-9B',
        'OpenGVLab/InternVL3-14B',
        'OpenGVLab/InternVL3-38B',
        'OpenGVLab/InternVL3-78B',
        'OpenGVLab/InternVL3-1B-AWQ',
        'OpenGVLab/InternVL3-2B-AWQ',
        'OpenGVLab/InternVL3-8B-AWQ',
        'OpenGVLab/InternVL3-9B-AWQ',
        'OpenGVLab/InternVL3-14B-AWQ',
        'OpenGVLab/InternVL3-38B-AWQ',
        'OpenGVLab/InternVL3-78B-AWQ',
        ('SenseNova/SenseNova-SI-InternVL3-2B', 'sensenova/SenseNova-SI-InternVL3-2B'),
        ('SenseNova/SenseNova-SI-InternVL3-8B', 'sensenova/SenseNova-SI-InternVL3-8B'),
        ('SenseNova/SenseNova-SI-1.1-InternVL3-2B', 'sensenova/SenseNova-SI-1.1-InternVL3-2B'),
        ('SenseNova/SenseNova-SI-1.1-InternVL3-8B', 'sensenova/SenseNova-SI-1.1-InternVL3-8B'),
    ]


@register_model
class InternVLChat3_5Loader(InternVLChatLoader):
    model_type = 'internvl_chat_v3_5'
    architectures = []
    template = 'internvl3_5'
    requires = ['transformers>=4.37.2', 'timm']
    tags = ['vision', 'video']
    models = [
        'OpenGVLab/InternVL3_5-1B-Pretrained',
        'OpenGVLab/InternVL3_5-2B-Pretrained',
        'OpenGVLab/InternVL3_5-4B-Pretrained',
        'OpenGVLab/InternVL3_5-8B-Pretrained',
        'OpenGVLab/InternVL3_5-14B-Pretrained',
        'OpenGVLab/InternVL3_5-38B-Pretrained',
        'OpenGVLab/InternVL3_5-30B-A3B-Pretrained',
        'OpenGVLab/InternVL3_5-241B-A28B-Pretrained',
        'OpenGVLab/InternVL3_5-1B-Instruct',
        'OpenGVLab/InternVL3_5-2B-Instruct',
        'OpenGVLab/InternVL3_5-4B-Instruct',
        'OpenGVLab/InternVL3_5-8B-Instruct',
        'OpenGVLab/InternVL3_5-14B-Instruct',
        'OpenGVLab/InternVL3_5-38B-Instruct',
        'OpenGVLab/InternVL3_5-30B-A3B-Instruct',
        'OpenGVLab/InternVL3_5-241B-A28B-Instruct',
        'OpenGVLab/InternVL3_5-1B-MPO',
        'OpenGVLab/InternVL3_5-2B-MPO',
        'OpenGVLab/InternVL3_5-4B-MPO',
        'OpenGVLab/InternVL3_5-8B-MPO',
        'OpenGVLab/InternVL3_5-14B-MPO',
        'OpenGVLab/InternVL3_5-38B-MPO',
        'OpenGVLab/InternVL3_5-30B-A3B-MPO',
        'OpenGVLab/InternVL3_5-241B-A28B-MPO',
        'OpenGVLab/InternVL3_5-1B',
        'OpenGVLab/InternVL3_5-2B',
        'OpenGVLab/InternVL3_5-4B',
        'OpenGVLab/InternVL3_5-8B',
        'OpenGVLab/InternVL3_5-14B',
        'OpenGVLab/InternVL3_5-38B',
        'OpenGVLab/InternVL3_5-30B-A3B',
        'OpenGVLab/InternVL3_5-241B-A28B',
    ]


@register_model
class InternVLChat3_5GptLoader(InternVLChatLoader):
    """The GPT-OSS-backed InternVL3.5 preview, which speaks its own chat format."""

    model_type = 'internvl_chat_v3_5_gpt'
    architectures = []
    template = 'internvl3_5_gpt'
    requires = ['transformers>=4.37.2', 'timm']
    tags = ['vision', 'video']
    models = ['OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview']
