# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


@register_model
class HunyuanOcrLoader(ModelLoader):
    """HunyuanOCR vision-language. Defaults the attention kernel to ``eager`` unless the user passed
    ``--attn_impl``; ``setdefault`` never overrides an explicit choice."""

    model_type = 'hunyuan_ocr'
    model_cls = 'transformers:HunYuanVLForConditionalGeneration'
    architectures = ['HunYuanVLForConditionalGeneration']
    template = 'hunyuan_ocr'
    requires = ['transformers>=4.49.0']
    is_multimodal = True
    tags = ['vision']
    models = [('Tencent-Hunyuan/HunyuanOCR', 'tencent/HunyuanOCR')]

    @property
    def model_arch(self) -> ModelArch:
        # The native HunYuanVL arch nests both towers under ``model``: there is no separate
        # aligner module (the vision tower's pooled output is scattered into the embeddings).
        return ModelArch(language_model='model.language_model', vision_tower='model.vision_tower')

    def build_model(self, model_dir, config, processor, **kwargs):
        kwargs.setdefault('attn_implementation', 'eager')
        return super().build_model(model_dir, config, processor, **kwargs)

    def build_processor(self, model_dir, config, **kwargs):
        # The checkpoint tokenizer_config ships no image-token mapping, which HunYuanVLProcessor requires; derive
        # the tokens and ids from the config and hand the prepared tokenizer to AutoProcessor.
        from transformers import AutoProcessor, AutoTokenizer
        kwargs.setdefault('trust_remote_code', True)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=kwargs['trust_remote_code'])
        for name in ('image', 'image_start', 'image_end', 'image_newline'):
            tid = getattr(config, name + '_token_id', None)
            if tid is not None:
                setattr(tokenizer, name + '_token', tokenizer.convert_ids_to_tokens(tid))
                setattr(tokenizer, name + '_token_id', tid)
        processor = AutoProcessor.from_pretrained(model_dir, tokenizer=tokenizer, **kwargs)
        # HunYuanVLProcessor exposes no pad_id, but the hunyuan_ocr template builds the attention
        # mask from processor.pad_id; derive it from the tokenizer's pad token.
        if getattr(processor, 'pad_id', None) is None:
            processor.pad_id = tokenizer.pad_token_id
        return processor
