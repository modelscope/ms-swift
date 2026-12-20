# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


@register_model
class GotOCR2HfLoader(ModelLoader):
    """GOT-OCR-2.0 (transformers-native)."""

    model_type = 'got_ocr2_hf'
    model_cls = 'transformers:GotOcr2ForConditionalGeneration'
    architectures = ['GotOcr2ForConditionalGeneration']
    template = 'got_ocr2_hf'
    tags = ['vision']
    is_multimodal = True
    models = [('stepfun-ai/GOT-OCR-2.0-hf', 'stepfun-ai/GOT-OCR-2.0-hf')]

    @property
    def model_arch(self) -> ModelArch:
        # transformers>=4.52 layout: model.* prefix.
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.multi_modal_projector',
            vision_tower='model.vision_tower',
        )


@register_model
class Step3VLLoader(ModelLoader):
    """Step3-VL: remote-code ``StepVLForConditionalGeneration`` (no in-tree class on transformers 5.5),
    loaded via ``AutoModelForCausalLM`` + trust_remote_code -- the checkpoints' own ``auto_map``
    registers only that Auto class (``modeling_step_vl.Step3VL10BForCausalLM``), so
    ``AutoModelForImageTextToText`` cannot resolve ``StepRoboticsConfig``.

    Two fixups: the top-level ``config.vocab_size`` is unset/stale, so it is copied from
    ``config.text_config``; and the checkpoint's weight names are flat while the class expects them
    nested under ``model.``, so ``key_mapping`` remaps on load (an explicit caller kwarg still wins).
    """

    model_type = 'step3_vl'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['StepVLForConditionalGeneration']
    template = 'step3_vl'
    requires = ['transformers>=4.57.0']
    tags = ['vision']
    is_multimodal = True
    models = [
        ('stepfun-ai/Step3-VL-10B-Base', 'stepfun-ai/Step3-VL-10B-Base'),
        ('stepfun-ai/Step3-VL-10B', 'stepfun-ai/Step3-VL-10B'),
    ]
    key_mapping = {
        '^vision_model': 'model.vision_model',
        r'^model(?!\.(language_model|vision_model))': 'model.language_model',
        'vit_large_projector': 'model.vit_large_projector',
    }

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.vit_large_projector',
            vision_tower='model.vision_model',
        )

    def process_config(self, config):
        config = super().process_config(config)
        config.vocab_size = config.text_config.vocab_size
        return config

    def build_model(self, model_dir, config, processor, **kwargs):
        kwargs.setdefault('key_mapping', self.key_mapping)
        return super().build_model(model_dir, config, processor, **kwargs)

    @staticmethod
    def compat_non_persistent_buffers(model) -> None:
        # The remote EncoderRope2D derives ``freqs_cache`` from inv_freq in __init__ instead of storing
        # it in the checkpoint; 5.x meta loading leaves it uninitialized, and the generic non-finite
        # guard in the base pass would then raise. Recompute it through the module's own no-arg builder
        # first and cast to the model's compute dtype (a float32 cache would upcast the bf16 tower's
        # hidden states and mismatch the bf16 conv weights downstream, M63 vit_downsampler).
        import torch

        for module in model.modules():
            cache = getattr(module, 'freqs_cache', None)
            builder = getattr(module, '_compute_2d_freqs', None)
            if cache is None or builder is None or cache.device.type == 'meta' or torch.isfinite(cache).all():
                continue
            module.register_buffer(
                'freqs_cache', builder().to(device=cache.device, dtype=model.dtype), persistent=False)
        ModelLoader.compat_non_persistent_buffers(model)

    def process_model(self, model):
        model = super().process_model(model)
        from types import MethodType

        # Remote Step3VL10BForCausalLM.get_input_embeddings() delegates to StepRoboticsModel's
        # get_input_embeddings(input_ids, ...) -- a non-standard signature that computes embeddings
        # rather than returning the module. twinkle calls the standard no-arg accessor (NEFTune /
        # tie_weights) -> TypeError missing input_ids (M63). Bind it to the real embed_tokens module.
        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

        model.get_input_embeddings = MethodType(get_input_embeddings, model)
        # transformers 5.x enable_input_require_grads walks EVERY PreTrainedModel submodule and calls
        # its no-arg get_input_embeddings(); the inner StepRoboticsModel carries the same non-standard
        # signature, so bind the standard accessor on it too (its embed_tokens is the same module).
        inner = getattr(model, 'model', None)
        if inner is not None and hasattr(inner, 'language_model'):

            def inner_get_input_embeddings(self):
                return self.language_model.embed_tokens

            inner.get_input_embeddings = MethodType(inner_get_input_embeddings, inner)
        return model
