# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


@register_model
class MiniCPMVLoader(ModelLoader):
    """MiniCPM-V (v1/v2): remote-code ``MiniCPMV``. The resampler is force-aligned to the model dtype,
    the inner ``llm`` handles the real language calls, and the model's slicing helpers are bound onto
    the processor when present."""

    model_type = 'minicpmv'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiniCPMV']
    template = 'minicpmv'
    requires = ['timm', 'transformers<4.42']
    tags = ['vision']
    is_multimodal = True
    models = [('OpenBMB/MiniCPM-V', 'openbmb/MiniCPM-V'), ('OpenBMB/MiniCPM-V-2', 'openbmb/MiniCPM-V-2')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model='llm', aligner='resampler', vision_tower='vpm')

    def build_model(self, model_dir, config, processor, **kwargs):
        model = super().build_model(model_dir, config, processor, **kwargs)
        model.resampler.to(model.dtype)
        # The navit Siglip tower emits fp32 last_hidden_state while the resampler is aligned to the model dtype;
        # cast its input to the resampler weight dtype so kv_proj does not mix fp32 activations with bf16 weights.
        self.compat_cast_module_inputs([model.resampler], next(model.resampler.parameters()).dtype)
        # transformers 5 leaves remote non-persistent sincos caches uninitialized; rebuild them.
        for module in model.modules():
            if hasattr(module, '_set_2d_pos_cache') and hasattr(module, 'max_size'):
                module._set_2d_pos_cache(module.max_size)
            if hasattr(module, '_set_temporal_pos_cache') and hasattr(module, 'max_temporal_size'):
                module._set_temporal_pos_cache(module.max_temporal_size)
        self.delegate_to_submodel(model, 'llm', ['generate', 'get_input_embeddings'])
        if hasattr(model, 'get_vllm_embedding') and hasattr(model, 'llm'):
            from types import MethodType

            remote_forward = type(model).forward
            llm_forward = getattr(model.llm, 'forward').__func__

            def _forward(self, data=None, **kwargs):
                if data is not None:
                    return remote_forward(self, data, **kwargs)
                if any(
                        kwargs.get(key) is not None
                        for key in ('pixel_values', 'vision_hidden_states', 'audio_features', 'audio_feature_lens',
                                    'audio_bounds')):
                    data = {
                        'input_ids': kwargs.pop('input_ids', None),
                        'pixel_values': kwargs.pop('pixel_values', None),
                        'image_bound': kwargs.pop('image_bound', None),
                        'tgt_sizes': kwargs.pop('tgt_sizes', None),
                        'position_ids': kwargs.pop('position_ids', None),
                        'temporal_ids': kwargs.pop('temporal_ids', None),
                        'audio_features': kwargs.pop('audio_features', None),
                        'audio_feature_lens': kwargs.pop('audio_feature_lens', None),
                        'audio_bounds': kwargs.pop('audio_bounds', None),
                    }
                    vision_hidden_states = kwargs.pop('vision_hidden_states', None)
                    if vision_hidden_states is not None:
                        data['vision_hidden_states'] = vision_hidden_states
                    return remote_forward(self, data, **kwargs)
                return llm_forward(self.llm, **kwargs)

            model.forward = MethodType(_forward, model)
        if hasattr(model, 'get_slice_image_placeholder'):
            from types import MethodType

            # MiniCPM-V's image slicing lives on the model; the template reaches it through the
            # processor, so bind the two methods across (needs both objects -> here, not process_model).
            processor.get_slice_image_placeholder = MethodType(model.get_slice_image_placeholder, processor)
            processor.transform = MethodType(model.transform, processor)
        return model


@register_model
class MiniCPMV2_5Loader(MiniCPMVLoader):
    model_type = 'minicpmv2_5'
    template = 'minicpmv2_5'
    requires = ['timm', 'transformers>=4.36']
    models = [('OpenBMB/MiniCPM-Llama3-V-2_5', 'openbmb/MiniCPM-Llama3-V-2_5')]


@register_model
class MiniCPMV2_6Loader(MiniCPMVLoader):
    model_type = 'minicpmv2_6'
    template = 'minicpmv2_6'
    requires = ['timm', 'transformers>=4.36', 'decord']
    tags = ['vision', 'video']
    models = [('OpenBMB/MiniCPM-V-2_6', 'openbmb/MiniCPM-V-2_6')]


@register_model
class MiniCPMV4Loader(MiniCPMVLoader):
    model_type = 'minicpmv4'
    template = 'minicpmv4'
    # The remote model instantiates native LlamaForCausalLM; its 5.x rotary embedding reads
    # config.rope_parameters as a dict during construction, so the rope-scaling compat must not null it.
    keeps_rope_parameters = True
    requires = ['timm', 'transformers>=4.36', 'decord']
    tags = ['vision', 'video']
    models = [('OpenBMB/MiniCPM-V-4', 'openbmb/MiniCPM-V-4')]


@register_model
class MiniCPMV4_5Loader(MiniCPMVLoader):
    model_type = 'minicpmv4_5'
    template = 'minicpmv4_5'
    # The remote model instantiates native Qwen3ForCausalLM; its 5.x rotary embedding reads
    # config.rope_parameters as a dict during construction, so the rope-scaling compat must not null it.
    keeps_rope_parameters = True
    requires = ['timm', 'transformers>=4.50,<5', 'decord']
    tags = ['vision', 'video']
    models = [('OpenBMB/MiniCPM-V-4_5', 'openbmb/MiniCPM-V-4_5')]

    def build_model(self, model_dir, config, processor, **kwargs):
        # Remote MiniCPMV.__init__(self, config) takes no dtype kwarg (4.x forwards it).
        self.compat_carry_dtype_on_config(config, kwargs)
        return super().build_model(model_dir, config, processor, **kwargs)


@register_model
class MiniCPMV4_6Loader(ModelLoader):
    """MiniCPM-V-4.6: transformers-native (``MiniCPMV4_6ForConditionalGeneration``, needs >=5.7.0)
    with the standard ``model.language_model`` layout -- no ``delegate_to_submodel`` and no
    processor-method binding. Its LLM's qwen3.5-style linear-attention sequence-parallel forward is
    owned by twinkle's SequenceParallelStrategy; this loader applies no linear-attention patch itself.
    """

    model_type = 'minicpmv4_6'
    model_cls = 'transformers:AutoModelForImageTextToText'
    architectures = ['MiniCPMV4_6ForConditionalGeneration']
    template = 'minicpmv4_6'
    requires = ['transformers>=5.7.0']
    tags = ['vision', 'video']
    is_multimodal = True
    models = [('OpenBMB/MiniCPM-V-4.6', 'openbmb/MiniCPM-V-4.6')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model'],
            aligner=['model.merger'],
            vision_tower=['model.vision_tower'],
        )


@register_model
class MiniCPMOLoader(MiniCPMVLoader):
    """MiniCPM-o (omni): adds an audio tower and gates TTS/audio init via env vars on the config."""

    model_type = 'minicpmo'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['MiniCPMO']
    template = 'minicpmo'
    requires = ['timm', 'transformers>=4.36', 'decord', 'soundfile']
    tags = ['vision', 'video', 'omni', 'audio']
    models = [('OpenBMB/MiniCPM-o-2_6', 'openbmb/MiniCPM-o-2_6')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model='llm', aligner='resampler', vision_tower=['vpm', 'apm'])

    def build_model(self, model_dir, config, processor, **kwargs):
        # Remote MiniCPMO.__init__(self, config) takes no dtype kwarg (transformers 4.51 forwards it).
        self.compat_carry_dtype_on_config(config, kwargs)
        return super().build_model(model_dir, config, processor, **kwargs)

    def process_config(self, config):
        from transformers.utils import strtobool

        from swift.dev.utils import get_env_args

        config.init_tts = strtobool(get_env_args('init_tts', str, 'false'))
        config.init_audio = strtobool(get_env_args('init_audio', str, 'true'))
        return config


@register_model
class MiniCPMO4_5Loader(MiniCPMOLoader):
    """MiniCPM-o-4_5: same remote-code ``MiniCPMO`` class and layout as 2_6, but its own chat template
    (``architectures=[]``; 2_6 owns the class name for reverse-lookup).

    **Not usable on transformers 5.x.** The ``transformers<5`` pin is deliberate: registering lets id
    matching resolve and the version check report the real conflict; ``minicpmo-utils==1.0.6`` is
    the package version the checkpoint's remote code was released against.
    """

    model_type = 'minicpmo4_5'
    architectures = []
    template = 'minicpmo4_5'
    requires = ['timm', 'transformers>=4.50,<5', 'decord', 'soundfile', 'minicpmo-utils==1.0.6']
    models = [('OpenBMB/MiniCPM-o-4_5', 'openbmb/MiniCPM-o-4_5')]


# ============================ MiniCPM text families ============================


@register_model
class MiniCPMTextLoader(ModelLoader):
    """MiniCPM dense text (2B/1B); reverse-lookup owner for ``MiniCPMForCausalLM``."""

    model_type = 'minicpm'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiniCPMForCausalLM']
    template = 'minicpm'
    requires = ['transformers>=4.36.0']
    models = [
        ('OpenBMB/MiniCPM-2B-sft-fp32', 'openbmb/MiniCPM-2B-sft-fp32'),
        ('OpenBMB/MiniCPM-2B-dpo-fp32', 'openbmb/MiniCPM-2B-dpo-fp32'),
        ('OpenBMB/MiniCPM-1B-sft-bf16', 'openbmb/MiniCPM-1B-sft-bf16'),
    ]

    def build_model(self, model_dir, config, processor, **kwargs):
        import torch
        model = super().build_model(model_dir, config, processor, **kwargs)
        # transformers 5 materializes remote non-persistent buffers uninitialized; rebuild the cached
        # RoPE tables this family computes in __init__ instead of storing in the checkpoint.
        for module in model.modules():
            if not (hasattr(module, 'inv_freq') and hasattr(module, '_set_cos_sin_cache') and hasattr(module, 'base')):
                continue
            device = module.inv_freq.device
            inv_freq = 1.0 / (
                module.base**(torch.arange(0, module.dim, 2, dtype=torch.float32, device=device) / module.dim))
            module.inv_freq = inv_freq
            module._set_cos_sin_cache(seq_len=module.max_position_embeddings, device=device, dtype=torch.float32)
        # The remote FlashAttention2 path requests fp32 rotary tables while SDPA and vLLM use the
        # model dtype; normalize the returned tables so both attention paths match serving.
        from types import MethodType
        model_dtype = next(model.parameters()).dtype
        for module in model.modules():
            if not (hasattr(module, 'cos_cached') and hasattr(module, 'sin_cached')
                    and hasattr(module, 'max_seq_len_cached')):
                continue

            def _forward(self, x, seq_len=None, _dtype=model_dtype):
                if seq_len > self.max_seq_len_cached:
                    self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=torch.float32)
                return (self.cos_cached[:seq_len].to(dtype=_dtype), self.sin_cached[:seq_len].to(dtype=_dtype))

            module.forward = MethodType(_forward, module)
        return model


@register_model
class MiniCPMChatMLLoader(MiniCPMTextLoader):
    model_type = 'minicpm_chatml'
    architectures = ['MiniCPMForCausalLM']
    template = 'chatml'
    requires = ['transformers>=4.36']
    models = [
        ('OpenBMB/MiniCPM-2B-128k', 'openbmb/MiniCPM-2B-128k'),
        ('OpenBMB/MiniCPM4-0.5B', 'openbmb/MiniCPM4-0.5B'),
        ('OpenBMB/MiniCPM4-8B', 'openbmb/MiniCPM4-8B'),
    ]


@register_model
class MiniCPMMoeLoader(MiniCPMTextLoader):
    model_type = 'minicpm_moe'
    architectures = ['MiniCPMForCausalLM']
    template = 'minicpm'
    requires = ['transformers>=4.36']
    is_moe = True
    models = [('OpenBMB/MiniCPM-MoE-8x2B', 'openbmb/MiniCPM-MoE-8x2B')]


@register_model
class MiniCPM3Loader(ModelLoader):
    model_type = 'minicpm3'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiniCPM3ForCausalLM']
    template = 'chatml'
    requires = ['transformers>=4.36']
    models = [('OpenBMB/MiniCPM3-4B', 'openbmb/MiniCPM3-4B')]


@register_model
class MiniCPM5Loader(ModelLoader):
    """MiniCPM5-1B: a plain in-tree ``LlamaForCausalLM`` checkpoint; an ``architectures=[]`` template
    variant so reverse-lookup for ``LlamaForCausalLM`` still resolves to ``llama``."""

    model_type = 'minicpm5'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = []  # template variant of the llama architecture; owner stays `llama`
    template = 'minicpm5'
    requires = ['transformers>=5.6']
    models = [
        ('OpenBMB/MiniCPM5-1B', 'openbmb/MiniCPM5-1B'),
        ('OpenBMB/MiniCPM5-1B-Base', 'openbmb/MiniCPM5-1B-Base'),
        ('OpenBMB/MiniCPM5-1B-SFT', 'openbmb/MiniCPM5-1B-SFT'),
    ]


@register_model
class MiniCPMV4_7Loader(MiniCPMV4_6Loader):
    """MiniCPM-V-4.7: the 4.6 layout on ``MiniCPMV4_7ForConditionalGeneration`` (transformers>=5.18);
    the 35B-A3B checkpoint is MoE, whose sparse block is a ZeRO-3 leaf.

    ``process_model`` applies :class:`~swift.dev.patch.minicpmv4_7.MiniCPMV47MergerLeafPatch`, which
    concatenates the merger's sharded output under ZeRO-3, and the build hooks nest a requested
    experts backend under ``text_config`` for the MoE checkpoint.
    """

    model_type = 'minicpmv4_7'
    architectures = ['MiniCPMV4_7ForConditionalGeneration']
    template = 'minicpmv4_7'
    requires = ['transformers>=5.18.0']
    models = [
        ('OpenBMB/MiniCPM-V-4.7-1B', 'openbmb/MiniCPM-V-4.7-1B'),
        ('OpenBMB/MiniCPM-V-4.7-35B-A3B', 'openbmb/MiniCPM-V-4.7-35B-A3B'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model'],
            aligner=['model.merger'],
            vision_tower=['model.vision_tower'],
            moe_block=['Qwen3_5MoeSparseMoeBlock'],
        )

    def process_model(self, model):
        model = super().process_model(model)
        from twinkle.patch import apply_patch

        from swift.dev.patch.minicpmv4_7 import MiniCPMV47MergerLeafPatch

        apply_patch(model, MiniCPMV47MergerLeafPatch())
        return model

    def build_model(self, model_dir, config, processor, **kwargs):
        # The MoE checkpoint keeps its experts under the composite config's text tower, so a
        # root-level experts backend never reaches them; nest it the way the checkpoint expects.
        if self.model_info.is_moe_model and kwargs.get('experts_impl') is not None:
            kwargs['experts_impl'] = {'text_config': kwargs['experts_impl']}
        return super().build_model(model_dir, config, processor, **kwargs)

    def build_model_from_config(self, config, processor, **kwargs):
        if self.model_info.is_moe_model and kwargs.get('experts_impl') is not None:
            kwargs['experts_implementation'] = {'text_config': kwargs.pop('experts_impl')}
        return super().build_model_from_config(config, processor, **kwargs)


@register_model
class MiniCPMOcrLoader(MiniCPMV4_6Loader):
    """MiniCPM-OCR: the 4.6 stack with a 4x downsample mode, which the template pins."""

    model_type = 'minicpm_ocr'
    architectures = ['MiniCPMOcrForConditionalGeneration']
    template = 'minicpm_ocr'
    requires = ['transformers>=5.21.0']
    models = [('OpenBMB/MiniCPM-OCR-1.0', 'openbmb/MiniCPM-OCR-1.0')]


@register_model
class MiniCPM5_2BLoader(MiniCPM5Loader):
    """MiniCPM5-2B: the same in-tree ``LlamaForCausalLM`` checkpoint as MiniCPM5-1B, with the 2B chat
    template (history reasoning kept)."""

    model_type = 'minicpm5_2b'
    template = 'minicpm5_2b'
    architectures = []  # template variant of minicpm5; owner stays `llama`
    models = [
        ('OpenBMB/MiniCPM5-2B', 'openbmb/MiniCPM5-2B'),
        ('OpenBMB/MiniCPM5-2B-Base', 'openbmb/MiniCPM5-2B-Base'),
        ('OpenBMB/MiniCPM5-2B-SFT', 'openbmb/MiniCPM5-2B-SFT'),
    ]
