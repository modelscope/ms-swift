# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


@register_model
class DeepseekLoader(ModelLoader):
    """DeepSeek-MoE v1: remote-code ``DeepseekForCausalLM`` loaded with trust_remote_code."""

    model_type = 'deepseek'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['DeepseekForCausalLM']
    template = 'deepseek'
    is_moe = True
    models = [
        ('deepseek-ai/deepseek-moe-16b-chat', 'deepseek-ai/deepseek-moe-16b-chat'),
        ('deepseek-ai/deepseek-moe-16b-base', 'deepseek-ai/deepseek-moe-16b-base'),
    ]


@register_model
class DeepseekLLMLoader(ModelLoader):
    """DeepSeek-LLM: dense ``LlamaForCausalLM`` checkpoints speaking the ``deepseek`` template;
    ``architectures`` is empty so reverse-lookup stays with the ``llama`` family."""

    model_type = 'deepseek_llm'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = []
    template = 'deepseek'
    models = [
        'deepseek-ai/deepseek-llm-7b-base',
        'deepseek-ai/deepseek-llm-7b-chat',
        'deepseek-ai/deepseek-llm-67b-base',
        'deepseek-ai/deepseek-llm-67b-chat',
    ]


@register_model
class DeepseekMathLoader(DeepseekLLMLoader):
    model_type = 'deepseek_math'
    tags = ['math']
    models = [
        'deepseek-ai/deepseek-math-7b-base',
        'deepseek-ai/deepseek-math-7b-instruct',
        'deepseek-ai/deepseek-math-7b-rl',
    ]


@register_model
class DeepseekCoderLoader(DeepseekLLMLoader):
    model_type = 'deepseek_coder'
    tags = ['coding']
    models = [
        'deepseek-ai/deepseek-coder-1.3b-base',
        'deepseek-ai/deepseek-coder-1.3b-instruct',
        'deepseek-ai/deepseek-coder-6.7b-base',
        'deepseek-ai/deepseek-coder-6.7b-instruct',
        'deepseek-ai/deepseek-coder-33b-base',
        'deepseek-ai/deepseek-coder-33b-instruct',
    ]


@register_model
class DeepseekV2Loader(ModelLoader):
    """DeepSeek-V2 / Coder-V2 (MoE); reverse-lookup owner for ``DeepseekV2ForCausalLM``."""

    model_type = 'deepseek_v2'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['DeepseekV2ForCausalLM']
    template = 'deepseek'
    requires = ['transformers>=4.39.3']
    is_moe = True
    models = [
        ('deepseek-ai/DeepSeek-Coder-V2-Instruct', 'deepseek-ai/DeepSeek-Coder-V2-Instruct'),
        ('deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct', 'deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct'),
        ('deepseek-ai/DeepSeek-Coder-V2-Base', 'deepseek-ai/DeepSeek-Coder-V2-Base'),
        ('deepseek-ai/DeepSeek-Coder-V2-Lite-Base', 'deepseek-ai/DeepSeek-Coder-V2-Lite-Base'),
        ('deepseek-ai/DeepSeek-V2-Lite', 'deepseek-ai/DeepSeek-V2-Lite'),
        ('deepseek-ai/DeepSeek-V2-Lite-Chat', 'deepseek-ai/DeepSeek-V2-Lite-Chat'),
        ('deepseek-ai/DeepSeek-V2', 'deepseek-ai/DeepSeek-V2'),
        ('deepseek-ai/DeepSeek-V2-Chat', 'deepseek-ai/DeepSeek-V2-Chat'),
    ]


@register_model
class DeepseekV2_5Loader(DeepseekV2Loader):
    model_type = 'deepseek_v2_5'
    architectures = []
    template = 'deepseek_v2_5'
    models = [
        ('deepseek-ai/DeepSeek-V2.5', 'deepseek-ai/DeepSeek-V2.5'),
        ('deepseek-ai/DeepSeek-V2.5-1210', 'deepseek-ai/DeepSeek-V2.5-1210'),
    ]


@register_model
class DeepseekV3Loader(ModelLoader):
    """DeepSeek-V3 / R1 / V3.1 (MoE); reverse-lookup owner for ``DeepseekV3ForCausalLM``. Its base
    group carries the ``deepseek_v2_5`` template; R1 / V3.1 / Kimi-K2 are template variants."""

    model_type = 'deepseek_v3'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['DeepseekV3ForCausalLM']
    template = 'deepseek_v2_5'
    requires = ['transformers>=4.39.3']
    is_moe = True
    models = [
        ('deepseek-ai/DeepSeek-V3-Base', 'deepseek-ai/DeepSeek-V3-Base'),
        ('deepseek-ai/DeepSeek-V3', 'deepseek-ai/DeepSeek-V3'),
        ('deepseek-ai/DeepSeek-V3-0324', 'deepseek-ai/DeepSeek-V3-0324'),
        ('cognitivecomputations/DeepSeek-V3-awq', 'cognitivecomputations/DeepSeek-V3-AWQ'),
        ('cognitivecomputations/DeepSeek-V3-0324-AWQ', 'cognitivecomputations/DeepSeek-V3-0324-AWQ'),
        ('deepseek-ai/DeepSeek-Prover-V2-7B', 'deepseek-ai/DeepSeek-Prover-V2-7B'),
        ('deepseek-ai/DeepSeek-Prover-V2-671B', 'deepseek-ai/DeepSeek-Prover-V2-671B'),
        ('unsloth/DeepSeek-V3-bf16', 'unsloth/DeepSeek-V3-bf16'),
        ('unsloth/DeepSeek-V3-0324-BF16', 'unsloth/DeepSeek-V3-0324-BF16'),
        ('unsloth/DeepSeek-Prover-V2-671B-BF16', 'unsloth/DeepSeek-Prover-V2-671B-BF16'),
    ]


@register_model
class DeepseekR1Loader(DeepseekV3Loader):
    model_type = 'deepseek_r1'
    architectures = []
    template = 'deepseek_r1'
    models = [
        ('deepseek-ai/DeepSeek-R1', 'deepseek-ai/DeepSeek-R1'),
        ('deepseek-ai/DeepSeek-R1-Zero', 'deepseek-ai/DeepSeek-R1-Zero'),
        ('deepseek-ai/DeepSeek-R1-0528', 'deepseek-ai/DeepSeek-R1-0528'),
        ('cognitivecomputations/DeepSeek-R1-awq', 'cognitivecomputations/DeepSeek-R1-AWQ'),
        ('cognitivecomputations/DeepSeek-R1-0528-AWQ', 'cognitivecomputations/DeepSeek-R1-0528-AWQ'),
        ('unsloth/DeepSeek-R1-BF16', 'unsloth/DeepSeek-R1-BF16'),
        ('unsloth/DeepSeek-R1-Zero-BF16', 'unsloth/DeepSeek-R1-Zero-BF16'),
        ('unsloth/DeepSeek-R1-0528-BF16', 'unsloth/DeepSeek-R1-0528-BF16'),
    ]


@register_model
class DeepseekV3_1Loader(DeepseekV3Loader):
    model_type = 'deepseek_v3_1'
    architectures = []
    template = 'deepseek_v3_1'
    models = [
        ('deepseek-ai/DeepSeek-V3.1-Base', 'deepseek-ai/DeepSeek-V3.1-Base'),
        ('deepseek-ai/DeepSeek-V3.1', 'deepseek-ai/DeepSeek-V3.1'),
        ('deepseek-ai/DeepSeek-V3.1-Terminus', 'deepseek-ai/DeepSeek-V3.1-Terminus'),
    ]


@register_model
class KimiK2Loader(DeepseekV3Loader):
    model_type = 'kimi_k2'
    architectures = []
    template = 'kimi_k2'
    # Kimi-K2 checkpoints ship remote DeepseekV3 code (auto_map), unlike native 5.x DeepSeek-V3.
    trust_remote_code = True
    models = [
        ('moonshotai/Kimi-K2-Base', 'moonshotai/Kimi-K2-Base'),
        ('moonshotai/Kimi-K2-Instruct', 'moonshotai/Kimi-K2-Instruct'),
        ('moonshotai/Kimi-K2-Instruct-0905', 'moonshotai/Kimi-K2-Instruct-0905'),
        ('moonshotai/Kimi-K2-Thinking', 'moonshotai/Kimi-K2-Thinking'),
    ]


# R1 distill checkpoints: plain Llama / Qwen bases with family-qualified model_types; architectures=[]
# keeps reverse-lookup for LlamaForCausalLM / Qwen3ForCausalLM / Qwen2ForCausalLM on `llama` / `qwen3` / `qwen2`.


@register_model
class DeepseekR1DistillLlamaLoader(ModelLoader):
    """R1 distilled into Llama: a plain in-tree ``LlamaForCausalLM``."""

    model_type = 'deepseek_r1_distill_llama'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = []  # template variant of the llama architecture; owner stays `llama`
    template = 'deepseek_r1'
    models = [
        ('deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B'),
        ('deepseek-ai/DeepSeek-R1-Distill-Llama-70B', 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B'),
    ]


@register_model
class DeepseekR1DistillQwen3Loader(ModelLoader):
    """R1-0528 distilled into Qwen3: a plain in-tree ``Qwen3ForCausalLM``."""

    model_type = 'deepseek_r1_distill_qwen3'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = []  # template variant of the qwen3 architecture; owner stays `qwen3`
    template = 'deepseek_r1'
    requires = ['transformers>=4.51']
    models = [('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B')]


@register_model
class DeepseekR1DistillQwen2Loader(ModelLoader):
    """R1 distilled into Qwen2.5, plus QwenLong-L1 on the same base: plain in-tree ``Qwen2ForCausalLM``."""

    model_type = 'deepseek_r1_distill_qwen2'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = []  # template variant of the qwen2 architecture; owner stays `qwen2`
    template = 'deepseek_r1'
    requires = ['transformers>=4.37']
    models = [
        ('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B'),
        ('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'),
        ('deepseek-ai/DeepSeek-R1-Distill-Qwen-14B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B'),
        ('deepseek-ai/DeepSeek-R1-Distill-Qwen-32B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B'),
        ('iic/QwenLong-L1-32B', 'Tongyi-Zhiwen/QwenLong-L1-32B'),
    ]


# ---------------------------- V3.2 / V4 (Megatron-primary) ----------------------------


@register_model
class DeepseekV32Loader(DeepseekV3Loader):
    """DeepSeek-V3.2 (incl. V3.2-Exp / -Speciale and DeepSeek-Math-V2): the ``DeepseekV32*`` classes
    are not in transformers 5.5, so the checkpoint's own modeling code loads via trust_remote_code.

    ``config_cls`` is an ordered pair: V3.2 only adds a sparse-attention (indexer) block on top of
    V3's config, so a plain ``DeepseekV3Config`` still parses the file when no V3.2 class is present
    -- enough for Megatron conversion / vLLM-SGLang inference. Shares V3's ``deepseek_v3_1`` template.
    """

    model_type = 'deepseek_v32'
    architectures = ['DeepseekV32ForCausalLM']
    template = 'deepseek_v3_1'
    trust_remote_code = True
    config_cls = (
        'transformers.models.deepseek_v32:DeepseekV32Config',
        'transformers.models.deepseek_v3:DeepseekV3Config',
    )

    models = [
        ('deepseek-ai/DeepSeek-V3.2', 'deepseek-ai/DeepSeek-V3.2'),
        ('deepseek-ai/DeepSeek-V3.2-Speciale', 'deepseek-ai/DeepSeek-V3.2-Speciale'),
        ('deepseek-ai/DeepSeek-V3.2-Exp', 'deepseek-ai/DeepSeek-V3.2-Exp'),
        ('deepseek-ai/DeepSeek-V3.2-Exp-Base', 'deepseek-ai/DeepSeek-V3.2-Exp-Base'),
        ('deepseek-ai/DeepSeek-Math-V2', 'deepseek-ai/DeepSeek-Math-V2'),
    ]


@register_model
class DeepseekV4Loader(ModelLoader):
    """DeepSeek-V4 (Flash / Pro): Megatron-primary (real training lives under ``swift/megatron``);
    ``DeepseekV4ForCausalLM`` is not in transformers 5.5, so on the HF path the checkpoint's own
    modeling code loads via trust_remote_code. Reverse-lookup owner for ``DeepseekV4ForCausalLM``."""

    model_type = 'deepseek_v4'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['DeepseekV4ForCausalLM']
    template = 'deepseek_v4'
    trust_remote_code = True
    is_moe = True
    models = [
        ('deepseek-ai/DeepSeek-V4-Flash', 'deepseek-ai/DeepSeek-V4-Flash'),
        ('deepseek-ai/DeepSeek-V4-Flash-Base', 'deepseek-ai/DeepSeek-V4-Flash-Base'),
        ('deepseek-ai/DeepSeek-V4-Pro', 'deepseek-ai/DeepSeek-V4-Pro'),
        ('deepseek-ai/DeepSeek-V4-Pro-Base', 'deepseek-ai/DeepSeek-V4-Pro-Base'),
    ]


@register_model
class DeepseekOCR2Loader(ModelLoader):
    """DeepSeek-OCR-2: remote-code ``DeepseekOCR2ForCausalLM`` -- a SAM tower plus a Qwen2 tower
    feeding a projector into the decoder.

    **Not usable on transformers 5.5 as it stands.** The ``transformers==4.46.3`` pin is deliberate:
    the checkpoint's own modeling code targets that era's internals (``easydict`` is also missing);
    relaxing the pin needs an actual load attempt against the checkpoint.
    """

    model_type = 'deepseek_ocr2'
    model_cls = 'transformers:AutoModel'
    architectures = ['DeepseekOCR2ForCausalLM']
    template = 'deepseek_ocr2'
    trust_remote_code = True
    requires = ['transformers==4.46.3', 'easydict']
    tags = ['vision']
    is_multimodal = True
    models = [('deepseek-ai/DeepSeek-OCR-2', 'deepseek-ai/DeepSeek-OCR-2')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.layers'],
            aligner=['model.projector'],
            vision_tower=['model.sam_model', 'model.qwen2_model'],
        )

    def build_model(self, model_dir, config, processor, **kwargs):
        # Remote DeepseekOCR2ForCausalLM.__init__(config) takes no dtype kwarg, but transformers 4.46
        # from_pretrained forwards it -> TypeError. Carry dtype on the config and drop the kwarg (M26).
        self.compat_carry_dtype_on_config(config, kwargs)
        return super().build_model(model_dir, config, processor, **kwargs)

    def process_model(self, model):
        # The remote DeepseekV2MoE dispatch does ``y = torch.empty_like(hidden_states)`` then
        # ``y[mask] = expert(hidden_states[mask])``. Under fp32-storage + bf16 autocast the MoE input is
        # fp32 (LayerNorm keeps fp32) while the expert linear runs bf16, so index_put raises a dtype
        # mismatch. Cast the MoE input to the compute dtype so empty_like matches the expert output (M26).
        import torch
        dtype = getattr(model.config, 'torch_dtype', None) or torch.bfloat16
        self.compat_cast_module_inputs([m for m in model.modules() if type(m).__name__ == 'DeepseekV2MoE'], dtype)
        return super().process_model(model)


@register_model
class DeepseekV4FlashLoader(DeepseekV4Loader):
    """DeepSeek-V4 Flash-0731 / Pro-0813: same weights layout as V4, the later chat template."""

    model_type = 'deepseek_v4_flash'
    template = 'deepseek_v4_flash'
    architectures = []  # template variant of deepseek_v4
    models = [
        ('deepseek-ai/DeepSeek-V4-Flash-0731', 'deepseek-ai/DeepSeek-V4-Flash-0731'),
        ('deepseek-ai/DeepSeek-V4-Pro-0813', 'deepseek-ai/DeepSeek-V4-Pro-0813'),
    ]


_V41_CONFIG_CLASSES = None


def _v41_config_classes():
    """The DeepSeek-V4.1 config classes, created once per process.

    Created lazily: ``transformers.models.deepseek_v4`` is absent on older transformers, which must
    still be able to import this module.
    """
    global _V41_CONFIG_CLASSES
    if _V41_CONFIG_CLASSES is not None:
        return _V41_CONFIG_CLASSES
    from huggingface_hub.dataclasses import strict
    from transformers import PretrainedConfig
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from typing import List, Optional

    # CSA2 widens the per-layer ratio vocabulary beyond V4's {0, 4, 128}.
    _csa2_ratio_to_layer_type = {
        0: 'sliding_attention',
        1: 'compressed_sparse_attention',
        2: 'heavily_compressed_attention',
        4: 'compressed_sparse_attention',
        128: 'heavily_compressed_attention',
    }

    @strict
    class DeepseekV41TextConfig(DeepseekV4Config):
        model_type = 'deepseek_v41_text'
        default_num_hash_layers = 0  # V4.1 drops the Hash-MoE bootstrap
        # CSA2 source-layer routing
        kv_source_layer_ids: Optional[List[int]] = None
        index_source_layer_ids: Optional[List[int]] = None
        candidate_source_layer_id: Optional[int] = None
        candidate_topk_blocks: Optional[int] = None
        candidate_block_size: Optional[int] = None

        def __post_init__(self, **kwargs):
            # DeepseekV4Config consumes the legacy `compress_ratios` and resolves it through a
            # module-level V4-only mapping. Resolve V4.1's wider ratio vocabulary on this
            # instance before delegating, avoiding process-global mutation and config-load races.
            compress_ratios = kwargs.pop('compress_ratios', None)
            if self.layer_types is None and compress_ratios is not None:
                self.layer_types = [_csa2_ratio_to_layer_type[ratio] for ratio in compress_ratios]
            super().__post_init__(**kwargs)
            # Keep the raw ratios for mcore-bridge, which needs to distinguish ratios 1/2 even
            # though both map to V4's public attention layer-type vocabulary.
            self.compress_ratios = compress_ratios
            # Store for vLLM compat (V4 config.json carries `num_hash_layers`
            # but V4.1 derives it from `default_num_hash_layers=0`).
            if not hasattr(self, 'num_hash_layers'):
                self.num_hash_layers = sum(1 for t in (self.mlp_layer_types or []) if t == 'hash_moe')

    class DeepseekV41VisionConfig(PretrainedConfig):
        model_type = 'deepseek_v41_vision'

    class DeepseekV41Config(PretrainedConfig):
        model_type = 'deepseek_v41'
        sub_configs = {'text_config': DeepseekV41TextConfig, 'vision_config': DeepseekV41VisionConfig}

        # mcore-bridge's _set_inv_freq reads config.rope_scaling and expects
        # the nested dict {'main': {…}, 'compress': {…}}.  The base class
        # property ``rope_scaling`` returns ``self.rope_parameters`` which,
        # via __getattr__ below, is intentionally flattened to the 'compress'
        # sub-dict for vLLM compat.  Override the property so mcore gets the
        # full nested dict while vLLM still gets the flat one via
        # ``config.rope_parameters``.
        @property
        def rope_scaling(self):
            return self.text_config.rope_parameters

        @rope_scaling.setter
        def rope_scaling(self, value):
            # Allow assignment (PretrainedConfig.__init__ may set it from
            # kwargs); silently ignore – the authoritative source is always
            # text_config.rope_parameters.
            pass

        def __init__(self, text_config=None, vision_config=None, image_token_id=None, **kwargs):
            if isinstance(text_config, dict):
                text_config = DeepseekV41TextConfig(**text_config)
            elif text_config is None:
                text_config = DeepseekV41TextConfig()
            if isinstance(vision_config, dict):
                vision_config = DeepseekV41VisionConfig(**vision_config)
            self.text_config = text_config
            self.vision_config = vision_config
            self.image_token_id = image_token_id
            # The mcore backbone reads `hf_config.layer_types` off the composite config
            # (see mcore_bridge DSv4HybridSelfAttention); surface the text config's
            # CSA2-derived layer_types so the shared DSv4 attention can index it.
            self.layer_types = getattr(text_config, 'layer_types', None)
            # Version-compat shim. transformers >= 5.12 turns PreTrainedConfig into a
            # strict dataclass that runs the *generic* validate_layer_type, which only
            # accepts the global ('sparse', 'dense') MLP labels. DeepSeek-V4 overrides
            # that validator on its *text* config to accept its own 'moe'/'hash_moe'
            # vocabulary, but this composite subclasses PreTrainedConfig directly and
            # would otherwise fail validation against the legacy 'moe' labels it
            # delegates from text_config (via __getattr__). Surface an allowed-vocabulary
            # copy on the composite so the generic validator passes; text_config keeps
            # its own 'moe' labels for the native DeepSeek-V4 modeling path. Setting the
            # attribute explicitly (before super().__init__ runs the strict validation)
            # also stops __getattr__ from delegating the legacy labels. Overriding the
            # validator method is not enough: huggingface_hub's @strict captures the
            # validator functions at decoration time, so a subclass method override is
            # never invoked. Harmless on older transformers without the strict validator.
            _mlp_layer_types = getattr(text_config, 'mlp_layer_types', None)
            if _mlp_layer_types is not None:
                _mlp_remap = {'moe': 'sparse', 'hash_moe': 'sparse'}
                self.mlp_layer_types = [_mlp_remap.get(t, t) for t in _mlp_layer_types]
            super().__init__(**kwargs)

        def __getattr__(self, name):
            # Delegate unknown attribute lookups to text_config so that vLLM
            # and other consumers can read text-model attrs (vocab_size,
            # hidden_size, num_attention_heads, …) directly from the
            # composite config without needing explicit surfacing.
            try:
                return super().__getattribute__(name)
            except AttributeError:
                text_config = super().__getattribute__('text_config')
                if hasattr(text_config, name):
                    value = getattr(text_config, name)
                    # vLLM's V4 rope builder expects a flat rope_parameters
                    # dict (keys like rope_type, rope_theta, …); the HF text
                    # config structures it as {'main': {…}, 'compress': {…}}.
                    # Return the 'compress' sub-dict which carries the full
                    # parameter set (incl. yarn scaling info);  the builder
                    # selects the right theta via per-layer compress_ratio.
                    if name == 'rope_parameters' and isinstance(value, dict):
                        compress = value.get('compress')
                        if isinstance(compress, dict):
                            return compress
                    return value
                raise

    _V41_CONFIG_CLASSES = (DeepseekV41TextConfig, DeepseekV41VisionConfig, DeepseekV41Config)
    return _V41_CONFIG_CLASSES


def register_v41_auto() -> None:
    """Wire the DeepSeek-V4.1 config classes into the Auto* registries (idempotent).

    The Auto* registration is a process-local side effect of ``build_config``, which runs on the
    driver only. A Ray worker receives the pickled config and skips ``build_config``, yet still
    loads the on-disk config with ``AutoConfig.from_pretrained``; this is the family's
    worker-startup hook (``worker_setup_hooks``), so every worker process gets the same registry
    before its arguments are deserialised.
    """
    from transformers import AutoConfig

    try:
        text_config_cls, vision_config_cls, config_cls = _v41_config_classes()
    except ImportError as err:
        # process_configs publishes every family's hooks to every worker; transformers.models.deepseek_v4
        # and huggingface_hub.dataclasses ship only with the transformers 5.x / hub 1.x line, so
        # non-V4.1 runs on the older line must not die in the hook. Any other missing module is a
        # broken install and must surface here.
        if not (err.name or '').startswith(('transformers.models.deepseek_v4', 'huggingface_hub.dataclasses')):
            raise
        return
    AutoConfig.register('deepseek_v41_text', text_config_cls, exist_ok=True)
    AutoConfig.register('deepseek_v41_vision', vision_config_cls, exist_ok=True)
    AutoConfig.register('deepseek_v41', config_cls, exist_ok=True)
    # The megatron adapter save flow instantiates a dummy HF model via
    # ``AutoModelForCausalLM(config)`` to extract LoRA target modules. Without an explicit
    # model-class registration for the composite ``DeepseekV41Config`` this lookup fails. The
    # registered wrapper delegates to the native ``DeepseekV4ForCausalLM`` (text-only), which is
    # sufficient for enumerating named parameters on ``meta``.
    DeepseekV41Loader._register_v41_causal_lm(config_cls)


@register_model
class DeepseekV41Loader(ModelLoader):
    """DeepSeek-V4.1: a composite ``deepseek_v41`` config (text + vision) whose ``model_type``s are
    unknown to transformers. ``build_config`` registers lightweight config classes so AutoConfig can
    load the on-disk config; the text config subclasses the native DeepseekV4Config and only adds
    the CSA2 source-layer routing fields."""

    model_type = 'deepseek_v41'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['DeepseekV41ForCausalLM']
    template = 'deepseek_v41'
    tags = ['vision']
    is_multimodal = True
    worker_setup_hooks = (f'{__name__}:register_v41_auto', )
    models = [('deepseek-ai/DeepSeek-V4.1-Flash', 'deepseek-ai/DeepSeek-V4.1-Flash')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model='model',
            vision_tower='vision',
            aligner='aligner',
        )

    def build_config(self, model_dir: str, **kwargs):
        register_v41_auto()

        # Rollout requires vLLM's native DeepSeek-V4.1 implementation. Reusing the V4 model is
        # numerically incorrect because it omits Engram/CSA2 and has different output projection
        # semantics; registration and capability checks therefore belong to the vLLM runtime.
        return super().build_config(model_dir, **kwargs)

    @staticmethod
    def _register_v41_causal_lm(config_cls):
        from transformers import AutoModelForCausalLM
        from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM

        class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):
            config_class = config_cls

            def __init__(self, config):
                # The parent expects a flat DeepseekV4Config; unwrap the composite.
                text_config = getattr(config, 'text_config', config)
                super().__init__(text_config)
                self.config = config

        AutoModelForCausalLM.register(config_cls, DeepseekV41ForCausalLM, exist_ok=True)

    @classmethod
    def resolve_model_cls(cls, config=None):
        # The worker-setup hook registers the class built in that process; a Ray worker receives a
        # config whose class was pickled by value, so AutoModel needs that received class registered too.
        if config is not None:
            cls._register_v41_causal_lm(type(config))
        return super().resolve_model_cls(config)


@register_model
class UnlimitedOCRLoader(ModelLoader):
    """Unlimited-OCR: remote-code ``UnlimitedOCRForCausalLM`` (a SAM tower feeding a DeepSeek-V2
    decoder through a projector).

    ``process_config`` keeps the nested ``language_config`` dtype serializable and ``process_model``
    applies :class:`~swift.dev.patch.unlimited_ocr.UnlimitedOCRPatch`: the in-place embedding output,
    cross-device tower outputs, the 4D R-SWA mask and the multi-GPU ``cat`` / ``masked_scatter_``
    alignment.
    """

    model_type = 'unlimited_ocr'
    model_cls = 'transformers:AutoModel'
    trust_remote_code = True
    architectures = ['UnlimitedOCRForCausalLM']
    template = 'unlimited_ocr'
    requires = ['transformers==4.46.3', 'easydict']
    tags = ['vision']
    is_multimodal = True
    models = ['PaddlePaddle/Unlimited-OCR']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.embed_tokens', 'model.layers', 'model.norm', 'lm_head'],
            vision_tower=['model.vision_model', 'model.sam_model'],
            aligner=['model.projector'],
        )

    def build_config(self, model_dir: str, **kwargs):
        # The remote code imports transformers 4.x internals at module import time
        # (`modeling_deepseekv2.py` reads `is_torch_fx_available`, which 5.x removed), so a 5.x
        # install dies inside `AutoConfig.from_pretrained` with an ImportError that names neither the
        # family nor the fix. `_check_requires` only warns, so refuse here with the reason.
        import transformers

        if not transformers.__version__.startswith('4.'):
            raise ValueError(f'Unlimited-OCR needs transformers 4.x (this family declares {self.requires}); the '
                             f'installed transformers {transformers.__version__} no longer exports the internals '
                             f'its remote code imports. Load it in an environment pinned to transformers==4.46.3.')
        return super().build_config(model_dir, **kwargs)

    def build_model(self, model_dir, config, processor, **kwargs):
        # Remote UnlimitedOCRForCausalLM.__init__(self, config) takes no dtype kwarg, but transformers
        # 4.46 from_pretrained forwards it -> TypeError. Carry dtype on the config and drop the kwarg.
        self.compat_carry_dtype_on_config(config, kwargs)
        return super().build_model(model_dir, config, processor, **kwargs)

    def process_config(self, config):
        # The remote config nests `language_config`, whose `torch_dtype` is a torch.dtype; the plain
        # `to_dict` writes it as `torch.bfloat16`, which the checkpoint's own loader cannot parse.
        from types import MethodType

        def to_dict(self, *args, **kwargs):
            res = self._to_dict(*args, **kwargs)
            if 'language_config' in res and res['language_config'].get('torch_dtype') is not None:
                dtype = res['language_config']['torch_dtype']
                res['language_config']['torch_dtype'] = str(dtype).replace('torch.', '')
            res.pop('to_dict')
            res.pop('_to_dict')
            return res

        config._to_dict = config.to_dict
        config.to_dict = MethodType(to_dict, config)
        return config

    def process_model(self, model):
        model = super().process_model(model)
        from twinkle.patch import apply_patch

        from swift.dev.patch.unlimited_ocr import UnlimitedOCRPatch

        apply_patch(model, UnlimitedOCRPatch())
        return model


@register_model
class UnlimitedOCR2Loader(UnlimitedOCRLoader):
    """Unlimited-OCR-2: the same remote code, released under a different hub id. Its modeling
    hard-imports both ``easydict`` (``deepencoder.py``) and ``addict`` (``modeling_unlimitedocr.py``)."""

    model_type = 'unlimited-ocr'
    architectures = []  # template variant of unlimited_ocr
    requires = ['transformers>=4.46.3,<5', 'easydict', 'addict']
    models = [('PaddlePaddle/Unlimited-OCR-2', 'baidu/Unlimited-OCR-2')]
