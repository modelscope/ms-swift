# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from transformers import PretrainedConfig

from .base import ModelArch, ModelLoader, register_model

try:
    from huggingface_hub.dataclasses import strict
    _HAS_HF_STRICT = True
except ImportError:
    _HAS_HF_STRICT = False

    def strict(cls):
        return cls


try:
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    _HAS_DEEPSEEK_V4_CONFIG = True
except ImportError:
    _HAS_DEEPSEEK_V4_CONFIG = False
    DeepseekV4Config = PretrainedConfig


def _require_v41_native_deps() -> None:
    if not (_HAS_DEEPSEEK_V4_CONFIG and _HAS_HF_STRICT):
        raise ImportError('DeepSeek-V4.1 requires transformers/models/deepseek_v4 and '
                          'huggingface_hub.dataclasses.strict; install a newer transformers/huggingface_hub.')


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
        # from_pretrained forwards it -> TypeError. Carry dtype on the config and drop the kwarg.
        self.compat_carry_dtype_on_config(config, kwargs)
        return super().build_model(model_dir, config, processor, **kwargs)

    @staticmethod
    def _require_deepseek_ocr_transformers():
        import transformers
        if transformers.__version__ != '4.46.3':
            raise ValueError(
                f'DeepSeek-OCR-2 requires transformers==4.46.3 (found {transformers.__version__}); its remote '
                'code targets that era. Install it in a dedicated environment: pip install transformers==4.46.3.')

    def build_config(self, model_dir, **kwargs):
        self._require_deepseek_ocr_transformers()
        return super().build_config(model_dir, **kwargs)

    def build_processor(self, model_dir, config, **kwargs):
        self._require_deepseek_ocr_transformers()
        return super().build_processor(model_dir, config, **kwargs)

    def process_model(self, model):
        # The remote MoE dispatch does y = torch.empty_like(hidden_states) then y[mask] = expert(...); under
        # fp32 storage + bf16 autocast the input stays fp32 while the expert runs bf16, so cast it to compute dtype.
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
            # DeepseekV4Config resolves the legacy `compress_ratios` through a module-level V4-only mapping;
            # resolve V4.1's wider vocabulary on this instance instead, avoiding process-global mutation.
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

        # mcore-bridge's _set_inv_freq reads config.rope_scaling and needs the nested {'main','compress'} dict,
        # while vLLM reads the flattened 'compress' sub-dict via rope_parameters; override the property for mcore.
        @property
        def rope_scaling(self):
            return self.text_config.rope_parameters

        @rope_scaling.setter
        def rope_scaling(self, value):
            # Allow assignment (PretrainedConfig.__init__ may set it from kwargs) and ignore it: the
            # authoritative source is always text_config.rope_parameters.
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
            # The mcore backbone reads hf_config.layer_types off the composite config; surface the text
            # config's CSA2-derived layer_types so the shared DSv4 attention can index it.
            self.layer_types = getattr(text_config, 'layer_types', None)
            # transformers >= 5.12 runs the generic ('sparse','dense') layer-type validator on this composite;
            # surface an allowed-vocabulary copy so the delegated 'moe' labels pass (@strict captures validators).
            _mlp_layer_types = getattr(text_config, 'mlp_layer_types', None)
            if _mlp_layer_types is not None:
                _mlp_remap = {'moe': 'sparse', 'hash_moe': 'sparse'}
                self.mlp_layer_types = [_mlp_remap.get(t, t) for t in _mlp_layer_types]
            super().__init__(**kwargs)

        def __getattr__(self, name):
            # Delegate unknown attribute lookups to text_config so vLLM and other consumers read text-model
            # attrs (vocab_size, hidden_size, num_attention_heads, ...) without explicit surfacing.
            try:
                return super().__getattribute__(name)
            except AttributeError:
                text_config = super().__getattribute__('text_config')
                if hasattr(text_config, name):
                    value = getattr(text_config, name)
                    # vLLM's V4 rope builder expects a flat rope_parameters dict; the HF text config nests it as
                    # {'main','compress'}, so return the 'compress' sub-dict which carries the full parameter set.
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
        # Every worker gets every family's hooks; transformers.models.deepseek_v4 and huggingface_hub.dataclasses
        # ship only with transformers 5.x / hub 1.x, so skip only those absences and let a broken install raise.
        if not (err.name or '').startswith(('transformers.models.deepseek_v4', 'huggingface_hub.dataclasses')):
            raise
        return
    AutoConfig.register('deepseek_v41_text', text_config_cls, exist_ok=True)
    AutoConfig.register('deepseek_v41_vision', vision_config_cls, exist_ok=True)
    AutoConfig.register('deepseek_v41', config_cls, exist_ok=True)
    # The megatron adapter save flow builds a dummy AutoModelForCausalLM(config) to extract LoRA targets, so the
    # composite config needs a model class; the wrapper delegates to the text-only native DeepseekV4ForCausalLM.
    DeepseekV41Loader._register_v41_causal_lm(config_cls)


@register_model
class DeepseekV41Loader(ModelLoader):
    """DeepSeek-V4.1: a composite ``deepseek_v41`` config (text + vision) whose ``model_type``s are
    unknown to transformers. The lightweight config classes above register themselves on import
    (the text config subclasses the native DeepseekV4Config and only adds the CSA2 source-layer
    routing fields); ``build_config`` adds the matching model-class registration."""

    model_type = 'deepseek_v41'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['DeepseekV41ForCausalLM']
    template = 'deepseek_v41'
    tags = ['vision']
    is_multimodal = True
    worker_setup_hooks = (f'{__name__}:register_v41_auto', )
    models = [('deepseek-ai/DeepSeek-V4.1-Flash-1214', 'deepseek-ai/DeepSeek-V4.1-Flash-1214')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model='model',
            vision_tower='vision',
            aligner='aligner',
        )

    def build_config(self, model_dir: str, **kwargs):
        _require_v41_native_deps()
        register_v41_auto()

        # Rollout requires vLLM's native DeepSeek-V4.1 implementation: reusing the V4 model omits Engram/CSA2 and
        # changes output projection semantics, so registration and capability checks belong to the vLLM runtime.
        return super().build_config(model_dir, **kwargs)

    @staticmethod
    def _register_v41_causal_lm(config_cls):
        from transformers import AutoModelForCausalLM
        from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM

        # AutoModelForCausalLM(config) needs a registered class for the composite config;
        # a thin text-only wrapper suffices for enumerating LoRA targets.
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
class DeepseekV411017Loader(DeepseekV41Loader):
    """DeepSeek-V4.1 base / 1017: same weights layout as 1214, older tokenizer boundary semantics.

    ``config.json`` is identical to 1214, so official repo ids are the default selector; a local
    directory or custom repo id must pass ``--model_type deepseek_v41_1017`` (or ``--template
    deepseek_v41_1017``) explicitly.
    """

    model_type = 'deepseek_v41_1017'
    template = 'deepseek_v41_1017'
    architectures = []  # template variant of deepseek_v41
    mcore_model_type = 'deepseek_v41'
    models = [
        ('deepseek-ai/DeepSeek-V4.1-Flash', 'deepseek-ai/DeepSeek-V4.1-Flash'),
        ('deepseek-ai/DeepSeek-V4.1-Flash-1017', 'deepseek-ai/DeepSeek-V4.1-Flash-1017'),
    ]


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
        # (`modeling_deepseekv2.py` reads `is_torch_fx_available`, which 5.x removed), so a wrong
        # install dies inside `AutoConfig.from_pretrained` with an ImportError naming neither family
        # nor fix. `_check_requires` only warns, so refuse here with the version and install command.
        import transformers

        if not transformers.__version__.startswith('4.'):
            raise ValueError(f'Unlimited-OCR requires transformers 4.x (this family declares {self.requires}; '
                             f'found {transformers.__version__}); its remote code imports internals 5.x removed. '
                             'Install a pinned 4.x environment, e.g. pip install transformers==4.46.3.')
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
