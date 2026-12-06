# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


@register_model
class DeepseekLoader(ModelLoader):
    """DeepSeek-MoE v1: remote-code ``DeepseekForCausalLM`` loaded with trust_remote_code."""

    model_type = "deepseek"
    model_cls = "transformers:AutoModelForCausalLM"
    trust_remote_code = True
    architectures = ["DeepseekForCausalLM"]
    template = "deepseek"
    is_moe = True
    models = [
        ("deepseek-ai/deepseek-moe-16b-chat", "deepseek-ai/deepseek-moe-16b-chat"),
        ("deepseek-ai/deepseek-moe-16b-base", "deepseek-ai/deepseek-moe-16b-base"),
    ]


@register_model
class DeepseekLLMLoader(ModelLoader):
    """DeepSeek-LLM: dense ``LlamaForCausalLM`` checkpoints speaking the ``deepseek`` template;
    ``architectures`` is empty so reverse-lookup stays with the ``llama`` family."""

    model_type = "deepseek_llm"
    model_cls = "transformers:AutoModelForCausalLM"
    architectures = []
    template = "deepseek"
    models = [
        "deepseek-ai/deepseek-llm-7b-base",
        "deepseek-ai/deepseek-llm-7b-chat",
        "deepseek-ai/deepseek-llm-67b-base",
        "deepseek-ai/deepseek-llm-67b-chat",
    ]


@register_model
class DeepseekMathLoader(DeepseekLLMLoader):
    model_type = "deepseek_math"
    tags = ["math"]
    models = [
        "deepseek-ai/deepseek-math-7b-base",
        "deepseek-ai/deepseek-math-7b-instruct",
        "deepseek-ai/deepseek-math-7b-rl",
    ]


@register_model
class DeepseekCoderLoader(DeepseekLLMLoader):
    model_type = "deepseek_coder"
    tags = ["coding"]
    models = [
        "deepseek-ai/deepseek-coder-1.3b-base",
        "deepseek-ai/deepseek-coder-1.3b-instruct",
        "deepseek-ai/deepseek-coder-6.7b-base",
        "deepseek-ai/deepseek-coder-6.7b-instruct",
        "deepseek-ai/deepseek-coder-33b-base",
        "deepseek-ai/deepseek-coder-33b-instruct",
    ]


@register_model
class DeepseekV2Loader(ModelLoader):
    """DeepSeek-V2 / Coder-V2 (MoE); reverse-lookup owner for ``DeepseekV2ForCausalLM``."""

    model_type = "deepseek_v2"
    model_cls = "transformers:AutoModelForCausalLM"
    architectures = ["DeepseekV2ForCausalLM"]
    template = "deepseek"
    requires = ["transformers>=4.39.3"]
    is_moe = True
    models = [
        ("deepseek-ai/DeepSeek-Coder-V2-Instruct", "deepseek-ai/DeepSeek-Coder-V2-Instruct"),
        ("deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct", "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"),
        ("deepseek-ai/DeepSeek-Coder-V2-Base", "deepseek-ai/DeepSeek-Coder-V2-Base"),
        ("deepseek-ai/DeepSeek-Coder-V2-Lite-Base", "deepseek-ai/DeepSeek-Coder-V2-Lite-Base"),
        ("deepseek-ai/DeepSeek-V2-Lite", "deepseek-ai/DeepSeek-V2-Lite"),
        ("deepseek-ai/DeepSeek-V2-Lite-Chat", "deepseek-ai/DeepSeek-V2-Lite-Chat"),
        ("deepseek-ai/DeepSeek-V2", "deepseek-ai/DeepSeek-V2"),
        ("deepseek-ai/DeepSeek-V2-Chat", "deepseek-ai/DeepSeek-V2-Chat"),
    ]


@register_model
class DeepseekV2_5Loader(DeepseekV2Loader):
    model_type = "deepseek_v2_5"
    architectures = []
    template = "deepseek_v2_5"
    models = [
        ("deepseek-ai/DeepSeek-V2.5", "deepseek-ai/DeepSeek-V2.5"),
        ("deepseek-ai/DeepSeek-V2.5-1210", "deepseek-ai/DeepSeek-V2.5-1210"),
    ]


@register_model
class DeepseekV3Loader(ModelLoader):
    """DeepSeek-V3 / R1 / V3.1 (MoE); reverse-lookup owner for ``DeepseekV3ForCausalLM``. Its base
    group carries the ``deepseek_v2_5`` template; R1 / V3.1 / Kimi-K2 are template variants."""

    model_type = "deepseek_v3"
    model_cls = "transformers:AutoModelForCausalLM"
    architectures = ["DeepseekV3ForCausalLM"]
    template = "deepseek_v2_5"
    requires = ["transformers>=4.39.3"]
    is_moe = True
    models = [
        ("deepseek-ai/DeepSeek-V3-Base", "deepseek-ai/DeepSeek-V3-Base"),
        ("deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-V3"),
        ("deepseek-ai/DeepSeek-V3-0324", "deepseek-ai/DeepSeek-V3-0324"),
        ("cognitivecomputations/DeepSeek-V3-awq", "cognitivecomputations/DeepSeek-V3-AWQ"),
        ("cognitivecomputations/DeepSeek-V3-0324-AWQ", "cognitivecomputations/DeepSeek-V3-0324-AWQ"),
        ("deepseek-ai/DeepSeek-Prover-V2-7B", "deepseek-ai/DeepSeek-Prover-V2-7B"),
        ("deepseek-ai/DeepSeek-Prover-V2-671B", "deepseek-ai/DeepSeek-Prover-V2-671B"),
        ("unsloth/DeepSeek-V3-bf16", "unsloth/DeepSeek-V3-bf16"),
        ("unsloth/DeepSeek-V3-0324-BF16", "unsloth/DeepSeek-V3-0324-BF16"),
        ("unsloth/DeepSeek-Prover-V2-671B-BF16", "unsloth/DeepSeek-Prover-V2-671B-BF16"),
    ]


@register_model
class DeepseekR1Loader(DeepseekV3Loader):
    model_type = "deepseek_r1"
    architectures = []
    template = "deepseek_r1"
    models = [
        ("deepseek-ai/DeepSeek-R1", "deepseek-ai/DeepSeek-R1"),
        ("deepseek-ai/DeepSeek-R1-Zero", "deepseek-ai/DeepSeek-R1-Zero"),
        ("deepseek-ai/DeepSeek-R1-0528", "deepseek-ai/DeepSeek-R1-0528"),
        ("cognitivecomputations/DeepSeek-R1-awq", "cognitivecomputations/DeepSeek-R1-AWQ"),
        ("cognitivecomputations/DeepSeek-R1-0528-AWQ", "cognitivecomputations/DeepSeek-R1-0528-AWQ"),
        ("unsloth/DeepSeek-R1-BF16", "unsloth/DeepSeek-R1-BF16"),
        ("unsloth/DeepSeek-R1-Zero-BF16", "unsloth/DeepSeek-R1-Zero-BF16"),
        ("unsloth/DeepSeek-R1-0528-BF16", "unsloth/DeepSeek-R1-0528-BF16"),
    ]


@register_model
class DeepseekV3_1Loader(DeepseekV3Loader):
    model_type = "deepseek_v3_1"
    architectures = []
    template = "deepseek_v3_1"
    models = [
        ("deepseek-ai/DeepSeek-V3.1-Base", "deepseek-ai/DeepSeek-V3.1-Base"),
        ("deepseek-ai/DeepSeek-V3.1", "deepseek-ai/DeepSeek-V3.1"),
        ("deepseek-ai/DeepSeek-V3.1-Terminus", "deepseek-ai/DeepSeek-V3.1-Terminus"),
    ]


@register_model
class KimiK2Loader(DeepseekV3Loader):
    model_type = "kimi_k2"
    architectures = []
    template = "kimi_k2"
    models = [
        ("moonshotai/Kimi-K2-Base", "moonshotai/Kimi-K2-Base"),
        ("moonshotai/Kimi-K2-Instruct", "moonshotai/Kimi-K2-Instruct"),
        ("moonshotai/Kimi-K2-Instruct-0905", "moonshotai/Kimi-K2-Instruct-0905"),
        ("moonshotai/Kimi-K2-Thinking", "moonshotai/Kimi-K2-Thinking"),
    ]


# R1 distill checkpoints: plain Llama / Qwen bases with family-qualified model_types; architectures=[]
# keeps reverse-lookup for LlamaForCausalLM / Qwen3ForCausalLM / Qwen2ForCausalLM on `llama` / `qwen3` / `qwen2`.


@register_model
class DeepseekR1DistillLlamaLoader(ModelLoader):
    """R1 distilled into Llama: a plain in-tree ``LlamaForCausalLM``."""

    model_type = "deepseek_r1_distill_llama"
    model_cls = "transformers:AutoModelForCausalLM"
    architectures = []  # template variant of the llama architecture; owner stays `llama`
    template = "deepseek_r1"
    models = [
        ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        ("deepseek-ai/DeepSeek-R1-Distill-Llama-70B", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"),
    ]


@register_model
class DeepseekR1DistillQwen3Loader(ModelLoader):
    """R1-0528 distilled into Qwen3: a plain in-tree ``Qwen3ForCausalLM``."""

    model_type = "deepseek_r1_distill_qwen3"
    model_cls = "transformers:AutoModelForCausalLM"
    architectures = []  # template variant of the qwen3 architecture; owner stays `qwen3`
    template = "deepseek_r1"
    requires = ["transformers>=4.51"]
    models = [("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")]


@register_model
class DeepseekR1DistillQwen2Loader(ModelLoader):
    """R1 distilled into Qwen2.5, plus QwenLong-L1 on the same base: plain in-tree ``Qwen2ForCausalLM``."""

    model_type = "deepseek_r1_distill_qwen2"
    model_cls = "transformers:AutoModelForCausalLM"
    architectures = []  # template variant of the qwen2 architecture; owner stays `qwen2`
    template = "deepseek_r1"
    requires = ["transformers>=4.37"]
    models = [
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"),
        ("iic/QwenLong-L1-32B", "Tongyi-Zhiwen/QwenLong-L1-32B"),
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

    model_type = "deepseek_v32"
    architectures = ["DeepseekV32ForCausalLM"]
    template = "deepseek_v3_1"
    trust_remote_code = True
    config_cls = (
        "transformers.models.deepseek_v32:DeepseekV32Config",
        "transformers.models.deepseek_v3:DeepseekV3Config",
    )

    models = [
        ("deepseek-ai/DeepSeek-V3.2", "deepseek-ai/DeepSeek-V3.2"),
        ("deepseek-ai/DeepSeek-V3.2-Speciale", "deepseek-ai/DeepSeek-V3.2-Speciale"),
        ("deepseek-ai/DeepSeek-V3.2-Exp", "deepseek-ai/DeepSeek-V3.2-Exp"),
        ("deepseek-ai/DeepSeek-V3.2-Exp-Base", "deepseek-ai/DeepSeek-V3.2-Exp-Base"),
        ("deepseek-ai/DeepSeek-Math-V2", "deepseek-ai/DeepSeek-Math-V2"),
    ]


@register_model
class DeepseekV4Loader(ModelLoader):
    """DeepSeek-V4 (Flash / Pro): Megatron-primary (real training lives under ``swift/megatron``);
    ``DeepseekV4ForCausalLM`` is not in transformers 5.5, so on the HF path the checkpoint's own
    modeling code loads via trust_remote_code. Reverse-lookup owner for ``DeepseekV4ForCausalLM``."""

    model_type = "deepseek_v4"
    model_cls = "transformers:AutoModelForCausalLM"
    architectures = ["DeepseekV4ForCausalLM"]
    template = "deepseek_v4"
    trust_remote_code = True
    is_moe = True
    models = [
        ("deepseek-ai/DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4-Flash"),
        ("deepseek-ai/DeepSeek-V4-Flash-Base", "deepseek-ai/DeepSeek-V4-Flash-Base"),
        ("deepseek-ai/DeepSeek-V4-Pro", "deepseek-ai/DeepSeek-V4-Pro"),
        ("deepseek-ai/DeepSeek-V4-Pro-Base", "deepseek-ai/DeepSeek-V4-Pro-Base"),
    ]


@register_model
class DeepseekOCR2Loader(ModelLoader):
    """DeepSeek-OCR-2: remote-code ``DeepseekOCR2ForCausalLM`` -- a SAM tower plus a Qwen2 tower
    feeding a projector into the decoder.

    **Not usable on transformers 5.5 as it stands.** The ``transformers==4.46.3`` pin is deliberate:
    the checkpoint's own modeling code targets that era's internals (``easydict`` is also missing);
    relaxing the pin needs an actual load attempt against the checkpoint.
    """

    model_type = "deepseek_ocr2"
    model_cls = "transformers:AutoModel"
    architectures = ["DeepseekOCR2ForCausalLM"]
    template = "deepseek_ocr2"
    trust_remote_code = True
    requires = ["transformers==4.46.3", "easydict"]
    tags = ["vision"]
    is_multimodal = True
    models = [("deepseek-ai/DeepSeek-OCR-2", "deepseek-ai/DeepSeek-OCR-2")]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=["model.layers"],
            aligner=["model.projector"],
            vision_tower=["model.sam_model", "model.qwen2_model"],
        )
