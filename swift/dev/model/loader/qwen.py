# Copyright (c) ModelScope Contributors. All rights reserved.
"""Template variants keep ``architectures`` empty: reverse-lookup must land on the base family."""

from __future__ import annotations

import importlib.metadata
import os
from packaging import version
from transformers import PretrainedConfig, PreTrainedModel
from transformers.utils.versions import require_version
from typing import Dict

from swift.dev.utils import get_logger
from .base import ModelArch, ModelLoader, register_model

logger = get_logger()


@register_model
class Qwen2VLLoader(ModelLoader):
    """Qwen2-VL: the root of the whole Qwen vision chain."""

    model_type = 'qwen2_vl'
    model_cls = 'transformers:Qwen2VLForConditionalGeneration'
    architectures = ['Qwen2VLForConditionalGeneration']
    template = 'qwen2_vl'
    requires = ['transformers>=4.45', 'qwen_vl_utils>=0.0.6', 'decord']
    tags = ['vision', 'video']
    is_multimodal = True

    @property
    def model_arch(self) -> ModelArch:
        # Without this the family reads as a plain LLM: freeze_vit is a no-op and all-linear LoRA adapts
        # the vision tower too. The merger is the aligner, nested inside the tower.
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.visual.merger',
            vision_tower='model.visual',
        )

    models = [
        'Qwen/Qwen2-VL-2B-Instruct',
        'Qwen/Qwen2-VL-7B-Instruct',
        'Qwen/Qwen2-VL-72B-Instruct',
        'Qwen/Qwen2-VL-2B',
        'Qwen/Qwen2-VL-7B',
        'Qwen/Qwen2-VL-72B',
        'Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int4',
        'Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int4',
        'Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int4',
        'Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int8',
        'Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int8',
        'Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int8',
        'Qwen/Qwen2-VL-2B-Instruct-AWQ',
        'Qwen/Qwen2-VL-7B-Instruct-AWQ',
        'Qwen/Qwen2-VL-72B-Instruct-AWQ',
        'bytedance-research/UI-TARS-2B-SFT',
        'bytedance-research/UI-TARS-7B-SFT',
        'bytedance-research/UI-TARS-7B-DPO',
        'bytedance-research/UI-TARS-72B-SFT',
        'bytedance-research/UI-TARS-72B-DPO',
        'allenai/olmOCR-7B-0225-preview',
        ('OpenDataLab/MinerU2.5-Pro-2604-1.2B', 'opendatalab/MinerU2.5-Pro-2604-1.2B'),
    ]

    is_moe = False
    # The patch_size the third-party qwen_vl_utils must be configured with.
    image_patch_size = 14
    # Env defaults steering qwen_vl_utils.
    env_defaults: Dict[str, str] = {}

    def setup_environment(self) -> None:
        """Run before the processor is built: version gating, env defaults, qwen_vl_utils globals."""
        for key, value in self.env_defaults.items():
            os.environ.setdefault(key, value)
        try:
            utils_version = importlib.metadata.version('qwen_vl_utils')
        except importlib.metadata.PackageNotFoundError as error:
            raise importlib.metadata.PackageNotFoundError(
                "The 'qwen_vl_utils' distribution was not found and is required by this application.") from error
        if version.parse(utils_version) >= version.parse('0.0.14'):
            self._compat_qwen_vl_utils(self.image_patch_size)
        else:
            require_version('qwen_vl_utils<0.0.12')

    @staticmethod
    def _compat_qwen_vl_utils(image_patch_size: int) -> None:
        """Translate the pixel-count env vars into the token-count ones qwen_vl_utils>=0.0.14 reads.

        One visual token covers ``(patch_size * spatial_merge_size)**2`` pixels. An already-set
        token var always wins; the pixel var is only a fallback.
        """
        spatial_merge_size = int(os.getenv('SPATIAL_MERGE_SIZE', '2'))
        image_factor = image_patch_size * spatial_merge_size
        pixels_to_tokens = {
            'MAX_PIXELS': 'IMAGE_MAX_TOKEN_NUM',
            'MIN_PIXELS': 'IMAGE_MIN_TOKEN_NUM',
            'VIDEO_MAX_PIXELS': 'VIDEO_MAX_TOKEN_NUM',
            'VIDEO_MIN_PIXELS': 'VIDEO_MIN_TOKEN_NUM',
        }
        for source_var, target_var in pixels_to_tokens.items():
            value = os.getenv(source_var)
            if value and not os.getenv(target_var):
                os.environ[target_var] = str(int(value) // image_factor**2)

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        # Environment setup must run before the processor build; a subclass overriding
        # build_processor without calling super() loses it.
        self.setup_environment()
        return super().build_processor(model_dir, config, **kwargs)

    def process_tokenizer(self, processor):
        from qwen_vl_utils import vision_process

        from ._qwen_vl_utils import patch_qwen_vl_utils

        # In order to have different hashes for the template.
        processor.global_vars = patch_qwen_vl_utils(vision_process)
        return processor


@register_model
class QVQLoader(Qwen2VLLoader):
    """QVQ-72B: Qwen2-VL loading, a reasoning-specific chat template."""

    model_type = 'qvq'
    template = 'qvq'
    architectures = []  # reachable by id / explicit --model_type only; base owns the reverse-lookup
    models = ['Qwen/QVQ-72B-Preview']


@register_model
class Qwen2GmeLoader(Qwen2VLLoader):
    """gme embedding checkpoints: Qwen2-VL loading, the gme template."""

    model_type = 'qwen2_gme'
    template = 'qwen2_gme'
    architectures = []
    task_type = 'embedding'  # a multimodal embedding checkpoint: never a generation head
    tags = ['vision', 'embedding']
    models = [
        ('iic/gme-Qwen2-VL-2B-Instruct', 'Alibaba-NLP/gme-Qwen2-VL-2B-Instruct'),
        ('iic/gme-Qwen2-VL-7B-Instruct', 'Alibaba-NLP/gme-Qwen2-VL-7B-Instruct'),
    ]


@register_model
class Qwen2_5VLLoader(Qwen2VLLoader):
    """Qwen2.5-VL: only the model class differs from Qwen2-VL."""

    model_type = 'qwen2_5_vl'
    model_cls = 'transformers:Qwen2_5_VLForConditionalGeneration'
    architectures = ['Qwen2_5_VLForConditionalGeneration']
    template = 'qwen2_5_vl'
    requires = ['transformers>=4.49', 'qwen_vl_utils>=0.0.6', 'decord']
    models = [
        'Qwen/Qwen2.5-VL-3B-Instruct',
        'Qwen/Qwen2.5-VL-7B-Instruct',
        'Qwen/Qwen2.5-VL-32B-Instruct',
        'Qwen/Qwen2.5-VL-72B-Instruct',
        'Qwen/Qwen2.5-VL-3B-Instruct-AWQ',
        'Qwen/Qwen2.5-VL-7B-Instruct-AWQ',
        'Qwen/Qwen2.5-VL-32B-Instruct-AWQ',
        'Qwen/Qwen2.5-VL-72B-Instruct-AWQ',
    ]


@register_model
class MiMoVLLoader(Qwen2_5VLLoader):
    """Xiaomi MiMo-VL: Qwen2.5-VL loading, its own chat template."""

    model_type = 'mimo_vl'
    template = 'mimo_vl'
    architectures = []
    models = ['XiaomiMiMo/MiMo-VL-7B-SFT', 'XiaomiMiMo/MiMo-VL-7B-RL']


@register_model
class Qwen3VLLoader(Qwen2VLLoader):
    model_type = 'qwen3_vl'
    model_cls = 'transformers:Qwen3VLForConditionalGeneration'
    architectures = ['Qwen3VLForConditionalGeneration']
    template = 'qwen3_vl'
    requires = ['transformers>=4.57', 'qwen_vl_utils>=0.0.14', 'decord']
    image_patch_size = 16
    # Qwen3-VL requires qwen_vl_utils>=0.0.14 unconditionally (Qwen2-VL tolerates <0.0.12), so the
    # version fork stays imperative in setup_environment.
    min_qwen_vl_utils = '0.0.14'
    models = [
        'Qwen/Qwen3-VL-2B-Instruct',
        'Qwen/Qwen3-VL-2B-Instruct-FP8',
        'Qwen/Qwen3-VL-4B-Instruct',
        'Qwen/Qwen3-VL-4B-Instruct-FP8',
        'Qwen/Qwen3-VL-8B-Instruct',
        'Qwen/Qwen3-VL-8B-Instruct-FP8',
        'Qwen/Qwen3-VL-32B-Instruct',
        'Qwen/Qwen3-VL-32B-Instruct-FP8',
    ]

    def setup_environment(self) -> None:
        for key, value in self.env_defaults.items():
            os.environ.setdefault(key, value)
        require_version(f'qwen_vl_utils>={self.min_qwen_vl_utils}')
        self._compat_qwen_vl_utils(self.image_patch_size)

    @property
    def model_arch(self) -> ModelArch:
        # Qwen3-VL adds the deepstack mergers, so the aligner is no longer a single prefix. The base
        # `process_model` reads this and hooks all of them for the keep-alive, so no override here.
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            vision_tower='model.visual',
            aligner=['model.visual.merger', 'model.visual.deepstack_merger_list'],
        )


@register_model
class Qwen3VLThinkingLoader(Qwen3VLLoader):
    """Qwen3-VL Thinking; same architecture, its jinja prefills the think opener at the prompt."""

    model_type = 'qwen3_vl_thinking'
    architectures = []
    template = 'qwen3_vl_thinking'
    models = [
        'Qwen/Qwen3-VL-2B-Thinking',
        'Qwen/Qwen3-VL-2B-Thinking-FP8',
        'Qwen/Qwen3-VL-4B-Thinking',
        'Qwen/Qwen3-VL-4B-Thinking-FP8',
        'Qwen/Qwen3-VL-8B-Thinking',
        'Qwen/Qwen3-VL-8B-Thinking-FP8',
        'Qwen/Qwen3-VL-32B-Thinking',
        'Qwen/Qwen3-VL-32B-Thinking-FP8',
    ]


@register_model
class Qwen3VLMoeLoader(Qwen3VLLoader):
    model_type = 'qwen3_vl_moe'
    model_cls = 'transformers:Qwen3VLMoeForConditionalGeneration'
    architectures = ['Qwen3VLMoeForConditionalGeneration']
    is_moe = True
    models = [
        'Qwen/Qwen3-VL-30B-A3B-Instruct',
        'Qwen/Qwen3-VL-30B-A3B-Instruct-FP8',
        'Qwen/Qwen3-VL-235B-A22B-Instruct',
        'Qwen/Qwen3-VL-235B-A22B-Instruct-FP8',
    ]


@register_model
class Qwen3VLMoeThinkingLoader(Qwen3VLMoeLoader):
    """Qwen3-VL-MoE Thinking; its jinja is byte-identical to the dense Thinking one."""

    model_type = 'qwen3_vl_moe_thinking'
    architectures = []
    template = 'qwen3_vl_thinking'
    models = [
        'Qwen/Qwen3-VL-30B-A3B-Thinking',
        'Qwen/Qwen3-VL-30B-A3B-Thinking-FP8',
        'Qwen/Qwen3-VL-235B-A22B-Thinking',
        'Qwen/Qwen3-VL-235B-A22B-Thinking-FP8',
    ]


@register_model
class Qwen3_5Loader(Qwen3VLLoader):
    model_type = 'qwen3_5'
    model_cls = 'transformers:Qwen3_5ForConditionalGeneration'
    architectures = ['Qwen3_5ForConditionalGeneration']
    template = 'qwen3_5'
    requires = ['transformers>=5.0.0.dev', 'qwen_vl_utils>=0.0.14', 'decord']
    # The default SDPA path resolves to a cuDNN kernel whose bf16 backward NaNs on this family;
    # use flash_attention_2. MoE / 3.8 subclasses share the attention stack and inherit this.
    unsupported_attn_dtypes = (('sdpa', 'bfloat16'), ('sdpa', None))
    models = [
        'Qwen/Qwen3.5-0.8B',
        'Qwen/Qwen3.5-2B',
        'Qwen/Qwen3.5-4B',
        'Qwen/Qwen3.5-9B',
        'Qwen/Qwen3.5-27B',
        'Qwen/Qwen3.5-27B-FP8',
        'Qwen/Qwen3.5-0.8B-Base',
        'Qwen/Qwen3.5-2B-Base',
        'Qwen/Qwen3.5-4B-Base',
        'Qwen/Qwen3.5-9B-Base',
        'Qwen/Qwen3.6-27B',
        'Qwen/Qwen3.6-27B-FP8',
    ]

    @property
    def model_arch(self) -> ModelArch:
        # qwen3_5 uses the qwen2_vl partition (single merger, no deepstack), not qwen3_vl, even
        # though the loader inherits from Qwen3VLLoader.
        return Qwen2VLLoader.model_arch.fget(self)


@register_model
class OvisOcr2Loader(Qwen3_5Loader):
    """OvisOCR2: Qwen3.5 loading, an OCR-specific chat template."""

    model_type = 'ovis_ocr2'
    template = 'ovis_ocr2'
    architectures = []
    tags = ['vision']
    models = ['ATH-MaaS/OvisOCR2']


@register_model
class Qwen3_5MoeLoader(Qwen3_5Loader):
    model_type = 'qwen3_5_moe'
    model_cls = 'transformers:Qwen3_5MoeForConditionalGeneration'
    architectures = ['Qwen3_5MoeForConditionalGeneration']
    requires = ['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord']
    is_moe = True

    @classmethod
    def resolve_model_cls(cls, config=None):
        # The family also ships text-only MoE checkpoints (qwen3_5_moe_text, no vision tower); the
        # declared multimodal class reads config.vision_config unconditionally and cannot load them.
        if config is not None and not hasattr(config, 'vision_config'):
            from transformers import Qwen3_5MoeForCausalLM

            return Qwen3_5MoeForCausalLM
        return super().resolve_model_cls(config)

    models = [
        'Qwen/Qwen3.5-35B-A3B-Base',
        'Qwen/Qwen3.5-35B-A3B',
        'Qwen/Qwen3.5-122B-A10B',
        'Qwen/Qwen3.5-397B-A17B',
        'Qwen/Qwen3.5-35B-A3B-FP8',
        'Qwen/Qwen3.5-122B-A10B-FP8',
        'Qwen/Qwen3.5-397B-A17B-FP8',
        'Qwen/Qwen3.6-35B-A3B',
        'Qwen/Qwen3.6-35B-A3B-FP8',
    ]


@register_model
class Qwen3_8Loader(Qwen3_5Loader):
    model_type = 'qwen3_8'
    architectures = []
    template = 'qwen3_8'
    models = ['Qwen/Qwen3.8-27B', 'Qwen/Qwen3.8-27B-FP8']


@register_model
class Qwen3_8MoeLoader(Qwen3_5MoeLoader):
    model_type = 'qwen3_8_moe'
    architectures = []
    template = 'qwen3_8'
    models = ['Qwen/Qwen3.8-2.4T-A95B', 'Qwen/Qwen3.8-2.4T-A95B-FP8']


def _disable_cudnn_sdpa_for_head_dim_256(config) -> None:
    """Avoid NaN query gradients from the cuDNN SDPA backward on head_dim=256 attention.

    With an explicit mask and short sequences, cuDNN's backward returns NaN in grad_q while the
    forward, grad_k and grad_v stay finite, so training silently stops updating weights
    (https://github.com/pytorch/pytorch/issues/206817). The flag must be process-wide rather than
    a scoped `sdpa_kernel`: gradient checkpointing recomputes the forward during backward and
    selects the backend again outside that scope.
    """
    import torch

    text_config = getattr(config, 'text_config', config)
    if getattr(text_config, 'head_dim', None) != 256:
        return
    if torch.cuda.is_available() and torch.backends.cuda.cudnn_sdp_enabled():
        torch.backends.cuda.enable_cudnn_sdp(False)
        logger.info('Disabled the cuDNN SDPA backend: its backward produces NaN query gradients '
                    'for head_dim=256 attention with short sequences.')


@register_model
class Qwen4ExpLoader(Qwen3VLLoader):
    model_type = 'qwen4_exp'
    model_cls = 'transformers:Qwen4ExpForConditionalGeneration'
    architectures = ['Qwen4ExpForConditionalGeneration']
    template = 'qwen3_8'
    requires = ['transformers>=5.16.0', 'qwen_vl_utils>=0.0.14', 'decord']
    is_moe = True
    mcore_model_type = 'qwen4_exp'
    trust_remote_code = True
    models = ['Qwen/Qwen3.8-Flash-Next', 'Qwen/Qwen3.8-Flash-Next-FP8']

    @property
    def model_arch(self) -> ModelArch:
        # qwen2_vl partition (main ModelArch.qwen2_vl): single merger, no deepstack.
        return Qwen2VLLoader.model_arch.fget(self)

    def process_model(self, model):
        model = super().process_model(model)
        from ._qwen4_exp import _patch_qwen4_exp_ple_input_ids

        _disable_cudnn_sdpa_for_head_dim_256(model.config)
        _patch_qwen4_exp_ple_input_ids(model)
        return model

    def prepare_model_for_training(self, model, strategy):
        import torch
        import torch.distributed as dist
        from peft import PeftModel
        from twinkle.model.transformers.strategy import DeepSpeedStrategy, NativeFSDPStrategy

        from ._qwen4_exp import attach_host_tables, iter_ple_tables, maybe_offload, parse_cpu_offload

        if isinstance(model, PeftModel):
            model = model.get_base_model()
        config = getattr(model.config, 'text_config', model.config)
        if len(getattr(config, 'ple_layer_ids', []) or []) > 1:
            raise ValueError('Qwen4Exp supports at most one PLE layer.')
        for module in model.modules():
            # Modular expansion gives each model type its own indexer class.
            if type(module).__name__ in {'Qwen4ExpTextQSAIndexer', 'Qwen4MoeTextQSAIndexer'
                                         } and not getattr(module, '_swift_no_grad', False):
                module.forward = torch.no_grad()(module.forward)
                module._swift_no_grad = True
        tables = list(iter_ple_tables(model))
        if not tables:
            return
        offload = parse_cpu_offload()
        if offload and isinstance(strategy, DeepSpeedStrategy) and strategy.is_zero_stage(3):
            logger.warning('The PLE n-gram table cannot be offloaded under DeepSpeed: `zero.Init()` flattens it '
                           'before it can be moved to host memory. Use FSDP2 to train this model with '
                           'the table offloaded.')
        elif offload and any(table.weight.requires_grad for _, _, table in tables):
            logger.warning('The PLE n-gram table is offloaded to host memory and frozen. '
                           'Set NGRAM_EMBEDDING_CPU_OFFLOAD=0 to train it on the accelerator.')
        if offload and isinstance(strategy, NativeFSDPStrategy):
            error = None
            try:
                attach_host_tables(model, self.model_info.model_dir)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            if dist.is_available() and dist.is_initialized():
                from twinkle.utils import framework_util

                errors = framework_util.all_gather_object(error)
                error = next((value for value in errors if value is not None), None)
            if error is not None:
                raise RuntimeError(f'Qwen4Exp PLE base checkpoint loading failed: {error}')
        maybe_offload(model)


@register_model
class Qwen4MoeLoader(Qwen4ExpLoader):
    model_type = 'qwen4_moe'
    model_cls = 'transformers:Qwen4MoeForConditionalGeneration'
    architectures = ['Qwen4MoeForConditionalGeneration']
    template = 'qwen4_moe'
    requires = ['transformers>=5.26.0', 'qwen_vl_utils>=0.0.14', 'decord', 'tiktoken', 'xgrammar']
    additional_saved_files = ['qwen4_detector.py', 'tokenizer-compat', 'video_preprocessor_config.json']
    # No bridge conversion declared yet (main ships no megatron support either); do not inherit
    # qwen4_exp's mapping.
    mcore_model_type = None
    models = ['Qwen/Qwen4-35B-A3B', 'Qwen/Qwen4-35B-A3B-FP8']


@register_model
class Qwen3VLEmbLoader(Qwen3VLLoader):
    """Qwen3-VL embedding variant."""

    model_type = 'qwen3_vl_emb'
    template = 'qwen3_vl_emb'
    task_type = 'embedding'
    tags = ['vision', 'video', 'embedding']
    # Embedding is a different task, so the architecture stays declared; reverse-lookup returns
    # qwen3_vl / qwen3_vl_emb / qwen3_vl_reranker together and the caller must pick.
    architectures = ['Qwen3VLForConditionalGeneration']
    mcore_model_type = 'qwen3_vl'
    env_defaults = {'IMAGE_MAX_TOKEN_NUM': '1800', 'FPS': '1', 'FPS_MAX_FRAMES': '64'}
    models = ['Qwen/Qwen3-VL-Embedding-2B', 'Qwen/Qwen3-VL-Embedding-8B']


@register_model
class Qwen3VLRerankerLoader(Qwen3VLLoader):
    model_type = 'qwen3_vl_reranker'
    template = 'qwen3_vl_reranker'
    task_type = 'reranker'
    tags = ['vision', 'video', 'reranker']
    architectures = ['Qwen3VLForConditionalGeneration']  # see Qwen3VLEmbLoader: distinct task, keep it
    mcore_model_type = 'qwen3_vl'
    env_defaults = {'IMAGE_MAX_TOKEN_NUM': '1280', 'FPS': '1', 'FPS_MAX_FRAMES': '64'}
    models = ['Qwen/Qwen3-VL-Reranker-2B', 'Qwen/Qwen3-VL-Reranker-8B']


@register_model
class Qwen2AudioLoader(ModelLoader):
    """Qwen2-Audio. The ``transformers<4.49`` ceiling guards an upstream regression window; the
    family is flagged on newer transformers even though the class is present in-tree."""

    model_type = 'qwen2_audio'
    model_cls = 'transformers:Qwen2AudioForConditionalGeneration'
    architectures = ['Qwen2AudioForConditionalGeneration']
    template = 'qwen2_audio'
    requires = ['transformers>=4.45,<4.49', 'librosa']
    tags = ['audio']
    is_multimodal = True
    models = [
        'Qwen/Qwen2-Audio-7B-Instruct',
        'Qwen/Qwen2-Audio-7B',
    ]

    @property
    def model_arch(self) -> ModelArch:
        # Bare top-level parts.
        return ModelArch(
            language_model='language_model',
            aligner='multi_modal_projector',
            vision_tower='audio_tower',
        )


# AIDC-AI Ovis family (remote-code ``Ovis`` / ``Ovis2_5``); unrelated to ``OvisOcr2Loader`` above,
# which is a Qwen3.5 template variant sharing the "ovis" brand.
@register_model
class OvisLoader(ModelLoader):
    """Ovis1.6 / Ovis2: a thin wrapper whose real LLM is ``model.llm``; top-level calls are delegated
    there. The visual tokenizer / VTE must match the model dtype, and Ovis's static KV cache is
    disabled. Ovis routes attn_implementation to the inner LLM via ``llm_attn_implementation``;
    that routing is not wired here."""

    model_type = 'ovis1_6'
    model_cls = 'transformers:AutoModelForCausalLM'
    processor_cls = 'transformers:AutoTokenizer'  # AutoTokenizer, not AutoProcessor
    trust_remote_code = True
    architectures = ['Ovis']
    template = 'ovis1_6'
    requires = ['transformers>=4.42']
    tags = ['vision']
    is_multimodal = True
    models = [
        ('AIDC-AI/Ovis1.6-Gemma2-9B', 'AIDC-AI/Ovis1.6-Gemma2-9B'),
        ('AIDC-AI/Ovis1.6-Gemma2-9B-GPTQ-Int4', 'AIDC-AI/Ovis1.6-Gemma2-9B-GPTQ-Int4'),
        ('AIDC-AI/Ovis1.6-Gemma2-27B', 'AIDC-AI/Ovis1.6-Gemma2-27B'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model='llm', vision_tower=['visual_tokenizer', 'vte'])

    def process_model(self, model):
        model = super().process_model(model)
        model.visual_tokenizer.to(model.dtype)
        model.vte.to(model.dtype)
        model.generation_config.cache_implementation = None
        self.delegate_to_submodel(model, 'llm', ['generate', 'forward', 'get_input_embeddings'])
        return model


@register_model
class Ovis1_6Llama3Loader(OvisLoader):
    model_type = 'ovis1_6_llama3'
    template = 'ovis1_6_llama3'
    architectures = []  # template variant of ovis1_6 (same ``Ovis`` class)
    models = [('AIDC-AI/Ovis1.6-Llama3.2-3B', 'AIDC-AI/Ovis1.6-Llama3.2-3B')]


@register_model
class Ovis2Loader(OvisLoader):
    # A distinct model_type, not a template variant: it keeps ``architectures=['Ovis']`` so reverse
    # lookup returns ovis1_6 / ovis2 together (both use the ``Ovis`` class; id disambiguates).
    model_type = 'ovis2'
    template = 'ovis2'
    requires = ['transformers>=4.46.2', 'moviepy<2']
    models = [
        ('AIDC-AI/Ovis2-1B', 'AIDC-AI/Ovis2-1B'),
        ('AIDC-AI/Ovis2-2B', 'AIDC-AI/Ovis2-2B'),
        ('AIDC-AI/Ovis2-4B', 'AIDC-AI/Ovis2-4B'),
        ('AIDC-AI/Ovis2-8B', 'AIDC-AI/Ovis2-8B'),
        ('AIDC-AI/Ovis2-16B', 'AIDC-AI/Ovis2-16B'),
        ('AIDC-AI/Ovis2-34B', 'AIDC-AI/Ovis2-34B'),
    ]


@register_model
class Ovis2_5Loader(ModelLoader):
    """Ovis2.5: same ``model.llm`` delegation and dtype alignment, different ``model_arch`` and no
    cache-implementation override."""

    model_type = 'ovis2_5'
    model_cls = 'transformers:AutoModelForCausalLM'
    processor_cls = 'transformers:AutoTokenizer'
    trust_remote_code = True
    architectures = ['Ovis2_5']
    template = 'ovis2_5'
    requires = ['transformers>=4.46.2', 'moviepy<2']
    tags = ['vision']
    is_multimodal = True
    models = [
        ('AIDC-AI/Ovis2.5-2B', 'AIDC-AI/Ovis2.5-2B'),
        ('AIDC-AI/Ovis2.5-9B', 'AIDC-AI/Ovis2.5-9B'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model='llm',
            aligner='visual_tokenizer.head',
            vision_tower=['visual_tokenizer.vit', 'vte'],
        )

    def process_model(self, model):
        model = super().process_model(model)
        model.visual_tokenizer.to(model.dtype)
        model.vte.to(model.dtype)
        self.delegate_to_submodel(model, 'llm', ['generate', 'forward', 'get_input_embeddings'])
        return model

    def build_model(self, model_dir, config, processor, **kwargs):
        self.compat_meta_model(config, model_dir)
        return super().build_model(model_dir, config, processor, **kwargs)

    @classmethod
    def compat_meta_model(cls, config, model_dir):
        # The remote Ovis2_5 code targets transformers 4.x; 5.x construction (both the real build and
        # the template meta model) needs these shims. Run them in either path.
        cls.compat_register_vision(config, model_dir)
        cls.compat_parallelizable_flag()
        cls.compat_tied_weights_keys(model_dir)

    @staticmethod
    def compat_tied_weights_keys(model_dir):
        # transformers 5.x sets all_tied_weights_keys in PreTrainedModel.__init__ and calls
        # tie_weights(missing_keys=...); the remote Ovis2_5/Siglip2NavitModel __init__ skip super and
        # tie_weights(self) takes no kwargs. Provide the empty default and a kwargs-tolerant wrapper.
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        for ref in ('modeling_ovis2_5.Ovis2_5', 'modeling_ovis2_5.Siglip2NavitModel'):
            try:
                cls = get_class_from_dynamic_module(ref, model_dir)
            except Exception:
                continue
            if not hasattr(cls, 'all_tied_weights_keys'):
                cls.all_tied_weights_keys = {}
            orig_tie = cls.tie_weights
            if not getattr(orig_tie, '_ovis_kwargs_tolerant', False):
                def tie_weights(self, *args, _orig=orig_tie, **kwargs):
                    return _orig(self)
                tie_weights._ovis_kwargs_tolerant = True
                cls.tie_weights = tie_weights

    @staticmethod
    def compat_parallelizable_flag():
        # Remote Ovis2_5.__init__ reads sub-model .is_parallelizable, a legacy flag transformers 5.x
        # removed. Restore it so the remote model constructs; 5.x internals no longer use it.
        if not hasattr(PreTrainedModel, 'is_parallelizable'):
            PreTrainedModel.is_parallelizable = True

    @staticmethod
    def compat_register_vision(config, model_dir):
        # The remote model builds its vision tower via AutoModel.from_config(config.vit_config). The
        # vit_config's remote class can carry a different dynamic-module hash than the modeling import
        # that ran AutoModel.register, so AutoModel rejects it. Register the actual vit_config class.
        vit_config = getattr(config, 'vit_config', None)
        if vit_config is None:
            return
        from transformers import AutoModel
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        ModelLoader.compat_torch_fx_flag()
        vit_model_cls = get_class_from_dynamic_module('modeling_ovis2_5.Siglip2NavitModel', model_dir)
        AutoModel.register(type(vit_config), vit_model_cls, exist_ok=True)


# Qwen text families: per-architecture bases own reverse-lookup; template variants keep
# architectures=[] (dense Qwen3 owns the bare template names; moe/next variants are family-qualified).


@register_model
class Qwen2Loader(ModelLoader):
    """Qwen1.5 / Qwen2 / Qwen2.5-1M; reverse-lookup owner for ``Qwen2ForCausalLM``."""

    model_type = 'qwen2'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Qwen2ForCausalLM']
    template = 'qwen'
    requires = ['transformers>=4.37']
    models = [
        'Qwen/Qwen1.5-0.5B-Chat',
        'Qwen/Qwen1.5-1.8B-Chat',
        'Qwen/Qwen1.5-4B-Chat',
        'Qwen/Qwen1.5-7B-Chat',
        'Qwen/Qwen1.5-14B-Chat',
        'Qwen/Qwen1.5-32B-Chat',
        'Qwen/Qwen1.5-72B-Chat',
        'Qwen/Qwen1.5-110B-Chat',
        'Qwen/Qwen1.5-0.5B',
        'Qwen/Qwen1.5-1.8B',
        'Qwen/Qwen1.5-4B',
        'Qwen/Qwen1.5-7B',
        'Qwen/Qwen1.5-14B',
        'Qwen/Qwen1.5-32B',
        'Qwen/Qwen1.5-72B',
        'Qwen/Qwen1.5-110B',
        'Qwen/Qwen2-0.5B-Instruct',
        'Qwen/Qwen2-1.5B-Instruct',
        'Qwen/Qwen2-7B-Instruct',
        'Qwen/Qwen2-72B-Instruct',
        'Qwen/Qwen2-0.5B',
        'Qwen/Qwen2-1.5B',
        'Qwen/Qwen2-7B',
        'Qwen/Qwen2-72B',
        'Qwen/Qwen2.5-7B-Instruct-1M',
        'Qwen/Qwen2.5-14B-Instruct-1M',
        ('PowerInfer/SmallThinker-3B-Preview', 'PowerInfer/SmallThinker-3B-Preview'),
    ]


@register_model
class CodeQwenLoader(Qwen2Loader):
    model_type = 'code_qwen'
    architectures = []
    template = 'qwen'
    tags = ['coding']
    models = [
        'Qwen/CodeQwen1.5-7B',
        'Qwen/CodeQwen1.5-7B-Chat',
        'Qwen/CodeQwen1.5-7B-Chat-AWQ',
    ]


@register_model
class Qwen2MathLoader(Qwen2Loader):
    model_type = 'qwen2_math'
    architectures = []
    template = 'qwen'
    tags = ['math']
    models = [
        'Qwen/Qwen2-Math-1.5B-Instruct',
        'Qwen/Qwen2-Math-7B-Instruct',
        'Qwen/Qwen2-Math-72B-Instruct',
        'Qwen/Qwen2-Math-1.5B',
        'Qwen/Qwen2-Math-7B',
        'Qwen/Qwen2-Math-72B',
    ]


@register_model
class Qwen2_5Loader(Qwen2Loader):
    model_type = 'qwen2_5'
    architectures = []
    template = 'qwen2_5'
    models = [
        'Qwen/Qwen2.5-0.5B-Instruct',
        'Qwen/Qwen2.5-1.5B-Instruct',
        'Qwen/Qwen2.5-3B-Instruct',
        'Qwen/Qwen2.5-7B-Instruct',
        'Qwen/Qwen2.5-14B-Instruct',
        'Qwen/Qwen2.5-32B-Instruct',
        'Qwen/Qwen2.5-72B-Instruct',
        'Qwen/Qwen2.5-0.5B',
        'Qwen/Qwen2.5-1.5B',
        'Qwen/Qwen2.5-3B',
        'Qwen/Qwen2.5-7B',
        'Qwen/Qwen2.5-14B',
        'Qwen/Qwen2.5-32B',
        'Qwen/Qwen2.5-72B',
        ('moonshotai/Kimi-Dev-72B', 'moonshotai/Kimi-Dev-72B'),
    ]


@register_model
class Qwen2_5CoderLoader(Qwen2Loader):
    model_type = 'qwen2_5_coder'
    architectures = []
    template = 'qwen2_5'
    tags = ['coding']
    models = [
        'Qwen/Qwen2.5-Coder-0.5B-Instruct',
        'Qwen/Qwen2.5-Coder-1.5B-Instruct',
        'Qwen/Qwen2.5-Coder-3B-Instruct',
        'Qwen/Qwen2.5-Coder-7B-Instruct',
        'Qwen/Qwen2.5-Coder-14B-Instruct',
        'Qwen/Qwen2.5-Coder-32B-Instruct',
        'Qwen/Qwen2.5-Coder-0.5B',
        'Qwen/Qwen2.5-Coder-1.5B',
        'Qwen/Qwen2.5-Coder-3B',
        'Qwen/Qwen2.5-Coder-7B',
        'Qwen/Qwen2.5-Coder-14B',
        'Qwen/Qwen2.5-Coder-32B',
    ]


@register_model
class Qwen2_5MathLoader(Qwen2Loader):
    model_type = 'qwen2_5_math'
    architectures = []
    template = 'qwen2_5_math'
    tags = ['math']
    models = [
        'Qwen/Qwen2.5-Math-1.5B-Instruct',
        'Qwen/Qwen2.5-Math-7B-Instruct',
        'Qwen/Qwen2.5-Math-72B-Instruct',
        'Qwen/Qwen2.5-Math-1.5B',
        'Qwen/Qwen2.5-Math-7B',
        'Qwen/Qwen2.5-Math-72B',
    ]


@register_model
class MarcoO1Loader(Qwen2Loader):
    model_type = 'marco_o1'
    architectures = []
    template = 'marco_o1'
    models = [('AIDC-AI/Marco-o1', 'AIDC-AI/Marco-o1')]


@register_model
class QwQPreviewLoader(Qwen2Loader):
    model_type = 'qwq_preview'
    architectures = []
    template = 'qwq_preview'
    models = [('Qwen/QwQ-32B-Preview', 'Qwen/QwQ-32B-Preview')]


@register_model
class QwQLoader(Qwen2Loader):
    model_type = 'qwq'
    architectures = []
    template = 'qwq'
    models = ['Qwen/QwQ-32B', 'Qwen/QwQ-32B-AWQ']


@register_model
class Qwen2MoeLoader(ModelLoader):
    """Qwen1.5-MoE / Qwen2-57B-A14B; reverse-lookup owner for ``Qwen2MoeForCausalLM``."""

    model_type = 'qwen2_moe'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Qwen2MoeForCausalLM']
    template = 'qwen'
    requires = ['transformers>=4.40']
    is_moe = True
    models = [
        'Qwen/Qwen1.5-MoE-A2.7B-Chat',
        'Qwen/Qwen1.5-MoE-A2.7B',
        'Qwen/Qwen2-57B-A14B-Instruct',
        'Qwen/Qwen2-57B-A14B',
    ]


@register_model
class Qwen3Loader(ModelLoader):
    """Qwen3 dense; reverse-lookup owner for ``Qwen3ForCausalLM``. Owns the bare thinking/nothinking
    template names (moe/next reuse the templates under family-qualified model_types)."""

    model_type = 'qwen3'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Qwen3ForCausalLM']
    template = 'qwen3'
    requires = ['transformers>=4.51']
    models = [
        'Qwen/Qwen3-0.6B-Base',
        'Qwen/Qwen3-1.7B-Base',
        'Qwen/Qwen3-4B-Base',
        'Qwen/Qwen3-8B-Base',
        'Qwen/Qwen3-14B-Base',
        'Qwen/Qwen3-0.6B',
        'Qwen/Qwen3-1.7B',
        'Qwen/Qwen3-4B',
        'Qwen/Qwen3-8B',
        'Qwen/Qwen3-14B',
        'Qwen/Qwen3-32B',
        # quantized releases (same architecture/template; the quant config rides in the checkpoint)
        'Qwen/Qwen3-0.6B-FP8',
        'Qwen/Qwen3-1.7B-FP8',
        'Qwen/Qwen3-4B-FP8',
        'Qwen/Qwen3-8B-FP8',
        'Qwen/Qwen3-14B-FP8',
        'Qwen/Qwen3-32B-FP8',
        'Qwen/Qwen3-4B-AWQ',
        'Qwen/Qwen3-8B-AWQ',
        'Qwen/Qwen3-14B-AWQ',
        'Qwen/Qwen3-32B-AWQ',
        'swift/Qwen3-32B-AWQ',
    ]


@register_model
class Qwen3GuardLoader(Qwen3Loader):
    model_type = 'qwen3_guard'
    architectures = []
    template = 'qwen3_guard'
    models = ['Qwen/Qwen3Guard-Gen-0.6B', 'Qwen/Qwen3Guard-Gen-4B', 'Qwen/Qwen3Guard-Gen-8B']


@register_model
class YuFengXGuardLoader(Qwen3Loader):
    model_type = 'yufeng_xguard'
    architectures = []
    template = 'yufeng_xguard'
    models = [
        'Alibaba-AAIG/YuFeng-XGuard-Reason-0.6B',
        'Alibaba-AAIG/YuFeng-XGuard-Reason-8B',
    ]


@register_model
class Qwen3ThinkingLoader(Qwen3Loader):
    model_type = 'qwen3_thinking'
    architectures = []
    template = 'qwen3_thinking'
    models = ['Qwen/Qwen3-4B-Thinking-2507', 'Qwen/Qwen3-4B-Thinking-2507-FP8']


@register_model
class Qwen3NoThinkingLoader(Qwen3Loader):
    model_type = 'qwen3_nothinking'
    architectures = []
    template = 'qwen3_nothinking'
    models = ['Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-4B-Instruct-2507-FP8']


@register_model
class Qwen3MoeLoader(ModelLoader):
    """Qwen3-MoE; reverse-lookup owner for ``Qwen3MoeForCausalLM``."""

    model_type = 'qwen3_moe'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Qwen3MoeForCausalLM']
    template = 'qwen3'
    requires = ['transformers>=4.51']
    is_moe = True
    models = [
        'Qwen/Qwen3-30B-A3B-Base',
        'Qwen/Qwen3-30B-A3B',
        'Qwen/Qwen3-235B-A22B',
        ('iic/Tongyi-DeepResearch-30B-A3B', 'Alibaba-NLP/Tongyi-DeepResearch-30B-A3B'),
        # quantized releases
        'Qwen/Qwen3-30B-A3B-FP8',
        'Qwen/Qwen3-235B-A22B-FP8',
        ('swift/Qwen3-30B-A3B-AWQ', 'cognitivecomputations/Qwen3-30B-A3B-AWQ'),
        ('swift/Qwen3-235B-A22B-AWQ', 'cognitivecomputations/Qwen3-235B-A22B-AWQ'),
    ]


@register_model
class Qwen3MoeNoThinkingLoader(Qwen3MoeLoader):
    model_type = 'qwen3_moe_nothinking'
    architectures = []
    template = 'qwen3_nothinking'
    models = [
        'Qwen/Qwen3-30B-A3B-Instruct-2507',
        'Qwen/Qwen3-235B-A22B-Instruct-2507',
        ('AIDC-AI/Marco-Nano-Base', 'AIDC-AI/Marco-Nano-Base'),
        ('AIDC-AI/Marco-Mini-Instruct', 'AIDC-AI/Marco-Mini-Instruct'),
        ('AIDC-AI/Marco-Nano-Instruct', 'AIDC-AI/Marco-Nano-Instruct'),
        ('AIDC-AI/Marco-Mini-Base', 'AIDC-AI/Marco-Mini-Base'),
        ('AIDC-AI/Marco-Mini-Global-Base', 'AIDC-AI/Marco-Mini-Global-Base'),
        # quantized releases
        'Qwen/Qwen3-30B-A3B-Instruct-2507-FP8',
        'Qwen/Qwen3-235B-A22B-Instruct-2507-FP8',
        'swift/Qwen3-235B-A22B-Instruct-2507-AWQ',
    ]


@register_model
class Qwen3MoeThinkingLoader(Qwen3MoeLoader):
    model_type = 'qwen3_moe_thinking'
    architectures = []
    template = 'qwen3_thinking'
    models = [
        'Qwen/Qwen3-30B-A3B-Thinking-2507',
        'Qwen/Qwen3-235B-A22B-Thinking-2507',
        ('iic/QwenLong-L1.5-30B-A3B', 'Tongyi-Zhiwen/QwenLong-L1.5-30B-A3B'),
        # quantized releases
        'Qwen/Qwen3-30B-A3B-Thinking-2507-FP8',
        'Qwen/Qwen3-235B-A22B-Thinking-2507-FP8',
        'swift/Qwen3-235B-A22B-Thinking-2507-AWQ',
    ]


@register_model
class Qwen3MoeCoderLoader(Qwen3MoeLoader):
    model_type = 'qwen3_moe_coder'
    architectures = []
    template = 'qwen3_coder'
    tags = ['coding']
    models = [
        'Qwen/Qwen3-Coder-30B-A3B-Instruct',
        'Qwen/Qwen3-Coder-480B-A35B-Instruct',
        # quantized releases
        'Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8',
        'Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8',
        'swift/Qwen3-Coder-480B-A35B-Instruct-AWQ',
    ]


@register_model
class Qwen3NextLoader(ModelLoader):
    """Qwen3-Next; reverse-lookup owner for ``Qwen3NextForCausalLM``. Its base group is the
    ``qwen3_nothinking`` (Instruct) template."""

    model_type = 'qwen3_next'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Qwen3NextForCausalLM']
    template = 'qwen3_nothinking'
    requires = ['transformers>=4.57']
    is_moe = True
    models = ['Qwen/Qwen3-Next-80B-A3B-Instruct', 'Qwen/Qwen3-Next-80B-A3B-Instruct-FP8']


@register_model
class Qwen3NextThinkingLoader(Qwen3NextLoader):
    model_type = 'qwen3_next_thinking'
    architectures = []
    template = 'qwen3_thinking'
    models = ['Qwen/Qwen3-Next-80B-A3B-Thinking', 'Qwen/Qwen3-Next-80B-A3B-Thinking-FP8']


@register_model
class Qwen3NextCoderLoader(Qwen3NextLoader):
    model_type = 'qwen3_next_coder'
    architectures = []
    template = 'qwen3_coder'
    tags = ['coding']
    models = [
        'Qwen/Qwen3-Coder-Next-Base',
        'Qwen/Qwen3-Coder-Next',
        'Qwen/Qwen3-Coder-Next-FP8',
    ]


@register_model
class Qwen3EmbLoader(Qwen3Loader):
    """Qwen3-Embedding: a plain ``Qwen3ForCausalLM`` checkpoint pinned to the embedding task.

    Embedding is a different task, so the architecture stays declared; reverse-lookup returns
    qwen3 / qwen3_emb / qwen3_reranker together and the caller picks by id.
    """

    model_type = 'qwen3_emb'
    architectures = ['Qwen3ForCausalLM']
    template = 'qwen3_emb'
    task_type = 'embedding'
    tags = ['embedding']
    mcore_model_type = 'qwen3_emb'
    models = ['Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Embedding-4B', 'Qwen/Qwen3-Embedding-8B']


@register_model
class Qwen3RerankerLoader(Qwen3Loader):
    """Qwen3-Reranker: like ``Qwen3EmbLoader``, a bare ``Qwen3ForCausalLM`` + its own template;
    the mcore counterpart is plain ``gpt``."""

    model_type = 'qwen3_reranker'
    architectures = ['Qwen3ForCausalLM']  # see Qwen3EmbLoader: distinct task, keep it declared
    template = 'qwen3_reranker'
    task_type = 'reranker'
    tags = ['reranker']
    mcore_model_type = 'gpt'
    models = ['Qwen/Qwen3-Reranker-0.6B', 'Qwen/Qwen3-Reranker-4B', 'Qwen/Qwen3-Reranker-8B']


@register_model
class MidashengLMLoader(ModelLoader):
    """MiDashengLM: an audio LM (Dasheng encoder + Qwen2.5 decoder), remote-code ``MiDashengLMModel``
    loaded via ``AutoModel`` + trust_remote_code. ``audio_encoder.float()`` is required: the Dasheng
    encoder is numerically unstable in bf16/fp16."""

    model_type = 'midashenglm'
    model_cls = 'transformers:AutoModel'
    trust_remote_code = True
    architectures = ['MiDashengLMModel']
    template = 'midashenglm'
    requires = ['transformers>=4.52', 'soundfile']
    tags = ['audio']
    is_multimodal = True
    models = [('mispeech/midashenglm-7b', 'mispeech/midashenglm-7b')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model='decoder',
            aligner='audio_projector',
            vision_tower='audio_encoder',
        )

    def process_model(self, model):
        model = super().process_model(model)
        model.audio_encoder.float()
        return model


# ---------------------------- task variants: embedding / reward / PRM ----------------------------


@register_model
class Qwen2GteLoader(Qwen2Loader):
    """gte-Qwen2: a ``Qwen2ForCausalLM`` checkpoint served as a sentence embedder; the pipeline
    construction lives at the model layer (``swift/dev/model/sentence_transformer_model.py``).
    A task variant, so the architecture stays declared and the caller disambiguates by id.

    ``trust_remote_code`` must stay False: the bundled ``modeling_qwen.py`` is a stale 4.41-era copy
    reading ``config.rope_theta``, which transformers 5.x migrated into ``rope_parameters``, so the
    remote code crashes at load; the native ``Qwen2Model`` loads the same weights correctly.
    """

    model_type = 'qwen2_gte'
    architectures = ['Qwen2ForCausalLM']
    template = 'dummy'
    task_type = 'embedding'
    tags = ['embedding']
    model_framework = 'sentence_transformers'
    trust_remote_code = False
    models = [
        ('iic/gte_Qwen2-1.5B-instruct', 'Alibaba-NLP/gte-Qwen2-1.5B-instruct'),
        ('iic/gte_Qwen2-7B-instruct', 'Alibaba-NLP/gte-Qwen2-7B-instruct'),
    ]


@register_model
class Qwen2RewardLoader(ModelLoader):
    """Qwen2-Math-RM: a reward model. ``Qwen2ForRewardModel`` is not in transformers 5.5; the
    checkpoint's ``auto_map`` maps ``AutoModel`` to its remote-code class, so it loads with
    ``AutoModel`` + trust_remote_code. ``is_reward`` marks the num_labels=1 reward head.
    Reverse-lookup owner for ``Qwen2ForRewardModel``."""

    model_type = 'qwen2_reward'
    model_cls = 'transformers:AutoModel'
    architectures = ['Qwen2ForRewardModel']
    template = 'qwen'
    trust_remote_code = True
    is_reward = True
    requires = ['transformers>=4.37']
    models = [('Qwen/Qwen2-Math-RM-72B', 'Qwen/Qwen2-Math-RM-72B')]


@register_model
class Qwen2_5MathRewardLoader(Qwen2RewardLoader):
    """Qwen2.5-Math-RM: same reward head as ``Qwen2RewardLoader``, different (math) template."""

    model_type = 'qwen2_5_math_reward'
    architectures = []  # template variant of the qwen2_reward architecture; owner stays `qwen2_reward`
    template = 'qwen2_5_math'
    models = [('Qwen/Qwen2.5-Math-RM-72B', 'Qwen/Qwen2.5-Math-RM-72B')]


@register_model
class Qwen2_5PRMLoader(ModelLoader):
    """Qwen2.5-Math-PRM: a process reward model scoring each reasoning step (per-token 2-class head).
    ``Qwen2ForProcessRewardModel`` is not in transformers 5.5, so it loads through remote code
    (``AutoModel`` + trust_remote_code). The per-step head must come from the checkpoint's own class:
    there is no ``prm`` builder task, so ``task_type`` is NOT pinned; ``is_reward`` handles num_labels.
    Reverse-lookup owner for ``Qwen2ForProcessRewardModel``."""

    model_type = 'qwen2_5_prm'
    model_cls = 'transformers:AutoModel'
    architectures = ['Qwen2ForProcessRewardModel']
    template = 'qwen2_5_math_prm'
    trust_remote_code = True
    is_reward = True
    requires = ['transformers>=4.37']
    models = [
        ('Qwen/Qwen2.5-Math-PRM-7B', 'Qwen/Qwen2.5-Math-PRM-7B'),
        ('Qwen/Qwen2.5-Math-7B-PRM800K', 'Qwen/Qwen2.5-Math-7B-PRM800K'),
        ('Qwen/Qwen2.5-Math-PRM-72B', 'Qwen/Qwen2.5-Math-PRM-72B'),
    ]


# ---------------------------- Qwen-Omni (thinker + talker) ----------------------------


class _QwenOmniLoader(Qwen2VLLoader):
    """Shared plumbing for the Qwen-Omni families (thinker LM + talker/token2wav generator).

    Reuses Qwen2-VL's env setup but points ``process_tokenizer`` at ``qwen_omni_utils.vision_process``.
    The outer model is a thin wrapper whose real language model is ``.thinker``, so ``process_model``
    proxies the top-level methods to it.
    """

    @staticmethod
    def _omni_model_arch(aligner, generator):
        from packaging.version import Version
        from transformers import __version__

        nested = Version(__version__) >= Version('5.23')
        prefix = 'thinker.model' if nested else 'thinker'
        language_model = f'{prefix}.language_model' if nested else 'thinker.model'
        return ModelArch(
            language_model=[language_model, 'thinker.lm_head'],
            aligner=[f'{prefix}.{name}' for name in aligner],
            vision_tower=[f'{prefix}.audio_tower', f'{prefix}.visual'],
            generator=generator,
        )

    def build_multimodal_graph_adapter(self, processor, config):
        return None

    def process_config(self, config):
        # Opt-in audio decoder (talker/token2wav). Off unless ENABLE_AUDIO_OUTPUT is set.
        enable = os.getenv('ENABLE_AUDIO_OUTPUT')
        if enable is not None:
            config.enable_audio_output = enable.lower() in ('1', 'true', 'yes', 'on')
        return config

    def process_tokenizer(self, processor):
        from qwen_omni_utils import vision_process

        from ._qwen_vl_utils import patch_qwen_vl_utils

        processor.global_vars = patch_qwen_vl_utils(vision_process)
        return processor

    def process_model(self, model):
        model = super().process_model(model)
        self.delegate_to_submodel(model, 'thinker')
        # These intermediates are not returnable tensors; keep them out of the inference outputs.
        model.config.keys_to_ignore_at_inference += ['hidden_states', 'attention_mask']
        model.config.talker_config.pad_token_id = None
        return model


@register_model
class Qwen2_5OmniLoader(_QwenOmniLoader):
    model_type = 'qwen2_5_omni'
    model_cls = 'transformers:Qwen2_5OmniForConditionalGeneration'
    processor_cls = 'transformers:Qwen2_5OmniProcessor'
    architectures = ['Qwen2_5OmniModel', 'Qwen2_5OmniForConditionalGeneration']
    template = 'qwen2_5_omni'
    requires = ['transformers>=4.50', 'soundfile', 'qwen_omni_utils', 'decord']
    tags = ['vision', 'video', 'audio']
    is_multimodal = True
    image_patch_size = 14
    # spk_dict.pt (speaker embeddings) is not a standard weight file, so pull it explicitly; the
    # empty ignore list also disables the default download skips.
    additional_saved_files = ['spk_dict.pt']
    ignore_patterns = []
    models = [('Qwen/Qwen2.5-Omni-3B', 'Qwen/Qwen2.5-Omni-3B'), ('Qwen/Qwen2.5-Omni-7B', 'Qwen/Qwen2.5-Omni-7B')]

    @property
    def model_arch(self) -> ModelArch:
        return self._omni_model_arch(['audio_tower.proj', 'visual.merger'], ['talker', 'token2wav'])


@register_model
class Qwen3OmniMoeLoader(_QwenOmniLoader):
    """Qwen3-Omni-MoE. The audio-pad token id is set in ``build_processor`` (the one hook holding
    both config and processor)."""

    model_type = 'qwen3_omni_moe'
    model_cls = 'transformers:Qwen3OmniMoeForConditionalGeneration'
    processor_cls = 'transformers:Qwen3OmniMoeProcessor'
    architectures = ['Qwen3OmniMoeForConditionalGeneration']
    template = 'qwen3_omni'
    requires = ['transformers>=4.57.dev0', 'soundfile', 'decord', 'qwen_omni_utils>=0.0.9']
    tags = ['vision', 'video', 'audio']
    is_multimodal = True
    is_moe = True
    image_patch_size = 16
    models = [
        'Qwen/Qwen3-Omni-30B-A3B-Instruct',
        'Qwen/Qwen3-Omni-30B-A3B-Thinking',
        'Qwen/Qwen3-Omni-30B-A3B-Captioner',
    ]

    @property
    def model_arch(self) -> ModelArch:
        return self._omni_model_arch(
            ['audio_tower.proj1', 'audio_tower.proj2', 'visual.merger', 'visual.merger_list'],
            ['talker', 'code2wav'],
        )

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        processor = super().build_processor(model_dir, config, **kwargs)
        config.thinker_config.audio_token_id = processor.tokenizer.encode('<|audio_pad|>')[0]
        return processor


# Qwen3 speech: the model classes ship in the `qwen-asr` / `qwen-tts` pip packages, not transformers;
# version pins guard the package's compatibility, not the checkpoint's.


@register_model
class Qwen3ASRLoader(ModelLoader):
    """Qwen3-ASR: config, processor and model class all come from the ``qwen-asr`` package;
    ``build_config`` imports it first, and a process without it keeps the native registration
    (sampler only -- an HF build fails in ``resolve_model_cls`` because the native layout differs).

    The ``transformers==4.57.6`` pin is relaxed via ``compat_check_model_inputs`` (the package uses
    the 4.x ``@check_model_inputs()`` factory spelling). Caveat: the shim only restores the calling
    convention; whether every auxiliary output lands where the package expects is unverified.
    ``process_model`` proxies the wrapper's calls to ``thinker``.
    """

    model_type = 'qwen3_asr'
    # Declared, not probed: the only class that can load this checkpoint's weights. Resolving it
    # on a process without the package raises ImportError before any weight is read.
    model_cls = 'qwen_asr.core.transformers_backend.modeling_qwen3_asr:Qwen3ASRForConditionalGeneration'
    architectures = ['Qwen3ASRForConditionalGeneration']
    template = 'qwen3_asr'
    requires = ['qwen-asr']
    tags = ['audio']
    is_multimodal = True
    models = [('Qwen/Qwen3-ASR-1.7B', 'Qwen/Qwen3-ASR-1.7B'), ('Qwen/Qwen3-ASR-0.6B', 'Qwen/Qwen3-ASR-0.6B')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['thinker.model', 'thinker.lm_head'],
            aligner=['thinker.audio_tower.proj1', 'thinker.audio_tower.proj2'],
            vision_tower=['thinker.audio_tower'],
        )

    def build_config(self, model_dir: str, **kwargs):
        # Import the package first so its class is the one transformers resolves; without the package
        # an HF build fails loudly in resolve_model_cls rather than loading a mismatched native layout.
        try:
            ModelLoader.compat_check_model_inputs()
            import qwen_asr  # noqa: F401
        except ImportError:
            pass
        return super().build_config(model_dir, **kwargs)

    def process_model(self, model):
        model = super().process_model(model)
        self.delegate_to_submodel(model, 'thinker')
        return model


@register_model
class Qwen3TTSLoader(ModelLoader):
    """Qwen3-TTS: the ``qwen-tts`` package does not self-register, so ``build_config`` wires its
    config/model/processor classes into the Auto* registries under ``qwen3_tts`` (idempotent).

    Training behaviour: ``Qwen3TTSTrainingPatch`` is the dual-channel training step itself (splits
    text/codec channels, injects the speaker embedding at codec position 6, folds in the sub-talker
    codec embeddings and adds a sub-talker loss); ``speaker_encoder`` is frozen; the external
    ``Qwen3TTSTokenizer`` (``tts_tokenizer_path`` env knob) is attached to the processor as
    ``tts_tokenizer``; embeddings/gradient-checkpointing calls delegate to ``talker``.

    Three transformers 4.x/5.x gaps are bridged before importing the package:
    ``compat_check_model_inputs`` (the 4.x ``@deco()`` factory spelling would raise at import),
    ``compat_rope_init_default`` (5.x removed ``ROPE_INIT_FUNCTIONS['default']``, which the vendored
    rotary classes index), and ``compat_rope_buffer_init`` (5.x meta loading leaves the vendored
    rotary ``inv_freq`` uninitialized -- silent numeric corruption, not an exception).
    """

    model_type = 'qwen3_tts'
    model_cls = 'transformers:AutoModel'
    architectures = ['Qwen3TTSForConditionalGeneration']
    template = 'qwen3_tts'
    requires = ['qwen-tts']
    tags = ['audio', 'tts']
    is_multimodal = True
    models = [
        'Qwen/Qwen3-TTS-12Hz-1.7B-Base',
        'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
        'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
        'Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice',
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model=['talker'], generator=['speaker_encoder'])

    @staticmethod
    def compat_rope_buffer_init():
        """Restore the vendored 4.x rotary buffers after transformers 5.x meta-device loading.

        5.x materializes non-persistent buffers with ``torch.empty_like`` and relies on
        ``_init_weights`` to recompute them; ``qwen_tts``'s 4.x-era overrides do not handle rotary
        modules (the tokenizer's class is even named ``...RotatoryEmbedding``, missing the base
        name-match), leaving ``inv_freq`` uninitialized -- silent numeric corruption. Wrap each
        vendored ``_init_weights`` to recompute any module carrying the 4.x rotary pattern
        (``rope_init_fn`` + ``inv_freq`` buffer). Idempotent; value-identical no-op on 4.x.
        """
        import transformers
        from qwen_tts.core.models import modeling_qwen3_tts
        from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2

        for modeling_module in (modeling_qwen3_tts, modeling_qwen3_tts_tokenizer_v2):
            for cls in vars(modeling_module).values():
                if not (isinstance(cls, type) and issubclass(cls, transformers.PreTrainedModel)
                        and cls.__module__ == modeling_module.__name__):
                    continue
                origin = cls._init_weights
                if getattr(origin, '_swift_compat', False):
                    continue

                def _init_weights(self, module, _origin=origin):
                    _origin(self, module)
                    if hasattr(module, 'rope_init_fn') and hasattr(module, 'inv_freq'):
                        inv_freq, attention_scaling = module.rope_init_fn(module.config, module.inv_freq.device)
                        module.inv_freq.copy_(inv_freq)
                        if hasattr(module, 'original_inv_freq'):
                            module.original_inv_freq.copy_(inv_freq)
                        module.attention_scaling = attention_scaling

                _init_weights._swift_compat = True
                cls._init_weights = _init_weights

    @staticmethod
    def compat_config_special_tokens():
        """Restore the transformers 4.x special-token attribute guarantee on vendored configs.

        5.x raises ``AttributeError`` for absent ``pad/bos/eos_token_id`` where 4.x defaulted them
        to None; ``qwen_tts`` reads them directly and the Base checkpoint's talker config omits
        pad_token_id. Wrap the vendored config classes' ``__init__`` to re-establish the three
        attributes when absent. Idempotent; a no-op on 4.x.
        """
        import transformers
        from qwen_tts.core.models import configuration_qwen3_tts
        from qwen_tts.core.tokenizer_12hz import configuration_qwen3_tts_tokenizer_v2

        for config_module in (configuration_qwen3_tts, configuration_qwen3_tts_tokenizer_v2):
            for cls in vars(config_module).values():
                if not (isinstance(cls, type) and issubclass(cls, transformers.PretrainedConfig)
                        and cls.__module__ == config_module.__name__):
                    continue
                origin = cls.__init__
                if getattr(origin, '_swift_compat', False):
                    continue

                def __init__(self, *args, _origin=origin, **kwargs):
                    _origin(self, *args, **kwargs)
                    for attr in ('pad_token_id', 'bos_token_id', 'eos_token_id'):
                        try:
                            getattr(self, attr)
                        except AttributeError:
                            setattr(self, attr, None)

                __init__._swift_compat = True
                cls.__init__ = __init__

    @staticmethod
    def compat_register_auto():
        """Wire the vendored ``qwen_tts`` classes into the Auto* registries (idempotent).

        Must run in every process that constructs the config/processor/model: the driver builds the
        config and hands it to the Ray actor via ``config=``, so the actor skips ``build_config`` and
        would otherwise call ``AutoModel.from_pretrained`` with an unregistered ``Qwen3TTSConfig``.
        """
        from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration, Qwen3TTSProcessor
        from transformers import AutoConfig, AutoModel, AutoProcessor

        AutoConfig.register('qwen3_tts', Qwen3TTSConfig, exist_ok=True)
        AutoModel.register(Qwen3TTSConfig, Qwen3TTSForConditionalGeneration, exist_ok=True)
        AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor, exist_ok=True)

    def build_config(self, model_dir: str, **kwargs):
        ModelLoader.compat_check_model_inputs()
        self.compat_rope_init_default()
        self.compat_rope_buffer_init()
        self.compat_config_special_tokens()
        self.compat_register_auto()
        return super().build_config(model_dir, **kwargs)

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        ModelLoader.compat_check_model_inputs()
        self.compat_rope_init_default()
        self.compat_rope_buffer_init()
        self.compat_config_special_tokens()
        self.compat_register_auto()
        from qwen_tts import Qwen3TTSTokenizer

        from swift.dev.utils import get_env_args, safe_snapshot_download

        processor = super().build_processor(model_dir, config, **kwargs)
        tts_path = get_env_args('tts_tokenizer_path', str, 'Qwen/Qwen3-TTS-Tokenizer-12Hz')
        tokenizer_path = safe_snapshot_download(tts_path)
        processor.tts_tokenizer = Qwen3TTSTokenizer.from_pretrained(tokenizer_path, device_map='cpu')
        return processor

    def process_model(self, model):
        model = super().process_model(model)
        from twinkle.patch import apply_patch

        from swift.dev.patch.transformers_qwen3_tts import Qwen3TTSTrainingPatch

        self.delegate_to_submodel(model, 'talker', ['get_input_embeddings', 'gradient_checkpointing_enable'])
        if model.speaker_encoder is not None:
            for param in model.speaker_encoder.parameters():
                param.requires_grad = False
        # Applied persistently (not via apply_context): the forward swap must survive the load context.
        apply_patch(model, Qwen3TTSTrainingPatch())
        return model


@register_model
class Qwen3_5EmbLoader(Qwen3_5Loader):
    """UEmbed: Qwen3.5 loading with the embedding chat template.

    The checkpoint reads one token in front of a trailing run of ``num_eos_tokens`` end tokens, which
    ``sparse_info.json`` states. v4 pooled inside an HF forward hook; v5 pools in the processor,
    which moves its endpoint back by the template's ``num_eos_tokens``. ``task_type="embedding"``
    makes the embedding task install its feature-extraction patch, and vLLM's
    ``UEmbedForConditionalGeneration`` alias comes from the ``vllm.general_plugins`` entry point.
    """

    model_type = 'qwen3_5_emb'
    template = 'qwen3_5_emb'
    architectures = []  # template variant of qwen3_5
    task_type = 'embedding'
    # `sparse_info.json` states the pooling offset; without it a re-loaded export pools on the
    # last end token instead of the token in front of the run.
    additional_saved_files = ['sparse_info.json', 'sparse_weights.pt']
    models = ['iic/UEmbed-2B']


@register_model
class WeMMEmbeddingLoader(Qwen3_5EmbLoader):
    """WeMM-Embedding: the Qwen3.5 stack behind a ``WeMMEmbedding`` head; the checkpoint keeps both
    architecture names, so reverse-lookup for ``Qwen3_5ForConditionalGeneration`` resolves to either
    this family or ``qwen3_5``."""

    model_type = 'wemm_embedding'
    template = 'wemm_embedding'
    architectures = ['WeMMEmbedding', 'Qwen3_5ForConditionalGeneration']
    tags = ['vision', 'video', 'embedding']
    models = [
        ('Tencent-Hunyuan/WeMM-Embedding-2B', 'tencent/WeMM-Embedding-2B'),
        ('Tencent-Hunyuan/WeMM-Embedding-4B', 'tencent/WeMM-Embedding-4B'),
        ('Tencent-Hunyuan/WeMM-Embedding-9B', 'tencent/WeMM-Embedding-9B'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner=['model.visual.merger'],
            vision_tower=['model.visual'],
        )

    def process_model(self, model):
        model = super().process_model(model)
        from twinkle.patch import apply_patch

        from swift.dev.patch.wemm_embedding import WeMMEmbeddingPatch

        apply_patch(model, WeMMEmbeddingPatch())
        return model
