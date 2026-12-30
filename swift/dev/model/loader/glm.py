# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from transformers import AutoConfig, PretrainedConfig

from .base import ModelArch, ModelLoader, register_model


# ------------------------------- text, dense -------------------------------
@register_model
class Glm4Loader(ModelLoader):
    model_type = 'glm4'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Glm4ForCausalLM']
    template = 'glm4'
    requires = ['transformers>=4.51']
    models = [
        'ZhipuAI/GLM-4-9B-0414',
        'ZhipuAI/GLM-4-32B-0414',
        'ZhipuAI/GLM-4-32B-Base-0414',
        'ZhipuAI/GLM-Z1-9B-0414',
        'ZhipuAI/GLM-Z1-32B-0414',
    ]


@register_model
class Glm4Z1RuminationLoader(Glm4Loader):
    model_type = 'glm4_z1_rumination'
    template = 'glm4_z1_rumination'
    architectures = []  # template variant of glm4; keep reverse-lookup on the base
    models = ['ZhipuAI/GLM-Z1-Rumination-32B-0414']


@register_model
class GlmEdgeLoader(ModelLoader):
    model_type = 'glm_edge'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['GlmForCausalLM']
    template = 'chatglm4'
    requires = ['transformers>=4.46']
    models = ['ZhipuAI/glm-edge-1.5b-chat', 'ZhipuAI/glm-edge-4b-chat']


# ------------------------------- text, MoE -------------------------------
@register_model
class Glm4MoeLoader(ModelLoader):
    model_type = 'glm4_moe'
    model_cls = 'transformers:Glm4MoeForCausalLM'
    architectures = ['Glm4MoeForCausalLM']
    template = 'glm4_5'
    requires = ['transformers>=4.54']
    models = [
        'ZhipuAI/GLM-4.5-Air-Base',
        'ZhipuAI/GLM-4.5-Air',
        'ZhipuAI/GLM-4.5-Air-FP8',
        'ZhipuAI/GLM-4.5-Base',
        'ZhipuAI/GLM-4.5',
        'ZhipuAI/GLM-4.5-FP8',
        'ZhipuAI/GLM-4.6',
        'ZhipuAI/GLM-4.6-FP8',
    ]

    @property
    def model_arch(self) -> ModelArch:
        # dense-shaped LLM whose `Glm4MoeMoE` block must be a ZeRO-3 leaf.
        return ModelArch(moe_block='Glm4MoeMoE')


@register_model
class Glm4_7Loader(Glm4MoeLoader):
    model_type = 'glm4_7'
    template = 'glm4_7'
    architectures = []  # template variant of glm4_moe (same Glm4MoeForCausalLM)
    models = ['ZhipuAI/GLM-4.7', 'ZhipuAI/GLM-4.7-FP8']


@register_model
class Glm4MoeLiteLoader(ModelLoader):
    model_type = 'glm4_moe_lite'
    model_cls = 'transformers:Glm4MoeLiteForCausalLM'
    architectures = ['Glm4MoeLiteForCausalLM']
    template = 'glm4_7'
    requires = ['transformers>=5.0.0.dev']
    models = ['ZhipuAI/GLM-4.7-Flash']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(moe_block='Glm4MoeLiteMoE')


@register_model
class GlmMoeDsaLoader(ModelLoader):
    model_type = 'glm_moe_dsa'
    model_cls = 'transformers:GlmMoeDsaForCausalLM'
    architectures = ['GlmMoeDsaForCausalLM']
    template = 'glm4_7'
    requires = ['transformers>=5.2.0']
    models = ['ZhipuAI/GLM-5']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(moe_block='GlmMoeDsaMoE')


@register_model
class Glm5_1Loader(GlmMoeDsaLoader):
    model_type = 'glm5_1'
    template = 'glm5_1'
    architectures = []  # template variant of glm_moe_dsa
    models = ['ZhipuAI/GLM-5.1', 'ZhipuAI/GLM-5.1-FP8']


@register_model
class Glm5_2Loader(GlmMoeDsaLoader):
    model_type = 'glm5_2'
    template = 'glm5_2'
    architectures = []  # template variant of glm_moe_dsa
    models = ['ZhipuAI/GLM-5.2', 'ZhipuAI/GLM-5.2-FP8']


# ------------------------------- vision -------------------------------
@register_model
class Glm4vLoader(ModelLoader):
    model_type = 'glm4v'
    model_cls = 'transformers:Glm4vForConditionalGeneration'
    architectures = ['Glm4vForConditionalGeneration']
    template = 'glm4v'
    requires = ['transformers>=4.53']
    is_multimodal = True
    tags = ['vision', 'video']
    models = ['ZhipuAI/GLM-4.1V-9B-Base', 'ZhipuAI/GLM-4.1V-9B-Thinking', 'ZhipuAI/AutoGLM-Phone-9B']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.visual.merger',
            vision_tower='model.visual',
        )


@register_model
class Glm4_5vLoader(Glm4vLoader):
    model_type = 'glm4_5v'
    template = 'glm4_5v'
    architectures = []  # template variant of glm4v (dense Glm4vForConditionalGeneration)
    # highest floor across the two merged groups (Glyph needs >=4.57, GLM-4.6V-Flash >=5.0.0.dev)
    requires = ['transformers>=5.0.0.dev']
    models = ['ZhipuAI/Glyph', 'ZhipuAI/GLM-4.6V-Flash']


@register_model
class Glm4vMoeLoader(Glm4vLoader):
    model_type = 'glm4v_moe'
    model_cls = 'transformers:Glm4vMoeForConditionalGeneration'
    architectures = ['Glm4vMoeForConditionalGeneration']
    template = 'glm4_5v'
    # highest floor: base group needs >=4.56, GLM-4.6V group >=5.0.0.dev
    requires = ['transformers>=5.0.0.dev']
    models = ['ZhipuAI/GLM-4.5V', 'ZhipuAI/GLM-4.5V-FP8', 'ZhipuAI/GLM-4.6V', 'ZhipuAI/GLM-4.6V-FP8']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.visual.merger',
            vision_tower='model.visual',
            moe_block='Glm4vMoeTextMoE',
        )


@register_model
class GlmOcrLoader(Glm4vLoader):
    model_type = 'glm_ocr'
    model_cls = 'transformers:AutoModelForImageTextToText'
    architectures = ['GlmOcrForConditionalGeneration']
    template = 'glm_ocr'
    requires = ['transformers>=5.0.1dev0']
    tags = ['vision']
    models = ['ZhipuAI/GLM-OCR']  # model_arch inherited from Glm4vLoader (glm4v partitions, no MoE)


@register_model
class GlmEdgeVLoader(ModelLoader):
    model_type = 'glm_edge_v'
    model_cls = 'transformers:AutoModelForCausalLM'
    processor_cls = 'transformers:AutoImageProcessor'
    architectures = ['GlmForCausalLM']
    template = 'glm_edge_v'
    requires = ['transformers>=4.46']
    tags = ['vision']
    is_multimodal = True
    # 'glm-edge-4b-chat' is also listed under `glm_edge`; id-match resolves it to whichever
    # registers first (glm_edge, the text family).
    models = ['ZhipuAI/glm-edge-v-2b', 'ZhipuAI/glm-edge-4b-chat']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model='model.layers', vision_tower='model.vision')


@register_model
class CogVLM2VideoLoader(ModelLoader):
    """CogVLM2-Video: remote-code ``CogVLMVideoForCausalLM`` (absent from transformers 5.5), loaded
    via ``AutoModelForCausalLM`` + trust_remote_code."""

    model_type = 'cogvlm2_video'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['CogVLMVideoForCausalLM']
    template = 'cogvlm2_video'
    requires = ['decord', 'pytorchvideo', 'transformers>=4.42']
    tags = ['video']
    is_multimodal = True
    models = [('ZhipuAI/cogvlm2-video-llama3-chat', 'zai-org/cogvlm2-video-llama3-chat')]

    @property
    def model_arch(self) -> ModelArch:
        # No aligner partition declared.
        return ModelArch(language_model='model.layers', vision_tower='model.vision')


# ------------------------------- ChatGLM (remote-code) -------------------------------


class _ChatGLMLoader(ModelLoader):
    """Shared base for the remote-code ``ChatGLMModel`` checkpoints (glm-4-9b era).

    These checkpoints ship an old tokenizer whose ``_pad`` predates transformers' ``padding_side``
    argument, so passing ``padding_side=None`` raises ``TypeError``. The wrapper drops that key only
    when the underlying ``_pad`` cannot accept it; it patches the tokenizer *class* (where ``_pad``
    lives) and is idempotent via the ``_origin_pad`` marker.
    """

    model_cls = 'transformers:AutoModelForCausalLM'
    processor_cls = 'transformers:AutoTokenizer'
    trust_remote_code = True
    architectures = ['ChatGLMModel', 'ChatGLMForConditionalGeneration']

    @property
    def model_arch(self) -> ModelArch:
        # The head is `transformer.output_layer`, not `lm_head`.
        return ModelArch(language_model=['transformer.encoder'], lm_head='transformer.output_layer')

    def process_tokenizer(self, tokenizer):
        import inspect

        tokenizer_cls = type(tokenizer)
        if hasattr(tokenizer_cls, '_origin_pad'):
            return tokenizer
        tokenizer_cls._origin_pad = tokenizer_cls._pad
        parameters = inspect.signature(tokenizer_cls._origin_pad).parameters

        def _pad(self, *args, **kwargs):
            if 'padding_side' in kwargs and kwargs['padding_side'] is None and 'padding_side' not in parameters:
                kwargs.pop('padding_side')
            return tokenizer_cls._origin_pad(self, *args, **kwargs)

        tokenizer_cls._pad = _pad
        return tokenizer


@register_model
class ChatGLM4Loader(_ChatGLMLoader):
    """glm-4-9b (the pre-GLM-4-0414 remote-code line). Some checkpoints list the chat control tokens
    in ``tokenizer.special_tokens`` but never register them, so ``<|user|>`` tokenizes into several
    pieces -- detected and repaired by adding them."""

    model_type = 'chatglm4'
    template = 'chatglm4'
    requires = ['transformers>=4.42']
    models = [
        ('ZhipuAI/glm-4-9b-chat', 'zai-org/glm-4-9b-chat'),
        ('ZhipuAI/glm-4-9b', 'zai-org/glm-4-9b'),
        ('ZhipuAI/glm-4-9b-chat-1m', 'zai-org/glm-4-9b-chat-1m'),
        ('ZhipuAI/LongWriter-glm4-9b', 'zai-org/LongWriter-glm4-9b'),
    ]

    def process_tokenizer(self, tokenizer):
        tokenizer = super().process_tokenizer(tokenizer)
        if len(tokenizer.encode('<|user|>', add_special_tokens=False)) > 1:
            for key in tokenizer.special_tokens.keys():
                tokenizer.add_tokens(key)
        return tokenizer


@register_model
class ChatGLM4VLoader(_ChatGLMLoader):
    """glm-4v-9b / cogagent-9b: the vision half of the remote-code ``ChatGLMModel`` class, hence a
    declared ``architectures`` (a modality difference, not a template variant -- reverse-lookup
    returns chatglm4 and chatglm4v together and the caller disambiguates by id).

    ``build_processor`` sets ``image_size=1120``: the checkpoint's own preprocessor config omits it
    and the template relies on it. The ``glm-4v-9b`` checkpoints pin ``transformers<4.45`` and will
    fail the version check on 5.5; the id stays registered so id matching still resolves it.
    """

    model_type = 'chatglm4v'
    template = 'chatglm4v'
    requires = ['transformers>=4.42']
    tags = ['vision']
    is_multimodal = True
    models = [
        ('ZhipuAI/glm-4v-9b', 'zai-org/glm-4v-9b'),
        ('ZhipuAI/cogagent-9b-20241220', 'zai-org/cogagent-9b-20241220'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['transformer.encoder'],
            vision_tower=['transformer.vision'],
            lm_head='transformer.output_layer',
        )

    def build_processor(self, model_dir: str, config, **kwargs):
        processor = super().build_processor(model_dir, config, **kwargs)
        processor.init_kwargs['image_size'] = 1120
        return processor


@register_model
class Glm5_3Loader(GlmMoeDsaLoader):
    model_type = 'glm5_3'
    template = 'glm5_3'
    architectures = []  # template variant of glm_moe_dsa
    models = [('ZhipuAI/GLM-5.3', 'zai-org/GLM-5.3'), ('ZhipuAI/GLM-5.3-BF16', 'zai-org/GLM-5.3-BF16')]


@register_model
class Glm5NextLoader(ModelLoader):
    """GLM-5.3-Flash: GLM-4.5V vision tokens on a NoPE text tower (``Glm5NextForConditionalGeneration``)."""

    model_type = 'glm5_next'
    model_cls = 'transformers:Glm5NextForConditionalGeneration'
    architectures = ['Glm5NextForConditionalGeneration']
    template = 'glm5_next'
    requires = ['transformers>=5.16.0']
    tags = ['vision', 'video']
    is_multimodal = True
    models = [
        ('ZhipuAI/GLM-5.3-Flash', 'zai-org/GLM-5.3-Flash'),
        ('ZhipuAI/GLM-5.3-Flash-BF16', 'zai-org/GLM-5.3-Flash-BF16'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner=['model.visual.merger'],
            vision_tower=['model.visual'],
        )


class GlmLoopTextConfig(PretrainedConfig):
    """GLM-5.4 text tower config (``glm_loop_text``).

    Transformers ships no ``glm_loop`` implementation, so this local class registers with
    ``AutoConfig`` and exposes the fields mcore-bridge / ms-swift read. Defaults and validation
    mirror the reference checkpoint config (no SwiGLU clamp).
    """
    model_type = 'glm_loop_text'
    keys_to_ignore_at_inference = ['past_key_values']
    vocab_size: int = 154880
    hidden_size: int = 6144
    intermediate_size: int = 12288
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    qk_head_dim: int = 256
    v_head_dim: int = 256
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 2048
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    scoring_func: str = 'sigmoid'
    topk_method: str = 'noaux_tc'
    moe_router_dtype: str = 'float32'
    hidden_act: str = 'silu'
    max_position_embeddings: int = 202752
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-05
    attention_bias: bool = False
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = False
    mlp_layer_types: list[str] | None = None
    indexer_types: list[str] | None = None
    layer_types: list[str] | None = None
    first_k_dense_replace: int = 3
    index_topk: int = 2048
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_share_for_mtp_iteration: bool = True
    head_dim: int = 64
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    loop_swa_window: int = 128
    num_nextn_predict_layers: int = 1
    position_embedding_type: str = 'mrope-interleave'
    rope_interleave: bool = True
    indexer_rope_interleave: bool = True
    ignore_keys_at_rope_validation = {'mrope_section'}

    def __init__(self, **kwargs):
        num_layers = int(kwargs.get('num_hidden_layers', self.num_hidden_layers))
        if kwargs.get('mlp_layer_types') is None:
            first_dense = min(int(kwargs.get('first_k_dense_replace', self.first_k_dense_replace)), num_layers)
            kwargs['mlp_layer_types'] = ['dense'] * first_dense + ['sparse'] * (num_layers - first_dense)
        if kwargs.get('indexer_types') is None:
            schedule_keys = ('index_topk_pattern', 'index_topk_freq', 'index_skip_topk_offset')
            if not any(key in kwargs for key in schedule_keys):
                kwargs['indexer_types'] = ['full' if i < 3 or i % 4 == 2 else 'shared' for i in range(num_layers)]
            elif kwargs.get('index_topk_pattern') is not None:
                pattern = kwargs['index_topk_pattern']
                kwargs['indexer_types'] = ([{
                    'F': 'full',
                    'S': 'shared'
                }[c] for c in pattern] if isinstance(pattern, str) else list(pattern))
            else:
                freq = max(int(kwargs.get('index_topk_freq', 1) or 1), 1)
                offset = int(kwargs.get('index_skip_topk_offset', 2))
                kwargs['indexer_types'] = [
                    'full' if (max(i - offset + 1, 0) % freq) == 0 else 'shared' for i in range(num_layers)
                ]
        kwargs.setdefault('layer_types', ['indexed_attention'] * num_layers)
        kwargs.setdefault(
            'first_k_dense_replace',
            kwargs['mlp_layer_types'].index('sparse') if 'sparse' in kwargs['mlp_layer_types'] else num_layers)
        kwargs.setdefault('scoring_func', 'sigmoid')
        kwargs.setdefault('topk_method', 'noaux_tc')
        kwargs.setdefault('moe_router_dtype', 'float32')
        if kwargs.get('rope_parameters') is None:
            kwargs['rope_parameters'] = {
                'rope_type': 'default',
                'rope_theta': 8000000,
                'mrope_section': [8, 12, 12],
            }
        kwargs.setdefault('tie_word_embeddings', False)
        super().__init__(**kwargs)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim
        self.validate_architecture()

    def validate_architecture(self):
        if self.qk_rope_head_dim <= 0 or self.qk_rope_head_dim % 2:
            raise ValueError('GlmLoop requires a positive, even qk_rope_head_dim.')
        if self.q_lora_rank is None:
            raise ValueError('GlmLoop DSA attention requires q_lora_rank.')
        if min(self.loop_prelude_layers, self.loop_coda_layers) < 0 or self.loop_layers < 1 or self.loop_cycles < 2:
            raise ValueError('Loop regions require nonnegative lengths, at least one shared layer and two cycles.')
        if self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers != self.num_hidden_layers:
            raise ValueError('Loop regions must add up to num_hidden_layers (physical layers).')
        for name, choices in (('mlp_layer_types', {'dense', 'sparse'}), ('indexer_types', {'full', 'shared'})):
            values = getattr(self, name)
            if len(values) != self.num_hidden_layers or any(value not in choices for value in values):
                raise ValueError(f'{name} must contain one supported entry per physical layer.')
        if self.indexer_types[0] != 'full':
            raise ValueError('The first Loop attention layer requires a full indexer.')
        expected_mlp = (['dense'] * self.first_k_dense_replace + ['sparse'] *
                        (self.num_hidden_layers - self.first_k_dense_replace))
        if self.mlp_layer_types != expected_mlp:
            raise ValueError('GlmLoop requires a dense prefix followed by MoE layers.')
        if self.first_k_dense_replace > self.loop_prelude_layers:
            raise ValueError('The shared Loop region must follow the dense prefix.')
        if self.loop_swa_window <= 0:
            raise ValueError('Loop cycles require a positive loop_swa_window.')
        if self.n_group != 1 or self.topk_group != 1 or not self.norm_topk_prob:
            raise ValueError('GlmLoop requires a single expert group with normalized Top-K weights.')
        if self.position_embedding_type != 'mrope-interleave' or not (self.rope_interleave
                                                                      and self.indexer_rope_interleave):
            raise ValueError('GlmLoop requires interleaved MRoPE for attention and indexers.')
        rope_parameters = self.rope_parameters
        if (not isinstance(rope_parameters, dict) or rope_parameters.get('rope_type') != 'default'
                or rope_parameters.get('partial_rotary_factor', 1.0) != 1.0):
            raise ValueError('GlmLoop requires default RoPE over the full qk_rope_head_dim.')
        sections = rope_parameters.get('mrope_section')
        if (not isinstance(sections, (list, tuple)) or len(sections) != 3 or any(section <= 0 for section in sections)
                or sum(sections) * 2 != self.qk_rope_head_dim):
            raise ValueError('mrope_section must contain three positive sections totaling qk_rope_head_dim / 2.')


class GlmLoopVisionConfig(PretrainedConfig):
    """GLM-5.4 vision config (``glm_loop_vision``)."""
    model_type = 'glm_loop_vision'
    base_config_key = 'vision_config'
    depth: int = 24
    hidden_size: int = 1024
    hidden_act: str = 'silu'
    attention_bias: bool = True
    attention_dropout: float = 0.0
    num_heads: int = 16
    in_channels: int = 3
    image_size: int = 448
    patch_size: int = 14
    rms_norm_eps: float = 1e-05
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 6144
    intermediate_size: int = 4096
    initializer_range: float = 0.02
    rope_parameters: dict | None = None
    projection_intermediate_size: int = 10240
    swiglu_limit: float | None = None

    def __init__(self, **kwargs):
        # GLM-5.4 vision MLP/merger are ordinary SwiGLU: legacy clamp values do not enable clamping.
        kwargs.pop('swiglu_limit', None)
        kwargs.pop('model_type', None)
        kwargs.setdefault('rope_parameters', {'rope_type': 'axial', 'rope_theta': 10000.0})
        super().__init__(**kwargs)
        self.swiglu_limit = None


class GlmLoopConfig(PretrainedConfig):
    """Composite ``glm_loop`` config: nested text and vision configs."""
    model_type = 'glm_loop'
    sub_configs = {'text_config': GlmLoopTextConfig, 'vision_config': GlmLoopVisionConfig}
    keys_to_ignore_at_inference = ['past_key_values']
    tie_word_embeddings: bool = False
    image_token_id: int = 154854
    video_token_id: int = 154855
    image_start_token_id: int = 154830
    image_end_token_id: int = 154831
    video_start_token_id: int = 154832
    video_end_token_id: int = 154833

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        if isinstance(text_config, dict):
            text_config = GlmLoopTextConfig(**text_config)
        elif text_config is None:
            text_config = GlmLoopTextConfig()
        if isinstance(vision_config, dict):
            vision_config = GlmLoopVisionConfig(**vision_config)
        self.text_config = text_config
        self.vision_config = vision_config
        kwargs.setdefault('tie_word_embeddings', False)
        super().__init__(**kwargs)

    def __getattr__(self, name):
        # Delegate text-tower attributes to text_config so top-level readers agree.
        try:
            return super().__getattribute__(name)
        except AttributeError:
            text_config = super().__getattribute__('text_config')
            if hasattr(text_config, name):
                return getattr(text_config, name)
            raise


# Register at import: composite configs are pickled by reference into Ray workers.
AutoConfig.register('glm_loop_text', GlmLoopTextConfig, exist_ok=True)
AutoConfig.register('glm_loop_vision', GlmLoopVisionConfig, exist_ok=True)
AutoConfig.register('glm_loop', GlmLoopConfig, exist_ok=True)


class _GlmLoopMetaModel(torch.nn.Module):
    """Config carrier for weightless inspection/export until transformers ships GlmLoop."""

    _auto_class = None

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.generation_config = None

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise NotImplementedError(
            'GLM-5.4 (glm_loop) has no native transformers model class in this environment; use the '
            'Megatron backend for training and export. To merge a Megatron LoRA adapter into HF weights, '
            'run `swift export --to_hf true --mcore_adapter <adapter_dir>` instead of the HF merge path.')

    def forward(self, *args, **kwargs):
        raise NotImplementedError('GLM-5.4 (glm_loop) requires a native transformers implementation for forward.')


@register_model
class GlmLoopLoader(ModelLoader):
    """GLM-5.4 (``glm_loop``): looped DSA+MoE multimodal (vision + image/video) tower.

    Transformers has no ``glm_loop`` model class, so the local configs above register with
    ``AutoConfig`` on import and the model trains on the Megatron backend
    (``mcore_model_type='glm_loop'``). Use the BF16/FP32 release: the default MXFP8 checkpoint is
    rejected by mcore-bridge. Use ``--language_model_only true`` for the text-only fast path.
    """
    model_type = 'glm_loop'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['GlmLoopForConditionalGeneration']
    template = 'glm5_4'
    mcore_model_type = 'glm_loop'
    is_moe = True
    is_multimodal = True
    tags = ['vision', 'video']
    models = [
        ('ZhipuAI/GLM-5.4', 'zai-org/GLM-5.4'),
        ('ZhipuAI/GLM-5.4-BF16', 'zai-org/GLM-5.4-BF16'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner=['model.visual.merger'],
            vision_tower=['model.visual'],
        )

    @classmethod
    def resolve_model_cls(cls, config=None) -> type:
        import transformers

        if getattr(transformers, 'GlmLoopForConditionalGeneration', None) is not None:
            return super().resolve_model_cls(config)
        return _GlmLoopMetaModel
