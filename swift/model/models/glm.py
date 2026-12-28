# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
import transformers
from packaging import version
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.auto.tokenization_auto import get_tokenizer_config
from typing import Any, Dict, Optional, Type

from swift.template import TemplateType
from swift.utils import Processor, get_device_count, get_dist_setting, get_logger, safe_snapshot_download
from ..constant import LLMModelType, MLLMModelType
from ..model_arch import ModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..patcher import patch_get_input_embeddings, patch_output_to_input_device
from ..register import ModelLoader, register_model

logger = get_logger()


def remove_property(tokenizer_cls: Type[PreTrainedTokenizerBase], tokenizer_config: Dict[str, Any]) -> None:
    for k, v in tokenizer_cls.__dict__.items():
        if k.endswith('_token') and isinstance(v, property) and k in tokenizer_config:
            setattr(tokenizer_cls, k, tokenizer_config[k])


def _patch_tokenizer(tokenizer):
    tokenizer_cls = tokenizer.__class__
    if hasattr(tokenizer_cls, '_origin_pad'):
        return
    tokenizer_cls._origin_pad = tokenizer_cls._pad
    parameters = inspect.signature(tokenizer_cls._origin_pad).parameters

    def _pad(self, *args, **kwargs):
        if 'padding_side' in kwargs and kwargs['padding_side'] is None and 'padding_side' not in parameters:
            kwargs.pop('padding_side')
        return tokenizer_cls._origin_pad(self, *args, **kwargs)

    tokenizer_cls._pad = _pad


class ChatGLMLoader(ModelLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        if model_kwargs.get('quantization_config') is not None:
            model_kwargs['quantization_config'].llm_int8_skip_modules = ['output_layer']
        model = super().get_model(model_dir, config, processor, model_kwargs)
        from torch.nn import CrossEntropyLoss
        __old_forward = CrossEntropyLoss.forward

        def cross_entropy_forward(self, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            target = target.to(device=inputs.device)
            return __old_forward(self, inputs, target)

        CrossEntropyLoss.forward = cross_entropy_forward
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        # fix transformers>=4.34 bug
        if version.parse(transformers.__version__) >= version.parse('4.34'):
            tokenizer_config = get_tokenizer_config(model_dir)
            class_ref = tokenizer_config['auto_map']['AutoTokenizer'][0]
            tokenizer_cls: Type[PreTrainedTokenizerBase] = get_class_from_dynamic_module(class_ref, model_dir)
            tokenizer_cls._auto_class = 'AutoTokenizer'
            remove_property(tokenizer_cls, tokenizer_config)
            tokenizer = tokenizer_cls.from_pretrained(model_dir, trust_remote_code=True)
        else:
            tokenizer = super().get_processor(model_dir, config)
        _patch_tokenizer(tokenizer)
        return tokenizer


register_model(
    ModelMeta(
        LLMModelType.chatglm2, [
            ModelGroup([
                Model('ZhipuAI/chatglm2-6b', 'zai-org/chatglm2-6b'),
                Model('ZhipuAI/chatglm2-6b-32k', 'zai-org/chatglm2-6b-32k')
            ],
                       requires=['transformers<4.42']),
            ModelGroup(
                [Model('ZhipuAI/codegeex2-6b', 'zai-org/codegeex2-6b')],
                requires=['transformers<4.34'],
                tags=['coding'],
            ),
        ],
        ChatGLMLoader,
        template=TemplateType.chatglm2,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm))

register_model(
    ModelMeta(
        LLMModelType.chatglm3, [
            ModelGroup([
                Model('ZhipuAI/chatglm3-6b', 'zai-org/chatglm3-6b'),
                Model('ZhipuAI/chatglm3-6b-base', 'zai-org/chatglm3-6b-base'),
                Model('ZhipuAI/chatglm3-6b-32k', 'zai-org/chatglm3-6b-32k'),
                Model('ZhipuAI/chatglm3-6b-128k', 'zai-org/chatglm3-6b-128k'),
            ])
        ],
        ChatGLMLoader,
        template=TemplateType.chatglm4,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.chatglm))


class ChatGLM4Loader(ChatGLMLoader):

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        tokenizer = super().get_processor(model_dir, config)
        if len(tokenizer.encode('<|user|>', add_special_tokens=False)) > 1:
            for k in tokenizer.special_tokens.keys():
                tokenizer.add_tokens(k)
        return tokenizer


register_model(
    ModelMeta(
        LLMModelType.chatglm4,
        [
            ModelGroup([
                Model('ZhipuAI/glm-4-9b-chat', 'zai-org/glm-4-9b-chat'),
                Model('ZhipuAI/glm-4-9b', 'zai-org/glm-4-9b'),
                Model('ZhipuAI/glm-4-9b-chat-1m', 'zai-org/glm-4-9b-chat-1m'),
            ]),
            ModelGroup([
                Model('ZhipuAI/LongWriter-glm4-9b', 'zai-org/LongWriter-glm4-9b'),
            ])
        ],
        ChatGLM4Loader,
        template=TemplateType.chatglm4,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm,
        requires=['transformers>=4.42'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm4,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4-9B-0414', 'zai-org/GLM-4-9B-0414'),
                Model('ZhipuAI/GLM-4-32B-0414', 'zai-org/GLM-4-32B-0414'),
                Model('ZhipuAI/GLM-4-32B-Base-0414', 'zai-org/GLM-4-32B-Base-0414'),
                Model('ZhipuAI/GLM-Z1-9B-0414', 'zai-org/GLM-Z1-9B-0414'),
                Model('ZhipuAI/GLM-Z1-32B-0414', 'zai-org/GLM-Z1-32B-0414'),
            ], TemplateType.glm4),
            ModelGroup([
                Model('ZhipuAI/GLM-Z1-Rumination-32B-0414', 'zai-org/GLM-Z1-Rumination-32B-0414'),
            ], TemplateType.glm4_z1_rumination)
        ],
        requires=['transformers>=4.51'],
        architectures=['Glm4ForCausalLM'],
    ))

register_model(
    ModelMeta(
        LLMModelType.codegeex4,
        [ModelGroup([
            Model('ZhipuAI/codegeex4-all-9b', 'zai-org/codegeex4-all-9b'),
        ])],
        ChatGLM4Loader,
        template=TemplateType.codegeex4,
        requires=['transformers<4.42'],
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm,
        tags=['coding'],
    ))


class ChatGLM4vLoader(ChatGLMLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, *args, **kwargs)
        # fix device_map 4
        n_gpu = get_device_count()
        local_world_size = get_dist_setting()[3]
        if n_gpu // local_world_size >= 4:
            for layer in model.transformer.vision.transformer.layers:
                patch_output_to_input_device(layer.mlp)
                patch_output_to_input_device(layer.post_attention_layernorm)
            device = next(model.transformer.vision.linear_proj.parameters()).device
            model.transformer.vision.boi.data = model.transformer.vision.boi.to(device)
            model.transformer.vision.eoi.data = model.transformer.vision.eoi.to(device)
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        processor = super().get_processor(model_dir, config)
        processor.init_kwargs['image_size'] = 1120
        return processor


register_model(
    ModelMeta(
        MLLMModelType.chatglm4v,
        [
            ModelGroup(
                [
                    Model('ZhipuAI/glm-4v-9b', 'zai-org/glm-4v-9b'),
                ],
                requires=['transformers>=4.42,<4.45'],
            ),
            ModelGroup(
                [
                    Model('ZhipuAI/cogagent-9b-20241220', 'zai-org/cogagent-9b-20241220'),
                ],
                requires=['transformers>=4.42'],
            )
        ],
        ChatGLM4vLoader,
        template=TemplateType.chatglm4v,
        architectures=['ChatGLMModel', 'ChatGLMForConditionalGeneration'],
        model_arch=ModelArch.chatglm4v,
    ))


class GLM4vLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Glm4vForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Glm4vForConditionalGeneration
        model = super().get_model(model_dir, *args, **kwargs)
        if hasattr(model, 'visual'):
            patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm4v,
        [
            ModelGroup(
                [
                    Model('ZhipuAI/GLM-4.1V-9B-Base', 'zai-org/GLM-4.1V-9B-Base'),
                    Model('ZhipuAI/GLM-4.1V-9B-Thinking', 'zai-org/GLM-4.1V-9B-Thinking'),
                    Model('ZhipuAI/AutoGLM-Phone-9B', 'zai-org/AutoGLM-Phone-9B')
                ],
                template=TemplateType.glm4v,
                requires=['transformers>=4.53'],
            ),
            ModelGroup(
                [
                    Model('ZhipuAI/Glyph', 'zai-org/Glyph'),
                ],
                template=TemplateType.glm4_5v,
                requires=['transformers>=4.57'],
            ),
            ModelGroup(
                [
                    Model('ZhipuAI/GLM-4.6V-Flash', 'zai-org/GLM-4.6V-Flash'),
                ],
                template=TemplateType.glm4_5v,
                requires=['transformers>=5.0.0.dev'],
            ),
        ],
        GLM4vLoader,
        model_arch=ModelArch.glm4v,
        architectures=['Glm4vForConditionalGeneration'],
    ))


class CogVLMLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        logger.warning('CogAgent with FusedLayerNorm will cause an training loss of NAN, '
                       'to avoid this, please uninstall apex.')
        logger.info('Please ignore the unimported warning.')
        return super().get_model(model_dir, *args, **kwargs)

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        tokenizer_dir = safe_snapshot_download('AI-ModelScope/vicuna-7b-v1.5', download_model=False, check_local=True)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
        return tokenizer


register_model(
    ModelMeta(
        MLLMModelType.cogvlm, [
            ModelGroup([
                Model('ZhipuAI/cogvlm-chat', 'zai-org/cogvlm-chat-hf'),
            ]),
        ],
        CogVLMLoader,
        template=TemplateType.cogvlm,
        architectures=['CogVLMForCausalLM'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.cogvlm))

register_model(
    ModelMeta(
        MLLMModelType.cogagent_chat, [
            ModelGroup([
                Model('ZhipuAI/cogagent-chat', 'zai-org/cogagent-chat-hf'),
            ]),
        ],
        CogVLMLoader,
        template=TemplateType.cogagent_chat,
        architectures=['CogAgentForCausalLM'],
        requires=['transformers<4.42', 'timm'],
        model_arch=ModelArch.cogvlm))

register_model(
    ModelMeta(
        MLLMModelType.cogagent_vqa, [ModelGroup([
            Model('ZhipuAI/cogagent-vqa', 'zai-org/cogagent-vqa-hf'),
        ])],
        CogVLMLoader,
        template=TemplateType.cogagent_vqa,
        architectures=['CogAgentForCausalLM'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.cogvlm))


class CogVLM2Loader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, *args, **kwargs)
        # fix device map 4
        for layer in model.model.vision.transformer.layers:
            patch_output_to_input_device(layer.mlp)
            patch_output_to_input_device(layer.post_attention_layernorm)

        device = next(model.model.vision.linear_proj.parameters()).device
        model.model.vision.boi.data = model.model.vision.boi.to(device)
        model.model.vision.eoi.data = model.model.vision.eoi.to(device)
        return model


register_model(
    ModelMeta(
        MLLMModelType.cogvlm2, [
            ModelGroup([
                Model('ZhipuAI/cogvlm2-llama3-chat-19B', 'zai-org/cogvlm2-llama3-chat-19B'),
                Model('ZhipuAI/cogvlm2-llama3-chinese-chat-19B', 'zai-org/cogvlm2-llama3-chinese-chat-19B'),
            ]),
        ],
        CogVLM2Loader,
        template=TemplateType.cogvlm2,
        architectures=['CogVLMForCausalLM'],
        requires=['transformers<4.42'],
        model_arch=ModelArch.cogvlm))

register_model(
    ModelMeta(
        MLLMModelType.cogvlm2_video,
        [
            ModelGroup([
                Model('ZhipuAI/cogvlm2-video-llama3-chat', 'zai-org/cogvlm2-video-llama3-chat'),
            ]),
        ],
        CogVLM2Loader,
        template=TemplateType.cogvlm2_video,
        architectures=['CogVLMVideoForCausalLM'],
        requires=['decord', 'pytorchvideo', 'transformers>=4.42'],
        model_arch=ModelArch.cogvlm,
        tags=['video'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm_edge,
        [
            ModelGroup([
                Model('ZhipuAI/glm-edge-1.5b-chat', 'zai-org/glm-edge-1.5b-chat'),
                Model('ZhipuAI/glm-edge-4b-chat', 'zai-org/glm-edge-4b-chat'),
            ]),
        ],
        template=TemplateType.chatglm4,
        architectures=['GlmForCausalLM'],
        requires=['transformers>=4.46'],
    ))


class GLMEdgeVLoader(ModelLoader):

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        from transformers import AutoImageProcessor
        self.auto_tokenizer_cls = AutoImageProcessor
        return super().get_processor(model_dir, config)


register_model(
    ModelMeta(
        MLLMModelType.glm_edge_v,
        [
            ModelGroup([
                Model('ZhipuAI/glm-edge-v-2b', 'zai-org/glm-edge-v-2b'),
                Model('ZhipuAI/glm-edge-4b-chat', 'zai-org/glm-edge-4b-chat'),
            ]),
        ],
        GLMEdgeVLoader,
        template=TemplateType.glm_edge_v,
        architectures=['GlmForCausalLM'],
        requires=['transformers>=4.46'],
        model_arch=ModelArch.glm_edge_v,
        tags=['vision'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm4_moe,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4.5-Air-Base', 'zai-org/GLM-4.5-Air-Base'),
                Model('ZhipuAI/GLM-4.5-Air', 'zai-org/GLM-4.5-Air'),
                Model('ZhipuAI/GLM-4.5-Air-FP8', 'zai-org/GLM-4.5-Air-FP8'),
                Model('ZhipuAI/GLM-4.5-Base', 'zai-org/GLM-4.5-Base'),
                Model('ZhipuAI/GLM-4.5', 'zai-org/GLM-4.5'),
                Model('ZhipuAI/GLM-4.5-FP8', 'zai-org/GLM-4.5-FP8'),
            ], TemplateType.glm4_5),
            ModelGroup([
                Model('ZhipuAI/GLM-4.6', 'zai-org/GLM-4.6'),
                Model('ZhipuAI/GLM-4.6-FP8', 'zai-org/GLM-4.6-FP8'),
            ], TemplateType.glm4_5),
            ModelGroup([
                Model('ZhipuAI/GLM-4.7', 'zai-org/GLM-4.7'),
                Model('ZhipuAI/GLM-4.7-FP8', 'zai-org/GLM-4.7-FP8'),
            ], TemplateType.glm4_7),
        ],
        requires=['transformers>=4.54'],
        architectures=['Glm4MoeForCausalLM'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm4_moe_lite,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4.7-Flash', 'zai-org/GLM-4.7-Flash'),
            ], TemplateType.glm4_7),
        ],
        requires=['transformers>=5.0.0.dev'],
        architectures=['Glm4MoeLiteForCausalLM'],
    ))


class Glm4vMoeLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Glm4vMoeForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Glm4vMoeForConditionalGeneration
        model = super().get_model(model_dir, *args, **kwargs)
        patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm4v_moe,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-4.5V', 'zai-org/GLM-4.5V'),
                Model('ZhipuAI/GLM-4.5V-FP8', 'zai-org/GLM-4.5V-FP8'),
            ]),
            ModelGroup([
                Model('ZhipuAI/GLM-4.6V', 'zai-org/GLM-4.6V'),
                Model('ZhipuAI/GLM-4.6V-FP8', 'zai-org/GLM-4.6V-FP8'),
            ],
                       requires=['transformers>=5.0.0.dev']),
        ],
        Glm4vMoeLoader,
        template=TemplateType.glm4_5v,
        model_arch=ModelArch.glm4v,
        architectures=['Glm4vMoeForConditionalGeneration'],
        requires=['transformers>=4.56'],
    ))


class GLMOCRLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import AutoModelForImageTextToText
        self.auto_model_cls = self.auto_model_cls or AutoModelForImageTextToText
        model = super().get_model(model_dir, *args, **kwargs)
        if hasattr(model, 'visual'):
            patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm_ocr,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-OCR', 'zai-org/GLM-OCR'),
            ]),
        ],
        GLMOCRLoader,
        template=TemplateType.glm_ocr,
        model_arch=ModelArch.glm4v,
        architectures=['GlmOcrForConditionalGeneration'],
        requires=['transformers>=5.0.1dev0'],
    ))

register_model(
    ModelMeta(
        LLMModelType.glm_moe_dsa,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-5', 'zai-org/GLM-5'),
            ], template=TemplateType.glm4_7),
            ModelGroup([
                Model('ZhipuAI/GLM-5.1', 'zai-org/GLM-5.1'),
                Model('ZhipuAI/GLM-5.1-FP8', 'ZhipuAI/GLM-5.1-FP8'),
            ],
                       template=TemplateType.glm5_1),
            ModelGroup([
                Model('ZhipuAI/GLM-5.2', 'ZhipuAI/GLM-5.2'),
                Model('ZhipuAI/GLM-5.2-FP8', 'ZhipuAI/GLM-5.2-FP8'),
            ],
                       template=TemplateType.glm5_2),
            ModelGroup([
                Model('ZhipuAI/GLM-5.3', 'zai-org/GLM-5.3'),
                Model('ZhipuAI/GLM-5.3-BF16', 'zai-org/GLM-5.3-BF16'),
            ],
                       template=TemplateType.glm5_3),
        ],
        architectures=['GlmMoeDsaForCausalLM'],
        requires=['transformers>=5.2.0'],
    ))


class Glm5NextLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Glm5NextForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Glm5NextForConditionalGeneration
        model = super().get_model(model_dir, *args, **kwargs)
        if hasattr(model, 'visual'):
            patch_get_input_embeddings(model.visual, 'patch_embed')
        return model


register_model(
    ModelMeta(
        MLLMModelType.glm5_next,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-5.3-Flash', 'zai-org/GLM-5.3-Flash'),
                Model('ZhipuAI/GLM-5.3-Flash-BF16', 'zai-org/GLM-5.3-Flash-BF16'),
            ]),
        ],
        Glm5NextLoader,
        template=TemplateType.glm5_next,
        model_arch=ModelArch.glm4v,
        architectures=['Glm5NextForConditionalGeneration'],
        requires=['transformers>=5.16.0'],
        tags=['vision', 'video'],
    ))


# ------------------------------- GLM-5.4 (glm_loop) -------------------------------
# Transformers ships no `glm_loop` implementation; these local config classes register with
# AutoConfig on import so `megatron sft` can read the composite checkpoint config. Keep them in
# sync with swift/dev/model/loader/glm.py (v4 and v5 trees are maintained separately).
class GlmLoopTextConfig(PretrainedConfig):
    """GLM-5.4 text tower config (``glm_loop_text``)."""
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
    rope_parameters: Optional[dict] = None
    projection_intermediate_size: int = 10240
    swiglu_limit: Optional[float] = None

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
        try:
            return super().__getattribute__(name)
        except AttributeError:
            text_config = super().__getattribute__('text_config')
            if hasattr(text_config, name):
                return getattr(text_config, name)
            raise


AutoConfig.register('glm_loop_text', GlmLoopTextConfig, exist_ok=True)
AutoConfig.register('glm_loop_vision', GlmLoopVisionConfig, exist_ok=True)
AutoConfig.register('glm_loop', GlmLoopConfig, exist_ok=True)


class _GlmLoopMetaModel(torch.nn.Module):
    """Config carrier for Megatron export: transformers ships no GlmLoop model class."""

    _auto_class = None

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.generation_config = None


class GlmLoopLoader(ModelLoader):
    """GLM-5.4 (``glm_loop``): trains the multimodal (image/video + text) tower on the Megatron backend.

    The BF16/FP32 checkpoint is supported; the default MXFP8 checkpoint is rejected by mcore-bridge.
    """

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        if self.return_dummy_model:
            return _GlmLoopMetaModel(config)
        raise NotImplementedError(
            'GLM-5.4 (glm_loop) has no native transformers model class in this environment; use the '
            'Megatron backend for training and export. To merge a Megatron LoRA adapter into HF weights, '
            'run `swift export --to_hf true --mcore_adapter <adapter_dir>` instead of the HF merge path.')


register_model(
    ModelMeta(
        LLMModelType.glm_loop,
        [
            ModelGroup([
                Model('ZhipuAI/GLM-5.4', 'zai-org/GLM-5.4'),
                Model('ZhipuAI/GLM-5.4-BF16', 'zai-org/GLM-5.4-BF16'),
            ]),
        ],
        GlmLoopLoader,
        template=TemplateType.glm5_4,
        mcore_model_type='glm_loop',
        architectures=['GlmLoopForConditionalGeneration'],
        model_arch=ModelArch.glm4v,
        is_multimodal=True,
        tags=['vision', 'video'],
    ))
