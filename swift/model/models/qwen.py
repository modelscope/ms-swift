# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.metadata
import importlib.util
import inspect
import os
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from packaging import version
from PIL import Image
from threading import RLock
from torch import nn
from transformers import (AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig, PretrainedConfig, PreTrainedModel,
                          PreTrainedTokenizerBase)
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.auto.tokenization_auto import get_tokenizer_config
from transformers.utils.versions import require_version
from types import MethodType
from typing import Dict, Optional, Tuple, Type, Union

from swift.sequence_parallel import sequence_parallel
from swift.template import TemplateType
from swift.utils import (Processor, get_cu_seqlens_from_position_ids, get_device_count, get_dist_setting, get_env_args,
                         get_logger, get_nested_submodule, is_deepspeed_enabled, is_dist, safe_snapshot_download,
                         to_device)
from ..constant import LLMModelType, MLLMModelType, RMModelType
from ..model_arch import ModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..patcher import patch_fixed_device, patch_get_input_embeddings, patch_module_forward, patch_output_clone
from ..register import ModelLoader, RewardModelLoader, register_model
from ..utils import AttnImpl, use_submodel_func

logger = get_logger()
dtype_mapping = {torch.float16: 'fp16', torch.bfloat16: 'bf16', torch.float32: 'fp32'}

causal_conv1d = None
chunk_gated_delta_rule = None
_QWEN4_EXP_PLE_INPUT_IDS = ContextVar('qwen4_exp_ple_input_ids', default=None)

_QWEN3_5_TEXT_PACKING_KWARGS = (
    'cu_seq_lens_q',
    'cu_seq_lens_k',
    'max_length_q',
    'max_length_k',
)


def _try_import_flash_linear_attention_kernels() -> None:
    global causal_conv1d, chunk_gated_delta_rule
    if causal_conv1d is None:
        try:
            try:
                from fla.modules.causal_conv1d import causal_conv1d as _causal_conv1d
            except ImportError:
                from fla.modules.convolution import causal_conv1d as _causal_conv1d
            causal_conv1d = _causal_conv1d
        except Exception:
            pass
    if chunk_gated_delta_rule is None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _chunk_gated_delta_rule
            chunk_gated_delta_rule = _chunk_gated_delta_rule
        except Exception:
            pass


try:
    from transformers.utils.import_utils import is_flash_linear_attention_available

    if is_flash_linear_attention_available():
        _try_import_flash_linear_attention_kernels()
except Exception:
    pass


class QwenLoader(ModelLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        if self.torch_dtype is not None:
            k_true = dtype_mapping[self.torch_dtype]
            for k in dtype_mapping.values():
                setattr(config, k, k == k_true)

        quantization_config = model_kwargs.get('quantization_config')
        if not isinstance(quantization_config, BitsAndBytesConfig):
            # not bnb quant
            config.torch_dtype = None
        model = super().get_model(model_dir, config, processor, model_kwargs)
        try:
            # fix mp+ddp bug
            model.transformer.registered_causal_mask = model.transformer.registered_causal_mask.cuda()
            logger.info('registered_causal_mask to cuda')
        except AttributeError:
            pass
        return model

    def _update_attn_impl(self, config):
        use_flash_attn = AttnImpl.to_use_flash_attn(self.attn_impl, 'auto')
        config.use_flash_attn = use_flash_attn

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        tokenizer = super().get_processor(model_dir, config)
        if tokenizer.eos_token_id is None:
            tokenizer.eos_token_id = tokenizer.eod_id
        return tokenizer


register_model(
    ModelMeta(
        LLMModelType.qwen,
        [
            # qwen
            ModelGroup([
                # chat
                Model('Qwen/Qwen-1_8B-Chat', 'Qwen/Qwen-1_8B-Chat'),
                Model('Qwen/Qwen-7B-Chat', 'Qwen/Qwen-7B-Chat'),
                Model('Qwen/Qwen-14B-Chat', 'Qwen/Qwen-14B-Chat'),
                Model('Qwen/Qwen-72B-Chat', 'Qwen/Qwen-72B-Chat'),
                # base
                Model('Qwen/Qwen-1_8B', 'Qwen/Qwen-1_8B'),
                Model('Qwen/Qwen-7B', 'Qwen/Qwen-7B'),
                Model('Qwen/Qwen-14B', 'Qwen/Qwen-14B'),
                Model('Qwen/Qwen-72B', 'Qwen/Qwen-72B'),
                # gptq-int4
                Model('Qwen/Qwen-1_8B-Chat-Int4', 'Qwen/Qwen-1_8B-Chat-Int4'),
                Model('Qwen/Qwen-7B-Chat-Int4', 'Qwen/Qwen-7B-Chat-Int4'),
                Model('Qwen/Qwen-14B-Chat-Int4', 'Qwen/Qwen-14B-Chat-Int4'),
                Model('Qwen/Qwen-72B-Chat-Int4', 'Qwen/Qwen-72B-Chat-Int4'),
                # gptq-int8
                Model('Qwen/Qwen-1_8B-Chat-Int8', 'Qwen/Qwen-1_8B-Chat-Int8'),
                Model('Qwen/Qwen-7B-Chat-Int8', 'Qwen/Qwen-7B-Chat-Int8'),
                Model('Qwen/Qwen-14B-Chat-Int8', 'Qwen/Qwen-14B-Chat-Int8'),
                Model('Qwen/Qwen-72B-Chat-Int8', 'Qwen/Qwen-72B-Chat-Int8'),
            ]),
            # tongyi-finance
            ModelGroup([
                Model('TongyiFinance/Tongyi-Finance-14B-Chat', 'jxy/Tongyi-Finance-14B-Chat'),
                Model('TongyiFinance/Tongyi-Finance-14B'),
                Model('TongyiFinance/Tongyi-Finance-14B-Chat-Int4', 'jxy/Tongyi-Finance-14B-Chat-Int4'),
            ],
                       tags=['financial']),
        ],
        QwenLoader,
        architectures=['QWenLMHeadModel'],
        template=TemplateType.qwen,
        model_arch=ModelArch.qwen))

register_model(
    ModelMeta(
        LLMModelType.modelscope_agent,
        [ModelGroup([
            Model('iic/ModelScope-Agent-7B'),
            Model('iic/ModelScope-Agent-14B'),
        ])],
        QwenLoader,
        template=TemplateType.modelscope_agent,
        architectures=['QWenLMHeadModel'],
        model_arch=ModelArch.qwen))


def _qwen_vl_audio_decode(self, *args, skip_special_tokens=False, **kwargs) -> str:
    if skip_special_tokens:
        token_ids = kwargs['token_ids']
        while len(token_ids) > 0 and token_ids[-1] in {151645, 151643}:
            token_ids.pop()
        return self._old_decode(*args, skip_special_tokens=False, **kwargs)
    else:
        return self._old_decode(*args, skip_special_tokens=False, **kwargs)


def fix_qwen_inplace_bug(model) -> None:
    # qwen-vl, qwen-audio
    first_drop = model.transformer.drop
    if first_drop.p == 0.:
        # fix in-place operation bug
        patch_output_clone(first_drop)


class QwenAudioLoader(QwenLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, *args, **kwargs)
        fix_qwen_inplace_bug(model)
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        tokenizer_config = get_tokenizer_config(model_dir)
        class_ref = tokenizer_config['auto_map']['AutoTokenizer'][0]
        tokenizer_cls: Type[PreTrainedTokenizerBase] = get_class_from_dynamic_module(class_ref, model_dir)
        tokenizer_cls._auto_class = 'AutoTokenizer'
        tokenizer_cls.AUDIO_ST = ()  # fix no attr `self.AUDIO_ST` bug
        if not hasattr(tokenizer_cls, '_old_decode'):
            tokenizer_cls._old_decode = tokenizer_cls._decode
            tokenizer_cls._decode = _qwen_vl_audio_decode
        self.auto_tokenizer_cls = tokenizer_cls
        return super().get_processor(model_dir, config)


register_model(
    ModelMeta(
        MLLMModelType.qwen_audio, [
            ModelGroup([
                Model('Qwen/Qwen-Audio-Chat', 'Qwen/Qwen-Audio-Chat'),
                Model('Qwen/Qwen-Audio', 'Qwen/Qwen-Audio'),
            ])
        ],
        QwenAudioLoader,
        template=TemplateType.qwen_audio,
        model_arch=ModelArch.qwen_audio,
        architectures=['QWenLMHeadModel'],
        additional_saved_files=['mel_filters.npz'],
        tags=['audio']))


def _qwen_vl_visual_block_forward(
    self,
    q_x: torch.Tensor,
    k_x: Optional[torch.Tensor] = None,
    v_x: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
):
    k_x = self.ln_1_kv(k_x) if hasattr(self, 'ln_1_kv') and k_x is not None else None
    v_x = self.ln_1_kv(v_x) if hasattr(self, 'ln_1_kv') and v_x is not None else None

    x = q_x + self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask)
    z = self.mlp(self.ln_2(x))
    x = x.to(z.device) + z  # FIX
    return x


class QwenVLLoader(QwenLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        if (model_kwargs.get('quantization_config') is not None
                and isinstance(model_kwargs['quantization_config'], BitsAndBytesConfig)):
            # https://github.com/pytorch/pytorch/issues/58969
            model_kwargs['quantization_config'].llm_int8_skip_modules = ['lm_head', 'attn_pool.attn']
            _TransformerBlock = get_class_from_dynamic_module('visual.TransformerBlock', model_dir)

            def _get_cast_dtype(self) -> torch.dtype:
                return self.resblocks[0].ln_1.weight.dtype

            _TransformerBlock.__old_get_cast_dtype = _TransformerBlock.get_cast_dtype
            _TransformerBlock.get_cast_dtype = _get_cast_dtype
        # fix device_map is 4
        n_gpu = get_device_count()
        local_world_size = get_dist_setting()[3]
        if n_gpu // local_world_size >= 4:
            visual_block_cls = get_class_from_dynamic_module('visual.VisualAttentionBlock', model_dir)
            visual_block_cls.__old_forward = visual_block_cls.forward
            visual_block_cls.forward = _qwen_vl_visual_block_forward
        model = super().get_model(model_dir, config, processor, model_kwargs)
        device_type = next(model.parameters()).device.type
        fix_qwen_inplace_bug(model)
        # fix device_map is 4
        if n_gpu // local_world_size >= 4:
            model.transformer.visual.proj.data = model.transformer.visual.proj.to(
                model.transformer.visual.ln_post.bias.device)
        # fix images cuda:1 bug
        patch_fixed_device(model.transformer.visual, f'{device_type}:0')
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        tokenizer_config = get_tokenizer_config(model_dir)
        class_ref = tokenizer_config['auto_map']['AutoTokenizer'][0]
        tokenizer_cls: Type[PreTrainedTokenizerBase] = get_class_from_dynamic_module(class_ref, model_dir)
        tokenizer_cls._auto_class = 'AutoTokenizer'
        tokenizer_cls.IMAGE_ST = ()  # fix no attr `self.IMAGE_ST` bug
        if not hasattr(tokenizer_cls, '_old_decode'):
            tokenizer_cls._old_decode = tokenizer_cls._decode
            tokenizer_cls._decode = _qwen_vl_audio_decode
        self.auto_tokenizer_cls = tokenizer_cls
        return super().get_processor(model_dir, config)


register_model(
    ModelMeta(
        MLLMModelType.qwen_vl, [
            ModelGroup([
                Model('Qwen/Qwen-VL-Chat', 'Qwen/Qwen-VL-Chat'),
                Model('Qwen/Qwen-VL', 'Qwen/Qwen-VL'),
                Model('Qwen/Qwen-VL-Chat-Int4', 'Qwen/Qwen-VL-Chat-Int4'),
            ])
        ],
        QwenVLLoader,
        template=TemplateType.qwen_vl,
        model_arch=ModelArch.qwen_vl,
        architectures=['QWenLMHeadModel'],
        additional_saved_files=['SimSun.ttf'],
        tags=['vision']))

register_model(
    ModelMeta(
        LLMModelType.qwen2,
        [
            # qwen1.5
            ModelGroup(
                [
                    # chat
                    Model('Qwen/Qwen1.5-0.5B-Chat', 'Qwen/Qwen1.5-0.5B-Chat'),
                    Model('Qwen/Qwen1.5-1.8B-Chat', 'Qwen/Qwen1.5-1.8B-Chat'),
                    Model('Qwen/Qwen1.5-4B-Chat', 'Qwen/Qwen1.5-4B-Chat'),
                    Model('Qwen/Qwen1.5-7B-Chat', 'Qwen/Qwen1.5-7B-Chat'),
                    Model('Qwen/Qwen1.5-14B-Chat', 'Qwen/Qwen1.5-14B-Chat'),
                    Model('Qwen/Qwen1.5-32B-Chat', 'Qwen/Qwen1.5-32B-Chat'),
                    Model('Qwen/Qwen1.5-72B-Chat', 'Qwen/Qwen1.5-72B-Chat'),
                    Model('Qwen/Qwen1.5-110B-Chat', 'Qwen/Qwen1.5-110B-Chat'),
                    # base
                    Model('Qwen/Qwen1.5-0.5B', 'Qwen/Qwen1.5-0.5B'),
                    Model('Qwen/Qwen1.5-1.8B', 'Qwen/Qwen1.5-1.8B'),
                    Model('Qwen/Qwen1.5-4B', 'Qwen/Qwen1.5-4B'),
                    Model('Qwen/Qwen1.5-7B', 'Qwen/Qwen1.5-7B'),
                    Model('Qwen/Qwen1.5-14B', 'Qwen/Qwen1.5-14B'),
                    Model('Qwen/Qwen1.5-32B', 'Qwen/Qwen1.5-32B'),
                    Model('Qwen/Qwen1.5-72B', 'Qwen/Qwen1.5-72B'),
                    Model('Qwen/Qwen1.5-110B', 'Qwen/Qwen1.5-110B'),
                    # gptq-int4
                    Model('Qwen/Qwen1.5-0.5B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-0.5B-Chat-GPTQ-Int4'),
                    Model('Qwen/Qwen1.5-1.8B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-1.8B-Chat-GPTQ-Int4'),
                    Model('Qwen/Qwen1.5-4B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-4B-Chat-GPTQ-Int4'),
                    Model('Qwen/Qwen1.5-7B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-7B-Chat-GPTQ-Int4'),
                    Model('Qwen/Qwen1.5-14B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-14B-Chat-GPTQ-Int4'),
                    Model('Qwen/Qwen1.5-32B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-32B-Chat-GPTQ-Int4'),
                    Model('Qwen/Qwen1.5-72B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-72B-Chat-GPTQ-Int4'),
                    Model('Qwen/Qwen1.5-110B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-110B-Chat-GPTQ-Int4'),
                    # gptq-int8
                    Model('Qwen/Qwen1.5-0.5B-Chat-GPTQ-Int8', 'Qwen/Qwen1.5-0.5B-Chat-GPTQ-Int8'),
                    Model('Qwen/Qwen1.5-1.8B-Chat-GPTQ-Int8', 'Qwen/Qwen1.5-1.8B-Chat-GPTQ-Int8'),
                    Model('Qwen/Qwen1.5-4B-Chat-GPTQ-Int8', 'Qwen/Qwen1.5-4B-Chat-GPTQ-Int8'),
                    Model('Qwen/Qwen1.5-7B-Chat-GPTQ-Int8', 'Qwen/Qwen1.5-7B-Chat-GPTQ-Int8'),
                    Model('Qwen/Qwen1.5-14B-Chat-GPTQ-Int8', 'Qwen/Qwen1.5-14B-Chat-GPTQ-Int8'),
                    Model('Qwen/Qwen1.5-72B-Chat-GPTQ-Int8', 'Qwen/Qwen1.5-72B-Chat-GPTQ-Int8'),
                    # awq-int4
                    Model('Qwen/Qwen1.5-0.5B-Chat-AWQ', 'Qwen/Qwen1.5-0.5B-Chat-AWQ'),
                    Model('Qwen/Qwen1.5-1.8B-Chat-AWQ', 'Qwen/Qwen1.5-1.8B-Chat-AWQ'),
                    Model('Qwen/Qwen1.5-4B-Chat-AWQ', 'Qwen/Qwen1.5-4B-Chat-AWQ'),
                    Model('Qwen/Qwen1.5-7B-Chat-AWQ', 'Qwen/Qwen1.5-7B-Chat-AWQ'),
                    Model('Qwen/Qwen1.5-14B-Chat-AWQ', 'Qwen/Qwen1.5-14B-Chat-AWQ'),
                    Model('Qwen/Qwen1.5-32B-Chat-AWQ', 'Qwen/Qwen1.5-32B-Chat-AWQ'),
                    Model('Qwen/Qwen1.5-72B-Chat-AWQ', 'Qwen/Qwen1.5-72B-Chat-AWQ'),
                    Model('Qwen/Qwen1.5-110B-Chat-AWQ', 'Qwen/Qwen1.5-110B-Chat-AWQ'),
                ],
                TemplateType.qwen),
            # code-qwen1.5
            ModelGroup([
                Model('Qwen/CodeQwen1.5-7B', 'Qwen/CodeQwen1.5-7B'),
                Model('Qwen/CodeQwen1.5-7B-Chat', 'Qwen/CodeQwen1.5-7B-Chat'),
                Model('Qwen/CodeQwen1.5-7B-Chat-AWQ', 'Qwen/CodeQwen1.5-7B-Chat-AWQ'),
            ],
                       TemplateType.qwen,
                       tags=['coding']),
            # qwen2
            ModelGroup(
                [
                    # instruct
                    Model('Qwen/Qwen2-0.5B-Instruct', 'Qwen/Qwen2-0.5B-Instruct'),
                    Model('Qwen/Qwen2-1.5B-Instruct', 'Qwen/Qwen2-1.5B-Instruct'),
                    Model('Qwen/Qwen2-7B-Instruct', 'Qwen/Qwen2-7B-Instruct'),
                    Model('Qwen/Qwen2-72B-Instruct', 'Qwen/Qwen2-72B-Instruct'),
                    # base
                    Model('Qwen/Qwen2-0.5B', 'Qwen/Qwen2-0.5B'),
                    Model('Qwen/Qwen2-1.5B', 'Qwen/Qwen2-1.5B'),
                    Model('Qwen/Qwen2-7B', 'Qwen/Qwen2-7B'),
                    Model('Qwen/Qwen2-72B', 'Qwen/Qwen2-72B'),
                    # gptq-int4
                    Model('Qwen/Qwen2-0.5B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-0.5B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2-1.5B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-1.5B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2-7B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-7B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2-72B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-72B-Instruct-GPTQ-Int4'),
                    # gptq-int8
                    Model('Qwen/Qwen2-0.5B-Instruct-GPTQ-Int8', 'Qwen/Qwen2-0.5B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2-1.5B-Instruct-GPTQ-Int8', 'Qwen/Qwen2-1.5B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2-7B-Instruct-GPTQ-Int8', 'Qwen/Qwen2-7B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2-72B-Instruct-GPTQ-Int8', 'Qwen/Qwen2-72B-Instruct-GPTQ-Int8'),
                    # awq-int4
                    Model('Qwen/Qwen2-0.5B-Instruct-AWQ', 'Qwen/Qwen2-0.5B-Instruct-AWQ'),
                    Model('Qwen/Qwen2-1.5B-Instruct-AWQ', 'Qwen/Qwen2-1.5B-Instruct-AWQ'),
                    Model('Qwen/Qwen2-7B-Instruct-AWQ', 'Qwen/Qwen2-7B-Instruct-AWQ'),
                    Model('Qwen/Qwen2-72B-Instruct-AWQ', 'Qwen/Qwen2-72B-Instruct-AWQ'),
                ],
                TemplateType.qwen),
            # qwen2-math
            ModelGroup(
                [
                    # instruct
                    Model('Qwen/Qwen2-Math-1.5B-Instruct', 'Qwen/Qwen2-Math-1.5B-Instruct'),
                    Model('Qwen/Qwen2-Math-7B-Instruct', 'Qwen/Qwen2-Math-7B-Instruct'),
                    Model('Qwen/Qwen2-Math-72B-Instruct', 'Qwen/Qwen2-Math-72B-Instruct'),
                    # base
                    Model('Qwen/Qwen2-Math-1.5B', 'Qwen/Qwen2-Math-1.5B'),
                    Model('Qwen/Qwen2-Math-7B', 'Qwen/Qwen2-Math-7B'),
                    Model('Qwen/Qwen2-Math-72B', 'Qwen/Qwen2-Math-72B'),
                ],
                TemplateType.qwen,
                tags=['math']),
            # qwen2.5-1m
            ModelGroup([
                Model('Qwen/Qwen2.5-7B-Instruct-1M', 'Qwen/Qwen2.5-7B-Instruct-1M'),
                Model('Qwen/Qwen2.5-14B-Instruct-1M', 'Qwen/Qwen2.5-14B-Instruct-1M'),
            ], TemplateType.qwen),
            # other
            ModelGroup([Model('PowerInfer/SmallThinker-3B-Preview', 'PowerInfer/SmallThinker-3B-Preview')],
                       TemplateType.qwen),
            # qwen2.5
            ModelGroup(
                [
                    # instruct
                    Model('Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-0.5B-Instruct'),
                    Model('Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-1.5B-Instruct'),
                    Model('Qwen/Qwen2.5-3B-Instruct', 'Qwen/Qwen2.5-3B-Instruct'),
                    Model('Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-7B-Instruct'),
                    Model('Qwen/Qwen2.5-14B-Instruct', 'Qwen/Qwen2.5-14B-Instruct'),
                    Model('Qwen/Qwen2.5-32B-Instruct', 'Qwen/Qwen2.5-32B-Instruct'),
                    Model('Qwen/Qwen2.5-72B-Instruct', 'Qwen/Qwen2.5-72B-Instruct'),
                    # base
                    Model('Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B'),
                    Model('Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-1.5B'),
                    Model('Qwen/Qwen2.5-3B', 'Qwen/Qwen2.5-3B'),
                    Model('Qwen/Qwen2.5-7B', 'Qwen/Qwen2.5-7B'),
                    Model('Qwen/Qwen2.5-14B', 'Qwen/Qwen2.5-14B'),
                    Model('Qwen/Qwen2.5-32B', 'Qwen/Qwen2.5-32B'),
                    Model('Qwen/Qwen2.5-72B', 'Qwen/Qwen2.5-72B'),
                    # gptq-int4
                    Model('Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4'),
                    # gptq-int8
                    Model('Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-14B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-14B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-72B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-72B-Instruct-GPTQ-Int8'),
                    # awq-int4
                    Model('Qwen/Qwen2.5-0.5B-Instruct-AWQ', 'Qwen/Qwen2.5-0.5B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-1.5B-Instruct-AWQ', 'Qwen/Qwen2.5-1.5B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-3B-Instruct-AWQ', 'Qwen/Qwen2.5-3B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-7B-Instruct-AWQ', 'Qwen/Qwen2.5-7B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-14B-Instruct-AWQ', 'Qwen/Qwen2.5-14B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-32B-Instruct-AWQ', 'Qwen/Qwen2.5-32B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-72B-Instruct-AWQ', 'Qwen/Qwen2.5-72B-Instruct-AWQ'),
                ],
                TemplateType.qwen2_5),
            # qwen2.5-coder
            ModelGroup(
                [
                    # instruct
                    Model('Qwen/Qwen2.5-Coder-0.5B-Instruct', 'Qwen/Qwen2.5-Coder-0.5B-Instruct'),
                    Model('Qwen/Qwen2.5-Coder-1.5B-Instruct', 'Qwen/Qwen2.5-Coder-1.5B-Instruct'),
                    Model('Qwen/Qwen2.5-Coder-3B-Instruct', 'Qwen/Qwen2.5-Coder-3B-Instruct'),
                    Model('Qwen/Qwen2.5-Coder-7B-Instruct', 'Qwen/Qwen2.5-Coder-7B-Instruct'),
                    Model('Qwen/Qwen2.5-Coder-14B-Instruct', 'Qwen/Qwen2.5-Coder-14B-Instruct'),
                    Model('Qwen/Qwen2.5-Coder-32B-Instruct', 'Qwen/Qwen2.5-Coder-32B-Instruct'),
                    # base
                    Model('Qwen/Qwen2.5-Coder-0.5B', 'Qwen/Qwen2.5-Coder-0.5B'),
                    Model('Qwen/Qwen2.5-Coder-1.5B', 'Qwen/Qwen2.5-Coder-1.5B'),
                    Model('Qwen/Qwen2.5-Coder-3B', 'Qwen/Qwen2.5-Coder-3B'),
                    Model('Qwen/Qwen2.5-Coder-7B', 'Qwen/Qwen2.5-Coder-7B'),
                    Model('Qwen/Qwen2.5-Coder-14B', 'Qwen/Qwen2.5-Coder-14B'),
                    Model('Qwen/Qwen2.5-Coder-32B', 'Qwen/Qwen2.5-Coder-32B'),
                    # AWQ
                    Model('Qwen/Qwen2.5-Coder-0.5B-Instruct-AWQ', 'Qwen/Qwen2.5-Coder-0.5B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-Coder-1.5B-Instruct-AWQ', 'Qwen/Qwen2.5-Coder-1.5B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-Coder-3B-Instruct-AWQ', 'Qwen/Qwen2.5-Coder-3B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-Coder-7B-Instruct-AWQ', 'Qwen/Qwen2.5-Coder-7B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-Coder-14B-Instruct-AWQ', 'Qwen/Qwen2.5-Coder-14B-Instruct-AWQ'),
                    Model('Qwen/Qwen2.5-Coder-32B-Instruct-AWQ', 'Qwen/Qwen2.5-Coder-32B-Instruct-AWQ'),
                    # GPTQ
                    Model('Qwen/Qwen2.5-Coder-0.5B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-Coder-0.5B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-Coder-0.5B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-Coder-0.5B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-Coder-1.5B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-Coder-1.5B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-Coder-1.5B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-Coder-1.5B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-Coder-3B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-Coder-3B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-Coder-3B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-Coder-3B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-Coder-14B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-Coder-14B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-Coder-14B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-Coder-14B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int4', 'Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int8', 'Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int8'),
                ],
                TemplateType.qwen2_5,
                tags=['coding']),
            ModelGroup([
                Model('moonshotai/Kimi-Dev-72B', 'moonshotai/Kimi-Dev-72B'),
            ], TemplateType.qwen2_5),
            # qwen2.5-math
            ModelGroup(
                [
                    # instruct
                    Model('Qwen/Qwen2.5-Math-1.5B-Instruct', 'Qwen/Qwen2.5-Math-1.5B-Instruct'),
                    Model('Qwen/Qwen2.5-Math-7B-Instruct', 'Qwen/Qwen2.5-Math-7B-Instruct'),
                    Model('Qwen/Qwen2.5-Math-72B-Instruct', 'Qwen/Qwen2.5-Math-72B-Instruct'),
                    # base
                    Model('Qwen/Qwen2.5-Math-1.5B', 'Qwen/Qwen2.5-Math-1.5B'),
                    Model('Qwen/Qwen2.5-Math-7B', 'Qwen/Qwen2.5-Math-7B'),
                    Model('Qwen/Qwen2.5-Math-72B', 'Qwen/Qwen2.5-Math-72B'),
                ],
                TemplateType.qwen2_5_math,
                tags=['math']),
            ModelGroup([Model('AIDC-AI/Marco-o1', 'AIDC-AI/Marco-o1')], TemplateType.marco_o1),
            ModelGroup([Model('Qwen/QwQ-32B-Preview', 'Qwen/QwQ-32B-Preview')], TemplateType.qwq_preview),
            ModelGroup([
                Model('Qwen/QwQ-32B', 'Qwen/QwQ-32B'),
                Model('Qwen/QwQ-32B-AWQ', 'Qwen/QwQ-32B-AWQ'),
            ], TemplateType.qwq),
            ModelGroup([
                Model('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B'),
                Model('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'),
                Model('deepseek-ai/DeepSeek-R1-Distill-Qwen-14B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B'),
                Model('deepseek-ai/DeepSeek-R1-Distill-Qwen-32B', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B'),
                Model('iic/QwenLong-L1-32B', 'Tongyi-Zhiwen/QwenLong-L1-32B'),
            ], TemplateType.deepseek_r1),
        ],
        requires=['transformers>=4.37'],
        architectures=['Qwen2ForCausalLM'],
        model_arch=ModelArch.llama))

register_model(
    ModelMeta(
        LLMModelType.qwen2_moe,
        [
            # qwen1.5-moe
            ModelGroup([
                Model('Qwen/Qwen1.5-MoE-A2.7B-Chat', 'Qwen/Qwen1.5-MoE-A2.7B-Chat'),
                Model('Qwen/Qwen1.5-MoE-A2.7B', 'Qwen/Qwen1.5-MoE-A2.7B'),
                Model('Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4', 'Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4'),
            ]),
            ModelGroup([
                Model('Qwen/Qwen2-57B-A14B-Instruct', 'Qwen/Qwen2-57B-A14B-Instruct'),
                Model('Qwen/Qwen2-57B-A14B', 'Qwen/Qwen2-57B-A14B'),
                Model('Qwen/Qwen2-57B-A14B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-57B-A14B-Instruct-GPTQ-Int4'),
            ])
        ],
        template=TemplateType.qwen,
        architectures=['Qwen2MoeForCausalLM'],
        requires=['transformers>=4.40'],
    ))

register_model(
    ModelMeta(
        LLMModelType.qwen3,
        [
            ModelGroup(
                [
                    Model('Qwen/Qwen3-0.6B-Base', 'Qwen/Qwen3-0.6B-Base'),
                    Model('Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3-1.7B-Base'),
                    Model('Qwen/Qwen3-4B-Base', 'Qwen/Qwen3-4B-Base'),
                    Model('Qwen/Qwen3-8B-Base', 'Qwen/Qwen3-8B-Base'),
                    Model('Qwen/Qwen3-14B-Base', 'Qwen/Qwen3-14B-Base'),
                    # instruct
                    Model('Qwen/Qwen3-0.6B', 'Qwen/Qwen3-0.6B'),
                    Model('Qwen/Qwen3-1.7B', 'Qwen/Qwen3-1.7B'),
                    Model('Qwen/Qwen3-4B', 'Qwen/Qwen3-4B'),
                    Model('Qwen/Qwen3-8B', 'Qwen/Qwen3-8B'),
                    Model('Qwen/Qwen3-14B', 'Qwen/Qwen3-14B'),
                    Model('Qwen/Qwen3-32B', 'Qwen/Qwen3-32B'),
                    # fp8
                    Model('Qwen/Qwen3-0.6B-FP8', 'Qwen/Qwen3-0.6B-FP8'),
                    Model('Qwen/Qwen3-1.7B-FP8', 'Qwen/Qwen3-1.7B-FP8'),
                    Model('Qwen/Qwen3-4B-FP8', 'Qwen/Qwen3-4B-FP8'),
                    Model('Qwen/Qwen3-8B-FP8', 'Qwen/Qwen3-8B-FP8'),
                    Model('Qwen/Qwen3-14B-FP8', 'Qwen/Qwen3-14B-FP8'),
                    Model('Qwen/Qwen3-32B-FP8', 'Qwen/Qwen3-32B-FP8'),
                    # awq
                    Model('Qwen/Qwen3-4B-AWQ', 'Qwen/Qwen3-4B-AWQ'),
                    Model('Qwen/Qwen3-8B-AWQ', 'Qwen/Qwen3-8B-AWQ'),
                    Model('Qwen/Qwen3-14B-AWQ', 'Qwen/Qwen3-14B-AWQ'),
                    Model('Qwen/Qwen3-32B-AWQ', 'Qwen/Qwen3-32B-AWQ'),
                    # swift
                    Model('swift/Qwen3-32B-AWQ'),
                ],
                TemplateType.qwen3),
            ModelGroup([
                Model('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'),
            ], TemplateType.deepseek_r1),
            ModelGroup([
                Model('Qwen/Qwen3Guard-Gen-0.6B', 'Qwen/Qwen3Guard-Gen-0.6B'),
                Model('Qwen/Qwen3Guard-Gen-4B', 'Qwen/Qwen3Guard-Gen-4B'),
                Model('Qwen/Qwen3Guard-Gen-8B', 'Qwen/Qwen3Guard-Gen-8B'),
            ], TemplateType.qwen3_guard),
            ModelGroup([
                Model('Alibaba-AAIG/YuFeng-XGuard-Reason-0.6B', 'Alibaba-AAIG/YuFeng-XGuard-Reason-0.6B'),
                Model('Alibaba-AAIG/YuFeng-XGuard-Reason-8B', 'Alibaba-AAIG/YuFeng-XGuard-Reason-8B'),
            ], TemplateType.yufeng_xguard),
            ModelGroup([
                Model('Qwen/Qwen3-4B-Thinking-2507', 'Qwen/Qwen3-4B-Thinking-2507'),
                Model('Qwen/Qwen3-4B-Thinking-2507-FP8', 'Qwen/Qwen3-4B-Thinking-2507-FP8'),
            ], TemplateType.qwen3_thinking),
            ModelGroup([
                Model('Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-4B-Instruct-2507'),
                Model('Qwen/Qwen3-4B-Instruct-2507-FP8', 'Qwen/Qwen3-4B-Instruct-2507-FP8'),
            ], TemplateType.qwen3_nothinking),
        ],
        requires=['transformers>=4.51'],
        architectures=['Qwen3ForCausalLM'],
        model_arch=ModelArch.llama))

register_model(
    ModelMeta(
        LLMModelType.qwen3_moe,
        [
            ModelGroup(
                [
                    Model('Qwen/Qwen3-30B-A3B-Base', 'Qwen/Qwen3-30B-A3B-Base'),
                    # instruct
                    Model('Qwen/Qwen3-30B-A3B', 'Qwen/Qwen3-30B-A3B'),
                    Model('Qwen/Qwen3-235B-A22B', 'Qwen/Qwen3-235B-A22B'),
                    # fp8
                    Model('Qwen/Qwen3-30B-A3B-FP8', 'Qwen/Qwen3-30B-A3B-FP8'),
                    Model('Qwen/Qwen3-235B-A22B-FP8', 'Qwen/Qwen3-235B-A22B-FP8'),
                    # awq
                    Model('swift/Qwen3-30B-A3B-AWQ', 'cognitivecomputations/Qwen3-30B-A3B-AWQ'),
                    Model('swift/Qwen3-235B-A22B-AWQ', 'cognitivecomputations/Qwen3-235B-A22B-AWQ'),
                ],
                TemplateType.qwen3),
            ModelGroup([
                Model('iic/Tongyi-DeepResearch-30B-A3B', 'Alibaba-NLP/Tongyi-DeepResearch-30B-A3B'),
            ], TemplateType.qwen3),
            ModelGroup(
                [
                    Model('Qwen/Qwen3-30B-A3B-Instruct-2507', 'Qwen/Qwen3-30B-A3B-Instruct-2507'),
                    Model('Qwen/Qwen3-30B-A3B-Instruct-2507-FP8', 'Qwen/Qwen3-30B-A3B-Instruct-2507-FP8'),
                    Model('Qwen/Qwen3-235B-A22B-Instruct-2507', 'Qwen/Qwen3-235B-A22B-Instruct-2507'),
                    Model('Qwen/Qwen3-235B-A22B-Instruct-2507-FP8', 'Qwen/Qwen3-235B-A22B-Instruct-2507-FP8'),
                    # awq
                    Model('swift/Qwen3-235B-A22B-Instruct-2507-AWQ'),
                ],
                TemplateType.qwen3_nothinking),
            ModelGroup([
                Model('Qwen/Qwen3-Coder-30B-A3B-Instruct', 'Qwen/Qwen3-Coder-30B-A3B-Instruct'),
                Model('Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8', 'Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8'),
                Model('Qwen/Qwen3-Coder-480B-A35B-Instruct', 'Qwen/Qwen3-Coder-480B-A35B-Instruct'),
                Model('Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8', 'Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8'),
                Model('swift/Qwen3-Coder-480B-A35B-Instruct-AWQ'),
            ],
                       TemplateType.qwen3_coder,
                       tags=['coding']),
            ModelGroup([
                Model('iic/QwenLong-L1.5-30B-A3B', 'Tongyi-Zhiwen/QwenLong-L1.5-30B-A3B'),
            ], TemplateType.qwen3_thinking),
            ModelGroup(
                [
                    Model('Qwen/Qwen3-30B-A3B-Thinking-2507', 'Qwen/Qwen3-30B-A3B-Thinking-2507'),
                    Model('Qwen/Qwen3-30B-A3B-Thinking-2507-FP8', 'Qwen/Qwen3-30B-A3B-Thinking-2507-FP8'),
                    Model('Qwen/Qwen3-235B-A22B-Thinking-2507', 'Qwen/Qwen3-235B-A22B-Thinking-2507'),
                    Model('Qwen/Qwen3-235B-A22B-Thinking-2507-FP8', 'Qwen/Qwen3-235B-A22B-Thinking-2507-FP8'),
                    # awq
                    Model('swift/Qwen3-235B-A22B-Thinking-2507-AWQ'),
                ],
                TemplateType.qwen3_thinking),
            ModelGroup([
                Model('AIDC-AI/Marco-Nano-Base', 'AIDC-AI/Marco-Nano-Base'),
                Model('AIDC-AI/Marco-Nano-Instruct', 'AIDC-AI/Marco-Nano-Instruct'),
                Model('AIDC-AI/Marco-Mini-Base', 'AIDC-AI/Marco-Mini-Base'),
                Model('AIDC-AI/Marco-Mini-Instruct', 'AIDC-AI/Marco-Mini-Instruct'),
                Model('AIDC-AI/Marco-Mini-Global-Base', 'AIDC-AI/Marco-Mini-Global-Base'),
            ], TemplateType.qwen3_nothinking),
        ],
        requires=['transformers>=4.51'],
        architectures=['Qwen3MoeForCausalLM'],
    ))

register_model(
    ModelMeta(
        LLMModelType.qwen3_next,
        [
            ModelGroup([
                Model('Qwen/Qwen3-Next-80B-A3B-Instruct'),
                Model('Qwen/Qwen3-Next-80B-A3B-Instruct-FP8'),
            ], TemplateType.qwen3_nothinking),
            ModelGroup([
                Model('Qwen/Qwen3-Next-80B-A3B-Thinking'),
                Model('Qwen/Qwen3-Next-80B-A3B-Thinking-FP8'),
            ], TemplateType.qwen3_thinking),
            ModelGroup([
                Model('Qwen/Qwen3-Coder-Next-Base', 'Qwen/Qwen3-Coder-Next-Base'),
                Model('Qwen/Qwen3-Coder-Next', 'Qwen/Qwen3-Coder-Next'),
                Model('Qwen/Qwen3-Coder-Next-FP8', 'Qwen/Qwen3-Coder-Next-FP8'),
            ], TemplateType.qwen3_coder),
        ],
        requires=['transformers>=4.57'],
        architectures=['Qwen3NextForCausalLM'],
    ))


def _get_new_read_video_func(read_video_func, read_backend):
    if read_backend == 'torchvision':

        def _new_read_video(ele: dict):
            try:
                return read_video_func(ele)
            except Exception:
                from swift.template import load_file  # base64
                ele['video'] = load_file(ele['video'])
                return read_video_func(ele)
    else:

        def _new_read_video(ele: dict):
            from swift.template import load_file
            ele['video'] = load_file(ele['video'])
            return read_video_func(ele)

    return _new_read_video


def patch_qwen_vl_utils(vision_process):
    if hasattr(vision_process, '_patch'):
        return
    if os.getenv('VIDEO_MAX_PIXELS') and not os.getenv('VIDEO_TOTAL_PIXELS'):
        # https://github.com/QwenLM/Qwen2.5-VL/issues/1120
        os.environ['VIDEO_TOTAL_PIXELS'] = str(int(128000 * 28 * 28 * 0.9))
    res = {}
    for key in [
            'image_factor',  # image_patch_size * SPATIAL_MERGE_SIZE
            'min_pixels',  # IMAGE_MIN_TOKEN_NUM * image_factor ** 2
            'max_pixels',
            'video_min_pixels',
            'video_max_pixels',
            'video_total_pixels',
            #
            'max_ratio',
            'frame_factor',
            'fps',
            'fps_min_frames',
            'fps_max_frames',
            # qwen3_vl
            'image_max_token_num',
            'image_min_token_num',
            'spatial_merge_size',
            'video_max_token_num',
            'video_min_token_num',
    ]:
        type_func = float if key == 'fps' else int
        default_value = getattr(vision_process, key.upper(), None)
        if default_value is None:
            # Skip keys not supported by the specific vision_process implementation
            continue
        val = get_env_args(key, type_func, default_value)
        setattr(vision_process, key.upper(), val)
        res[key] = val
    # Patch video reader if available
    backends = getattr(vision_process, 'VIDEO_READER_BACKENDS', None)
    for read_backend in ['torchvision', 'decord', 'torchcodec']:
        func_key = f'_read_video_{read_backend}'
        _read_video = getattr(vision_process, func_key, None)
        if _read_video is not None:
            _new_read_video = _get_new_read_video_func(_read_video, read_backend)
            if isinstance(backends, dict):
                backends[read_backend] = _new_read_video
            elif backends is None:  # keye_vl
                setattr(vision_process, func_key, _new_read_video)
    vision_process._patch = True
    return res


def compat_qwen_vl_utils(image_patch_size: int):
    spatial_merge_size = int(os.getenv('SPATIAL_MERGE_SIZE', '2'))
    image_factor = image_patch_size * spatial_merge_size
    env_vars_to_process = {
        'MAX_PIXELS': 'IMAGE_MAX_TOKEN_NUM',
        'MIN_PIXELS': 'IMAGE_MIN_TOKEN_NUM',
        'VIDEO_MAX_PIXELS': 'VIDEO_MAX_TOKEN_NUM',
        'VIDEO_MIN_PIXELS': 'VIDEO_MIN_TOKEN_NUM',
    }
    for source_var, target_var in env_vars_to_process.items():
        value = os.getenv(source_var)
        if value and not os.getenv(target_var):
            os.environ[target_var] = str(int(value) // image_factor**2)


class Qwen2VLLoader(ModelLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers import Qwen2VLForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen2VLForConditionalGeneration
        model = super().get_model(model_dir, config, processor, model_kwargs)
        base_model = model.model if 'AWQ' in model.__class__.__name__ else model
        patch_get_input_embeddings(base_model.visual, 'patch_embed')
        return model

    def _check_qwen_vl_utils(self):
        try:
            qwen_vl_utils_version = importlib.metadata.version('qwen_vl_utils')
        except importlib.metadata.PackageNotFoundError:
            raise importlib.metadata.PackageNotFoundError(
                "The 'qwen_vl_utils' distribution was not found and is required by this application.")
        if version.parse(qwen_vl_utils_version) >= version.parse('0.0.14'):
            compat_qwen_vl_utils(image_patch_size=14)
        else:
            require_version('qwen_vl_utils<0.0.12')

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        self._check_qwen_vl_utils()
        from qwen_vl_utils import vision_process
        processor = super().get_processor(model_dir, config)
        global_vars = patch_qwen_vl_utils(vision_process)
        processor.global_vars = global_vars  # In order to have different hashes for the template.
        return processor


register_model(
    ModelMeta(
        MLLMModelType.qwen2_vl,
        [
            ModelGroup(
                [
                    # chat
                    Model('Qwen/Qwen2-VL-2B-Instruct', 'Qwen/Qwen2-VL-2B-Instruct'),
                    Model('Qwen/Qwen2-VL-7B-Instruct', 'Qwen/Qwen2-VL-7B-Instruct'),
                    Model('Qwen/Qwen2-VL-72B-Instruct', 'Qwen/Qwen2-VL-72B-Instruct'),
                    # base
                    Model('Qwen/Qwen2-VL-2B', 'Qwen/Qwen2-VL-2B'),
                    Model('Qwen/Qwen2-VL-7B', 'Qwen/Qwen2-VL-7B'),
                    Model('Qwen/Qwen2-VL-72B', 'Qwen/Qwen2-VL-72B'),
                    # gptq-int4
                    Model('Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int4'),
                    Model('Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int4', 'Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int4'),
                    # gptq-int8
                    Model('Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int8', 'Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int8', 'Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int8'),
                    Model('Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int8', 'Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int8'),
                    # awq-int4
                    Model('Qwen/Qwen2-VL-2B-Instruct-AWQ', 'Qwen/Qwen2-VL-2B-Instruct-AWQ'),
                    Model('Qwen/Qwen2-VL-7B-Instruct-AWQ', 'Qwen/Qwen2-VL-7B-Instruct-AWQ'),
                    Model('Qwen/Qwen2-VL-72B-Instruct-AWQ', 'Qwen/Qwen2-VL-72B-Instruct-AWQ'),
                ],
                TemplateType.qwen2_vl),
            ModelGroup([
                Model('bytedance-research/UI-TARS-2B-SFT', 'bytedance-research/UI-TARS-2B-SFT'),
                Model('bytedance-research/UI-TARS-7B-SFT', 'bytedance-research/UI-TARS-7B-SFT'),
                Model('bytedance-research/UI-TARS-7B-DPO', 'bytedance-research/UI-TARS-7B-DPO'),
                Model('bytedance-research/UI-TARS-72B-SFT', 'bytedance-research/UI-TARS-72B-SFT'),
                Model('bytedance-research/UI-TARS-72B-DPO', 'bytedance-research/UI-TARS-72B-DPO'),
            ], TemplateType.qwen2_vl),
            ModelGroup([
                Model('allenai/olmOCR-7B-0225-preview', 'allenai/olmOCR-7B-0225-preview'),
            ], TemplateType.qwen2_vl),
            ModelGroup([
                Model('Qwen/QVQ-72B-Preview', 'Qwen/QVQ-72B-Preview'),
            ], TemplateType.qvq),
            ModelGroup([Model('OpenDataLab/MinerU2.5-Pro-2604-1.2B', 'opendatalab/MinerU2.5-Pro-2604-1.2B')],
                       TemplateType.qwen2_vl),
        ],
        Qwen2VLLoader,
        model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen2VLForConditionalGeneration'],
        requires=['transformers>=4.45', 'qwen_vl_utils>=0.0.6', 'decord'],
        tags=['vision', 'video']))


class Qwen2_5VLLoader(Qwen2VLLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Qwen2_5_VLForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen2_5_VLForConditionalGeneration
        return super().get_model(model_dir, *args, **kwargs)


register_model(
    ModelMeta(
        MLLMModelType.qwen2_5_vl, [
            ModelGroup([
                Model('Qwen/Qwen2.5-VL-3B-Instruct', 'Qwen/Qwen2.5-VL-3B-Instruct'),
                Model('Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen/Qwen2.5-VL-7B-Instruct'),
                Model('Qwen/Qwen2.5-VL-32B-Instruct', 'Qwen/Qwen2.5-VL-32B-Instruct'),
                Model('Qwen/Qwen2.5-VL-72B-Instruct', 'Qwen/Qwen2.5-VL-72B-Instruct'),
            ], TemplateType.qwen2_5_vl),
            ModelGroup([
                Model('Qwen/Qwen2.5-VL-3B-Instruct-AWQ', 'Qwen/Qwen2.5-VL-3B-Instruct-AWQ'),
                Model('Qwen/Qwen2.5-VL-7B-Instruct-AWQ', 'Qwen/Qwen2.5-VL-7B-Instruct-AWQ'),
                Model('Qwen/Qwen2.5-VL-32B-Instruct-AWQ', 'Qwen/Qwen2.5-VL-32B-Instruct-AWQ'),
                Model('Qwen/Qwen2.5-VL-72B-Instruct-AWQ', 'Qwen/Qwen2.5-VL-72B-Instruct-AWQ'),
            ], TemplateType.qwen2_5_vl),
            ModelGroup([
                Model('XiaomiMiMo/MiMo-VL-7B-SFT', 'XiaomiMiMo/MiMo-VL-7B-SFT'),
                Model('XiaomiMiMo/MiMo-VL-7B-RL', 'XiaomiMiMo/MiMo-VL-7B-RL'),
            ], TemplateType.mimo_vl)
        ],
        Qwen2_5VLLoader,
        model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen2_5_VLForConditionalGeneration'],
        requires=['transformers>=4.49', 'qwen_vl_utils>=0.0.6', 'decord'],
        tags=['vision', 'video']))


def patch_Qwen3VLMoeTextExperts_dtype():
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextExperts
    if hasattr(Qwen3VLMoeTextExperts, '_patch'):
        return
    Qwen3VLMoeTextExperts._patch = True
    origin_forward = Qwen3VLMoeTextExperts.forward

    def forward(self, hidden_states, *args, **kwargs):
        res = origin_forward(self, hidden_states, *args, **kwargs)
        return res.to(hidden_states.dtype)

    Qwen3VLMoeTextExperts.forward = forward


def _forward_qwen3_vl_or_qwen3_omni(
    self,
    processor,
    input_ids,
    inputs_embeds,
    pixel_values,
    pixel_values_videos,
    image_grid_thw,
    video_grid_thw,
):
    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    visual = get_nested_submodule(self, 'visual')
    dtype = visual.dtype
    if pixel_values is None and pixel_values_videos is None:  # plain-text
        images = [Image.new('RGB', (32, 32), (0, 0, 0))]
        media_inputs = processor.image_processor(images=images, return_tensors='pt')
        media_inputs = to_device(media_inputs, input_ids.device)
        pixel_values = media_inputs['pixel_values'].type(dtype)
        visual_res = visual(pixel_values, grid_thw=media_inputs['image_grid_thw'])
        if hasattr(visual_res, 'pooler_output'):
            image_embeds = visual_res.pooler_output
            deepstack_visual_embeds = visual_res.deepstack_features
        else:
            image_embeds, deepstack_visual_embeds = visual_res
        inputs_embeds = inputs_embeds + image_embeds.mean().to(device=inputs_embeds.device) * 0.
        visual_pos_masks = None
    else:
        if pixel_values is None:
            pixel_values_mixed = pixel_values_videos
            grid_thw = video_grid_thw
        elif pixel_values_videos is None:
            pixel_values_mixed = pixel_values
            grid_thw = image_grid_thw
        else:
            pixel_values_mixed = torch.concat([pixel_values, pixel_values_videos], dim=0)
            grid_thw = torch.concat([image_grid_thw, video_grid_thw], dim=0)
        pixel_values_mixed = pixel_values_mixed.type(dtype)
        visual_res = visual(pixel_values_mixed, grid_thw=grid_thw)
        if hasattr(visual_res, 'pooler_output'):
            mixed_embeds = visual_res.pooler_output
            deepstack_visual_embeds = visual_res.deepstack_features
        else:
            mixed_embeds, deepstack_visual_embeds = visual_res
        if pixel_values is None:
            image_embeds = None
            video_embeds = mixed_embeds
        elif pixel_values_videos is None:
            image_embeds = mixed_embeds
            video_embeds = None
        else:
            merge_length = processor.image_processor.merge_size**2
            image_tokens = (image_grid_thw.prod(dim=-1) // merge_length).sum()
            image_embeds = mixed_embeds[:image_tokens]
            video_embeds = mixed_embeds[image_tokens:]

        image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        video_mask = (input_ids == self.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        image_mask = image_mask.to(inputs_embeds.device)
        video_mask = video_mask.to(inputs_embeds.device)
        if image_embeds is not None:
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if video_embeds is not None:
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        image_mask, video_mask = image_mask[..., 0], video_mask[..., 0]
        visual_pos_masks = image_mask | video_mask
        if image_embeds is not None and video_embeds is not None:
            deepstack_image_embeds = [tensor[:image_tokens] for tensor in deepstack_visual_embeds]
            deepstack_video_embeds = [tensor[image_tokens:] for tensor in deepstack_visual_embeds]
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
    return inputs_embeds, visual_pos_masks, deepstack_visual_embeds


def _patch_deepstack_process(model):

    def _deepstack_process(self, hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor,
                           visual_embeds: torch.Tensor):
        from swift.sequence_parallel import sequence_parallel
        world_size = sequence_parallel.world_size
        if world_size and world_size > 1 and visual_pos_masks is not None:
            visual_pos_masks, visual_embeds = sequence_parallel.pad_and_split_mm_tokens(visual_pos_masks, visual_embeds)
        if visual_pos_masks is None:
            return hidden_states + visual_embeds.mean() * 0
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        if hidden_states.ndim == 3 and visual_pos_masks.ndim == 3:
            # https://github.com/huggingface/transformers/pull/41741
            # fix qwen3-omni transformers<5.0
            visual_pos_masks = visual_pos_masks[..., 0]
        local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states

    model._deepstack_process = MethodType(_deepstack_process, model)


def _patch_qwen3_vl_vision_kwargs(visual):
    # The multimodal data collator injects LLM packing kwargs (cu_seq_lens_q/k, max_length_q/k) at the top
    # level for flash-attn varlen. transformers threads these **kwargs blindly into the vision tower, whose
    # flash-attn branch already passes cu_seq_lens_q explicitly, raising
    # "flash_attention_forward() got multiple values for keyword argument 'cu_seq_lens_q'". The vision tower
    # derives its own cu_seqlens from grid_thw, so drop these text-only keys before they reach it (the
    # deepspeed path calls `visual` without them, so this only matters for the origin_forward path).
    origin_forward = visual.forward

    def forward(*args, **kwargs):
        for key in ('cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k'):
            kwargs.pop(key, None)
        return origin_forward(*args, **kwargs)

    visual.forward = forward


def _get_output_cache(outputs):
    # transformers>=5.24 renames the output field `past_key_values` to `cache` (huggingface/transformers#50585).
    cache = getattr(outputs, 'cache', None)
    if cache is None:
        cache = getattr(outputs, 'past_key_values', None)
    return cache


def _output_cache_kwarg(output_cls, cache):
    if 'cache' in getattr(output_cls, '__dataclass_fields__', {}):
        return {'cache': cache}
    return {'past_key_values': cache}


def _get_qwen3_vl_output_cls(is_moe: bool = False):
    try:
        if is_moe:
            from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeModelOutputWithPast
            return Qwen3VLMoeModelOutputWithPast
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModelOutputWithPast
        return Qwen3VLModelOutputWithPast
    except ImportError:
        # transformers>=5.23 drops rope_deltas from ModelOutput (huggingface/transformers#50153).
        from transformers.modeling_outputs import BaseModelOutputWithPast
        return BaseModelOutputWithPast


def _compat_qwen3_vl_mixed_data(model, processor, is_moe: bool = False):
    if hasattr(model, 'origin_forward'):
        return
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Cache, TransformersKwargs, Unpack
    output_cls = _get_qwen3_vl_output_cls(is_moe)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        cache: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, output_cls]:
        # transformers>=5.24 renames `past_key_values` to `cache` (huggingface/transformers#50585).
        if past_key_values is None:
            past_key_values = cache
        if not is_deepspeed_enabled():
            return self.origin_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                cache_position=cache_position,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError('You must specify exactly one of input_ids or inputs_embeds')

        inputs_embeds, visual_pos_masks, deepstack_visual_embeds = _forward_qwen3_vl_or_qwen3_omni(
            self, processor, input_ids, inputs_embeds, pixel_values, pixel_values_videos, image_grid_thw,
            video_grid_thw)
        mm_token_type_ids = kwargs.pop('mm_token_type_ids', None)
        if position_ids is None:
            past_key_values_length = 0 if past_key_values is None else past_key_values.get_seq_length()
            if self.rope_deltas is None or past_key_values_length == 0:
                get_kwargs = {}
                if mm_token_type_ids is not None:
                    get_kwargs['mm_token_type_ids'] = mm_token_type_ids
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                    **get_kwargs,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (past_key_values_length + self.rope_deltas).to(inputs_embeds.device)
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        output_kwargs = dict(
            last_hidden_state=outputs.last_hidden_state, **_output_cache_kwarg(output_cls, _get_output_cache(outputs)))
        if 'rope_deltas' in getattr(output_cls, '__dataclass_fields__', {}):
            output_kwargs['rope_deltas'] = self.rope_deltas
        return output_cls(**output_kwargs)

    model.origin_forward = model.forward
    model.forward = MethodType(forward, model)
    _patch_deepstack_process(model.language_model)
    _patch_qwen3_vl_vision_kwargs(model.visual)


class Qwen3VLLoader(Qwen2VLLoader):

    def _check_qwen_vl_utils(self):
        require_version('qwen_vl_utils>=0.0.14')
        compat_qwen_vl_utils(image_patch_size=16)

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers import Qwen3VLForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen3VLForConditionalGeneration
        model = super().get_model(model_dir, config, processor, model_kwargs)
        is_moe = getattr(self, 'is_moe', False)
        _compat_qwen3_vl_mixed_data(model.model, processor, is_moe=is_moe)
        return model


register_model(
    ModelMeta(
        MLLMModelType.qwen3_vl, [
            ModelGroup([
                Model('Qwen/Qwen3-VL-2B-Instruct', 'Qwen/Qwen3-VL-2B-Instruct'),
                Model('Qwen/Qwen3-VL-2B-Thinking', 'Qwen/Qwen3-VL-2B-Thinking'),
                Model('Qwen/Qwen3-VL-2B-Instruct-FP8', 'Qwen/Qwen3-VL-2B-Instruct-FP8'),
                Model('Qwen/Qwen3-VL-2B-Thinking-FP8', 'Qwen/Qwen3-VL-2B-Thinking-FP8'),
                Model('Qwen/Qwen3-VL-4B-Instruct', 'Qwen/Qwen3-VL-4B-Instruct'),
                Model('Qwen/Qwen3-VL-4B-Thinking', 'Qwen/Qwen3-VL-4B-Thinking'),
                Model('Qwen/Qwen3-VL-4B-Instruct-FP8', 'Qwen/Qwen3-VL-4B-Instruct-FP8'),
                Model('Qwen/Qwen3-VL-4B-Thinking-FP8', 'Qwen/Qwen3-VL-4B-Thinking-FP8'),
                Model('Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-VL-8B-Instruct'),
                Model('Qwen/Qwen3-VL-8B-Thinking', 'Qwen/Qwen3-VL-8B-Thinking'),
                Model('Qwen/Qwen3-VL-8B-Instruct-FP8', 'Qwen/Qwen3-VL-8B-Instruct-FP8'),
                Model('Qwen/Qwen3-VL-8B-Thinking-FP8', 'Qwen/Qwen3-VL-8B-Thinking-FP8'),
                Model('Qwen/Qwen3-VL-32B-Instruct', 'Qwen/Qwen3-VL-32B-Instruct'),
                Model('Qwen/Qwen3-VL-32B-Thinking', 'Qwen/Qwen3-VL-32B-Thinking'),
                Model('Qwen/Qwen3-VL-32B-Instruct-FP8', 'Qwen/Qwen3-VL-32B-Instruct-FP8'),
                Model('Qwen/Qwen3-VL-32B-Thinking-FP8', 'Qwen/Qwen3-VL-32B-Thinking-FP8'),
            ], TemplateType.qwen3_vl),
        ],
        Qwen3VLLoader,
        model_arch=ModelArch.qwen3_vl,
        architectures=['Qwen3VLForConditionalGeneration'],
        requires=['transformers>=4.57', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))


class Qwen3VLMoeLoader(Qwen3VLLoader):
    is_moe = True

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers import Qwen3VLMoeForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen3VLMoeForConditionalGeneration
        patch_Qwen3VLMoeTextExperts_dtype()
        return super().get_model(model_dir, config, processor, model_kwargs)


register_model(
    ModelMeta(
        MLLMModelType.qwen3_vl_moe, [
            ModelGroup([
                Model('Qwen/Qwen3-VL-30B-A3B-Instruct', 'Qwen/Qwen3-VL-30B-A3B-Instruct'),
                Model('Qwen/Qwen3-VL-30B-A3B-Thinking', 'Qwen/Qwen3-VL-30B-A3B-Thinking'),
                Model('Qwen/Qwen3-VL-30B-A3B-Instruct-FP8', 'Qwen/Qwen3-VL-30B-A3B-Instruct-FP8'),
                Model('Qwen/Qwen3-VL-30B-A3B-Thinking-FP8', 'Qwen/Qwen3-VL-30B-A3B-Thinking-FP8'),
                Model('Qwen/Qwen3-VL-235B-A22B-Instruct', 'Qwen/Qwen3-VL-235B-A22B-Instruct'),
                Model('Qwen/Qwen3-VL-235B-A22B-Thinking', 'Qwen/Qwen3-VL-235B-A22B-Thinking'),
                Model('Qwen/Qwen3-VL-235B-A22B-Instruct-FP8', 'Qwen/Qwen3-VL-235B-A22B-Instruct-FP8'),
                Model('Qwen/Qwen3-VL-235B-A22B-Thinking-FP8', 'Qwen/Qwen3-VL-235B-A22B-Thinking-FP8'),
            ], TemplateType.qwen3_vl),
        ],
        Qwen3VLMoeLoader,
        model_arch=ModelArch.qwen3_vl,
        architectures=['Qwen3VLMoeForConditionalGeneration'],
        requires=['transformers>=4.57', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))


def seq_to_head_shard(input: torch.Tensor) -> torch.Tensor:
    if not sequence_parallel.enabled():
        return input
    from swift.sequence_parallel.ulysses import _SeqAllToAll
    return _SeqAllToAll.apply(sequence_parallel.sp_group, input, 2, 1)


def head_to_seq_shard(input: torch.Tensor) -> torch.Tensor:
    if not sequence_parallel.enabled():
        return input
    from swift.sequence_parallel.ulysses import _SeqAllToAll
    return _SeqAllToAll.apply(sequence_parallel.sp_group, input, 1, 2)


def _get_local_padding_mask(attention_mask: torch.Tensor, local_seq_len: int):
    if not sequence_parallel.enabled() or attention_mask.shape[1] == local_seq_len:
        return attention_mask
    real_position_ids = getattr(sequence_parallel, 'real_position_ids', None)
    return sequence_parallel.split(attention_mask, dim=1, position_ids=real_position_ids)


def _get_local_conv_weights(mod: torch.nn.Module, *, sp_rank: int, local_num_k_heads: int, local_num_v_heads: int):
    conv_weight = mod.conv1d.weight.squeeze(1)
    conv_bias = getattr(mod.conv1d, 'bias', None)

    local_key_dim = local_num_k_heads * mod.head_k_dim
    local_value_dim = local_num_v_heads * mod.head_v_dim
    q_start = sp_rank * local_key_dim
    k_start = mod.key_dim + sp_rank * local_key_dim
    v_start = 2 * mod.key_dim + sp_rank * local_value_dim

    conv_weight = torch.cat([
        conv_weight[q_start:q_start + local_key_dim],
        conv_weight[k_start:k_start + local_key_dim],
        conv_weight[v_start:v_start + local_value_dim],
    ],
                            dim=0)
    if conv_bias is not None:
        conv_bias = torch.cat([
            conv_bias[q_start:q_start + local_key_dim],
            conv_bias[k_start:k_start + local_key_dim],
            conv_bias[v_start:v_start + local_value_dim],
        ],
                              dim=0)
    return conv_weight, conv_bias


def _get_qwen3_5_cu_seqlens_q():
    if not getattr(sequence_parallel, 'padding_free', False):
        return None
    real_position_ids = getattr(sequence_parallel, 'real_position_ids', None)
    if torch.is_tensor(real_position_ids) and real_position_ids.ndim == 2 and real_position_ids.shape[0] == 1:
        padded_position_ids = sequence_parallel.pad(real_position_ids, padding_value=-1, position_ids=real_position_ids)
        return get_cu_seqlens_from_position_ids(padded_position_ids)
    return None


def _remove_qwen3_5_text_packing_kwargs(_module, args, kwargs):
    """Keep language-model packing metadata out of the Qwen3.5 vision tower."""
    if not any(key in kwargs for key in _QWEN3_5_TEXT_PACKING_KWARGS):
        return None

    vision_kwargs = kwargs.copy()
    for key in _QWEN3_5_TEXT_PACKING_KWARGS:
        vision_kwargs.pop(key, None)
    return args, vision_kwargs


def _register_qwen3_5_vision_kwargs_hook(model: torch.nn.Module) -> None:
    """Register an instance-scoped hook that separates text and vision packing kwargs."""
    visual = getattr(model, 'visual', None)
    if visual is None:
        base_model = getattr(model, 'model', None)
        visual = getattr(base_model, 'visual', None)
    if visual is None:
        raise AttributeError(f'Cannot find the Qwen3.5 vision tower on {model.__class__.__name__}.')
    if getattr(visual, '_ms_swift_text_packing_kwargs_hooked', False):
        return

    visual.register_forward_pre_hook(_remove_qwen3_5_text_packing_kwargs, with_kwargs=True)
    visual._ms_swift_text_packing_kwargs_hooked = True


def _has_multiple_sequences(cu_seqlens) -> bool:
    """Return whether cumulative sequence lengths describe an actual packed batch."""
    if cu_seqlens is None:
        return False
    if torch.is_tensor(cu_seqlens):
        return cu_seqlens.numel() > 2
    try:
        return len(cu_seqlens) > 2
    except TypeError:
        return False


def _get_linear_attention_kernels(mod: torch.nn.Module, cu_seqlens):
    _try_import_flash_linear_attention_kernels()
    torch_or_fla_chunk_gated_delta_rule = (
        chunk_gated_delta_rule or getattr(mod.__class__, '_swift_torch_chunk_gated_delta_rule', None)
        or getattr(mod, 'chunk_gated_delta_rule', None))
    if torch_or_fla_chunk_gated_delta_rule is None:
        raise ImportError('Qwen3.5 linear attention requires a gated delta rule implementation. Please install '
                          'flash-linear-attention or use a transformers version that provides the torch fallback.')
    if _has_multiple_sequences(cu_seqlens) and (causal_conv1d is None or chunk_gated_delta_rule is None):
        raise ImportError('Qwen3.5 linear attention packing/padding-free with multiple sequences requires '
                          'flash-linear-attention; the torch fallback does not support packed sequence boundaries. '
                          'Install: https://github.com/fla-org/flash-linear-attention#installation')
    return causal_conv1d, torch_or_fla_chunk_gated_delta_rule


def _run_qwen3_5_causal_conv1d(mixed_qkv, conv_weight, conv_bias, activation, cu_seqlens, causal_conv1d_fn):
    if causal_conv1d_fn is not None:
        result = causal_conv1d_fn(
            x=mixed_qkv,
            weight=conv_weight,
            bias=conv_bias,
            activation=activation,
            cu_seqlens=cu_seqlens,
        )
        return result[0] if isinstance(result, tuple) else result

    logger.warning_once('Qwen3.5 linear attention is using the torch causal convolution fallback because '
                        'flash-linear-attention is unavailable. Training may be slower.')
    input_dtype = mixed_qkv.dtype
    mixed_qkv = mixed_qkv.transpose(1, 2)
    seq_len = mixed_qkv.shape[-1]
    mixed_qkv = F.conv1d(
        mixed_qkv.to(conv_weight.dtype),
        conv_weight.unsqueeze(1),
        bias=conv_bias,
        padding=conv_weight.shape[-1] - 1,
        groups=conv_weight.shape[0],
    )[..., :seq_len]
    return F.silu(mixed_qkv).transpose(1, 2).to(input_dtype)


def _run_qwen3_5_gated_delta_net_sequence_parallel_forward(
    mod: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    cache_params=None,
    cache_position=None,
    attention_mask: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    apply_mask_to_padding_states = mod.__class__._apply_mask_to_padding_states

    local_attention_mask = attention_mask
    if torch.is_tensor(attention_mask) and attention_mask.dim() == 2:
        local_attention_mask = _get_local_padding_mask(attention_mask, hidden_states.shape[1])
    hidden_states = apply_mask_to_padding_states(hidden_states, local_attention_mask)
    batch_size, seq_len, _ = hidden_states.shape

    has_previous_state = bool(cache_params is not None and getattr(cache_params, 'has_previous_state', False))
    use_precomputed_states = has_previous_state and seq_len == 1 and cache_position is not None
    if use_precomputed_states:
        raise NotImplementedError(
            'Qwen3.5 linear attention sequence parallel only supports training/prefill paths; decode with '
            'cached states is not supported.')

    mixed_qkv = mod.in_proj_qkv(hidden_states)
    z = mod.in_proj_z(hidden_states).reshape(batch_size, seq_len, mod.num_v_heads, mod.head_v_dim)
    b = mod.in_proj_b(hidden_states)
    a = mod.in_proj_a(hidden_states)

    sp_enabled = sequence_parallel.enabled()
    if sp_enabled:
        sp_world_size = int(sequence_parallel.sp_world_size)
        if mod.num_k_heads % sp_world_size != 0 or mod.num_v_heads % sp_world_size != 0:
            raise RuntimeError(
                'Qwen3.5 linear attention sequence parallel requires sp_world_size to divide both '
                f'linear_num_key_heads ({mod.num_k_heads}) and linear_num_value_heads ({mod.num_v_heads}).')
        local_num_k_heads = mod.num_k_heads // sp_world_size
        local_num_v_heads = mod.num_v_heads // sp_world_size
        q_proj, k_proj, v_proj = torch.split(mixed_qkv, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
        q_proj = q_proj.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim)
        k_proj = k_proj.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim)
        v_proj = v_proj.reshape(batch_size, seq_len, mod.num_v_heads, mod.head_v_dim)
        q_proj = seq_to_head_shard(q_proj)
        k_proj = seq_to_head_shard(k_proj)
        v_proj = seq_to_head_shard(v_proj)
        b = seq_to_head_shard(b.reshape(batch_size, seq_len, mod.num_v_heads, 1)).squeeze(-1)
        a = seq_to_head_shard(a.reshape(batch_size, seq_len, mod.num_v_heads, 1)).squeeze(-1)
        seq_after_shard = q_proj.shape[1]
        mixed_qkv = torch.cat((
            q_proj.reshape(batch_size, seq_after_shard, local_num_k_heads * mod.head_k_dim),
            k_proj.reshape(batch_size, seq_after_shard, local_num_k_heads * mod.head_k_dim),
            v_proj.reshape(batch_size, seq_after_shard, local_num_v_heads * mod.head_v_dim),
        ),
                              dim=-1)
        sp_rank = sequence_parallel.sp_rank
        conv_weight, conv_bias = _get_local_conv_weights(
            mod, sp_rank=sp_rank, local_num_k_heads=local_num_k_heads, local_num_v_heads=local_num_v_heads)
    else:
        local_num_k_heads = mod.num_k_heads
        local_num_v_heads = mod.num_v_heads
        sp_rank = 0
        b = b.reshape(batch_size, seq_len, mod.num_v_heads)
        a = a.reshape(batch_size, seq_len, mod.num_v_heads)
        conv_weight = mod.conv1d.weight.squeeze(1)
        conv_bias = getattr(mod.conv1d, 'bias', None)

    cu_seqlens = _get_qwen3_5_cu_seqlens_q() if sp_enabled else kwargs.get('cu_seq_lens_q')
    causal_conv1d_fn, selected_chunk_gated_delta_rule = _get_linear_attention_kernels(mod, cu_seqlens)

    if cache_params is not None:
        cache_params.conv_states[mod.layer_idx] = F.pad(
            mixed_qkv.transpose(1, 2).contiguous(), (mod.conv_kernel_size - mixed_qkv.shape[1], 0))
    mixed_qkv = _run_qwen3_5_causal_conv1d(mixed_qkv, conv_weight, conv_bias, mod.activation, cu_seqlens,
                                           causal_conv1d_fn)
    if mixed_qkv.dim() == 2:
        mixed_qkv = mixed_qkv.unsqueeze(0)
    if mixed_qkv.dim() != 3:
        raise ValueError(f'Unexpected conv output dims: {tuple(mixed_qkv.shape)}')

    local_key_dim = local_num_k_heads * mod.head_k_dim
    local_value_dim = local_num_v_heads * mod.head_v_dim
    query, key, value = torch.split(mixed_qkv, [local_key_dim, local_key_dim, local_value_dim], dim=-1)
    query = query.reshape(batch_size, query.shape[1], local_num_k_heads, mod.head_k_dim)
    key = key.reshape(batch_size, key.shape[1], local_num_k_heads, mod.head_k_dim)
    value = value.reshape(batch_size, value.shape[1], local_num_v_heads, mod.head_v_dim)

    beta = b.sigmoid()
    head_slice = slice(sp_rank * local_num_v_heads, (sp_rank + 1) * local_num_v_heads) if sp_enabled else slice(None)
    g = -mod.A_log[head_slice].float().exp() * F.softplus(a.float() + mod.dt_bias[head_slice])

    if local_num_v_heads // local_num_k_heads > 1:
        repeat = local_num_v_heads // local_num_k_heads
        query = query.repeat_interleave(repeat, dim=2)
        key = key.repeat_interleave(repeat, dim=2)

    chunk_kwargs = {
        'g': g,
        'beta': beta,
        'initial_state': None,
        'output_final_state': cache_params is not None,
        'use_qk_l2norm_in_kernel': True,
    }
    # transformers==5.2 torch_chunk_gated_delta_rule has no **kwargs, and later torch fallbacks ignore cu_seqlens.
    if cu_seqlens is not None and selected_chunk_gated_delta_rule is chunk_gated_delta_rule:
        chunk_kwargs['cu_seqlens'] = cu_seqlens
    core_attn_out, last_recurrent_state = selected_chunk_gated_delta_rule(query, key, value, **chunk_kwargs)

    if cache_params is not None:
        cache_params.recurrent_states[mod.layer_idx] = last_recurrent_state

    if sp_enabled:
        core_attn_out = head_to_seq_shard(core_attn_out)
    core_attn_out = mod.norm(core_attn_out.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim))
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, local_value_dim if not sp_enabled else mod.value_dim)
    return mod.out_proj(core_attn_out)


_QWEN3_5_KEEP_IN_FP32_MODULES = ('linear_attn.A_log', 'linear_attn.norm.weight')
_QWEN3_5_KEEP_IN_FP32_MODULES_LOCK = RLock()


def _get_qwen3_5_keep_in_fp32_modules(model_dir: str, config: PretrainedConfig, model_kwargs=None) -> Tuple[str, ...]:
    from safetensors import safe_open
    from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

    model_kwargs = model_kwargs or {}
    explicit_filename = getattr(config, 'transformers_weights', None)
    if any(model_kwargs.get(name) is not None
           for name in ('state_dict', 'gguf_file',
                        'key_mapping')) or (explicit_filename is None and model_kwargs.get('use_safetensors') is False):
        return ()

    text_config = getattr(config, 'text_config', config)
    layer_types = getattr(text_config, 'layer_types', None)
    if not isinstance(layer_types, (list, tuple)):
        return ()
    num_linear_attention_layers = sum(layer_type == 'linear_attention' for layer_type in layer_types)
    if num_linear_attention_layers == 0:
        return ()

    checkpoint_dir = os.path.abspath(os.path.join(model_dir, model_kwargs.get('subfolder') or ''))
    variant = model_kwargs.get('variant')

    def add_variant(filename: str) -> str:
        if variant is None:
            return filename
        path, extension = filename.rsplit('.', 1)
        return f'{path}.{variant}.{extension}'

    index_path = None
    checkpoint_path = None
    if explicit_filename is not None:
        if not isinstance(explicit_filename, str):
            return ()
        archive_path = os.path.abspath(os.path.join(checkpoint_dir, explicit_filename))
        try:
            contained = os.path.commonpath([checkpoint_dir, archive_path]) == checkpoint_dir
        except ValueError:
            contained = False
        if not contained:
            return ()
        if explicit_filename.endswith('.safetensors.index.json'):
            index_path = archive_path
        elif explicit_filename.endswith('.safetensors'):
            checkpoint_path = archive_path
        else:
            return ()
    else:
        checkpoint_path = os.path.join(checkpoint_dir, add_variant(SAFE_WEIGHTS_NAME))
        index_path = os.path.join(checkpoint_dir, add_variant(SAFE_WEIGHTS_INDEX_NAME))
    target_dtypes = {name: [] for name in _QWEN3_5_KEEP_IN_FP32_MODULES}

    try:
        if checkpoint_path is not None and os.path.isfile(checkpoint_path):
            with safe_open(checkpoint_path, framework='pt', device='cpu') as tensors:
                for key in tensors.keys():
                    for name in _QWEN3_5_KEEP_IN_FP32_MODULES:
                        if key.endswith(name):
                            target_dtypes[name].append(tensors.get_slice(key).get_dtype())
                            break
        elif index_path is not None and os.path.isfile(index_path):
            import json
            with open(index_path, 'r', encoding='utf-8') as f:
                weight_map = json.load(f)['weight_map']
            targets_by_shard = {}
            for key, shard in weight_map.items():
                for name in _QWEN3_5_KEEP_IN_FP32_MODULES:
                    if key.endswith(name):
                        targets_by_shard.setdefault(shard, []).append((name, key))
                        break
            for shard, targets in targets_by_shard.items():
                shard_path = os.path.abspath(os.path.join(checkpoint_dir, shard))
                if os.path.commonpath([checkpoint_dir, shard_path]) != checkpoint_dir:
                    raise ValueError(f'Checkpoint shard must stay inside the model directory: {shard}')
                with safe_open(shard_path, framework='pt', device='cpu') as tensors:
                    for name, key in targets:
                        target_dtypes[name].append(tensors.get_slice(key).get_dtype())
        else:
            return ()
    except Exception as error:
        logger.debug('Unable to inspect Qwen3.5 checkpoint dtypes in %s: %s', checkpoint_dir, error)
        return ()

    return tuple(name for name, dtypes in target_dtypes.items()
                 if len(dtypes) == num_linear_attention_layers and set(dtypes) == {'F32'})


@contextmanager
def _patch_qwen3_5_keep_in_fp32_modules(model_cls: Type[PreTrainedModel], keep_in_fp32_modules: Tuple[str, ...]):
    attr_name = '_keep_in_fp32_modules_strict'
    with _QWEN3_5_KEEP_IN_FP32_MODULES_LOCK:
        if not keep_in_fp32_modules:
            yield
            return
        had_local_attr = attr_name in model_cls.__dict__
        original_value = model_cls.__dict__.get(attr_name)
        existing_modules = list(getattr(model_cls, attr_name, None) or [])
        setattr(model_cls, attr_name,
                existing_modules + [name for name in keep_in_fp32_modules if name not in existing_modules])
        try:
            yield
        finally:
            if had_local_attr:
                setattr(model_cls, attr_name, original_value)
            else:
                delattr(model_cls, attr_name)


def _disable_cudnn_sdpa_for_head_dim_256(config) -> None:
    """Avoid NaN query gradients from the cuDNN SDPA backward on head_dim=256 attention.

    These families use head_dim=256 in their full-attention layers. With an explicit mask and
    short sequences, cuDNN's backward returns NaN in grad_q while the forward, grad_k and grad_v
    stay finite, so the loss looks normal and training silently stops updating weights.
    See https://github.com/pytorch/pytorch/issues/206817.

    The flag must be process-wide rather than a scoped `sdpa_kernel`: gradient checkpointing
    recomputes the forward during backward and selects the backend again outside that scope.
    """
    text_config = getattr(config, 'text_config', config)
    if getattr(text_config, 'head_dim', None) != 256:
        return
    if torch.cuda.is_available() and torch.backends.cuda.cudnn_sdp_enabled():
        torch.backends.cuda.enable_cudnn_sdp(False)
        logger.info('Disabled the cuDNN SDPA backend: its backward produces NaN query gradients '
                    'for head_dim=256 attention with short sequences.')


def _patch_qwen3_5_linear_attention_sequence_parallel() -> None:
    gated_delta_net_specs = []
    class_specs = (
        ('transformers.models.qwen3_5.modeling_qwen3_5', 'Qwen3_5GatedDeltaNet'),
        ('transformers.models.qwen3_5_moe.modeling_qwen3_5_moe', 'Qwen3_5MoeGatedDeltaNet'),
        ('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextGatedDeltaNet'),
        ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextGatedDeltaNet'),
    )
    for module_name, class_name in class_specs:
        try:
            modeling_module = import_module(module_name)
            gated_delta_net_cls = getattr(modeling_module, class_name)
            apply_mask_to_padding_states = getattr(modeling_module, 'apply_mask_to_padding_states')
            torch_chunk_gated_delta_rule = getattr(modeling_module, 'torch_chunk_gated_delta_rule', None)
            gated_delta_net_specs.append(
                (gated_delta_net_cls, apply_mask_to_padding_states, torch_chunk_gated_delta_rule))
        except Exception:
            pass

    def patch_gated_delta_net(gated_delta_net_cls, apply_mask_to_padding_states, torch_chunk_gated_delta_rule):
        if getattr(gated_delta_net_cls, '_ms_swift_sp_linear_patched', False):
            return

        gated_delta_net_cls._apply_mask_to_padding_states = apply_mask_to_padding_states
        gated_delta_net_cls._swift_torch_chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        origin_forward = gated_delta_net_cls.forward
        parameters = inspect.signature(origin_forward).parameters

        def sp_linear_forward(
            mod,
            hidden_states: torch.Tensor,
            cache_params=None,
            cache_position=None,
            attention_mask: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            # A single sequence can carry degenerate varlen metadata [0, seq_len]. It does not need the Swift
            # padding-free kernels, which may be unavailable on platforms where the Transformers path still works.
            cu_seqlens = kwargs.get('cu_seq_lens_q')
            if not sequence_parallel.enabled() and not _has_multiple_sequences(cu_seqlens):
                kwargs = {}
                if 'cache_position' in parameters:
                    kwargs['cache_position'] = cache_position
                return origin_forward(
                    mod, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

            if int(sequence_parallel.rp_world_size or 1) > 1:
                requested_sp_size = int(sequence_parallel.world_size or 1)
                suggested_sp_size = int(sequence_parallel.sp_world_size or 1)
                raise NotImplementedError(
                    'Qwen3.5 linear attention sequence parallel does not support derived ring attention '
                    f'(sequence_parallel_size={requested_sp_size}, '
                    f'sp_world_size={sequence_parallel.sp_world_size}, '
                    f'rp_world_size={sequence_parallel.rp_world_size}). '
                    f'Please reduce --sequence_parallel_size to {suggested_sp_size} so that rp_world_size becomes 1.')

            # padding_free/packing or sp will all go through here
            return _run_qwen3_5_gated_delta_net_sequence_parallel_forward(
                mod,
                hidden_states,
                cache_params=cache_params,
                cache_position=cache_position,
                attention_mask=attention_mask,
                **kwargs,
            )

        gated_delta_net_cls.forward = sp_linear_forward
        gated_delta_net_cls._ms_swift_sp_linear_patched = True

    for gated_delta_net_cls, apply_mask_to_padding_states, torch_chunk_gated_delta_rule in gated_delta_net_specs:
        patch_gated_delta_net(gated_delta_net_cls, apply_mask_to_padding_states, torch_chunk_gated_delta_rule)


class Qwen3_5MoeLoader(Qwen3VLLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers import Qwen3_5MoeForConditionalGeneration, Qwen3_5MoePreTrainedModel
        self.auto_model_cls = self.auto_model_cls or Qwen3_5MoeForConditionalGeneration
        _patch_qwen3_5_linear_attention_sequence_parallel()
        _disable_cudnn_sdpa_for_head_dim_256(config)
        keep_in_fp32_modules = _get_qwen3_5_keep_in_fp32_modules(model_dir, config, model_kwargs)
        with _patch_qwen3_5_keep_in_fp32_modules(Qwen3_5MoePreTrainedModel, keep_in_fp32_modules):
            model = Qwen2VLLoader.get_model(self, model_dir, config, processor, model_kwargs)
        _register_qwen3_5_vision_kwargs_hook(model)
        return model


register_model(
    ModelMeta(
        MLLMModelType.qwen3_5_moe,
        [
            ModelGroup(
                [
                    Model('Qwen/Qwen3.5-35B-A3B-Base', 'Qwen/Qwen3.5-35B-A3B-Base'),
                    Model('Qwen/Qwen3.5-35B-A3B', 'Qwen/Qwen3.5-35B-A3B'),
                    Model('Qwen/Qwen3.5-122B-A10B', 'Qwen/Qwen3.5-122B-A10B'),
                    Model('Qwen/Qwen3.5-397B-A17B', 'Qwen/Qwen3.5-397B-A17B'),
                    # FP8
                    Model('Qwen/Qwen3.5-35B-A3B-FP8', 'Qwen/Qwen3.5-35B-A3B-FP8'),
                    Model('Qwen/Qwen3.5-122B-A10B-FP8', 'Qwen/Qwen3.5-122B-A10B-FP8'),
                    Model('Qwen/Qwen3.5-397B-A17B-FP8', 'Qwen/Qwen3.5-397B-A17B-FP8'),
                ],
                TemplateType.qwen3_5),
            ModelGroup([
                Model('Qwen/Qwen3.6-35B-A3B', 'Qwen/Qwen3.6-35B-A3B'),
                Model('Qwen/Qwen3.6-35B-A3B-FP8', 'Qwen/Qwen3.6-35B-A3B-FP8'),
            ], TemplateType.qwen3_5),
            ModelGroup([
                Model('Qwen/Qwen3.8-2.4T-A95B', 'Qwen/Qwen3.8-2.4T-A95B'),
                Model('Qwen/Qwen3.8-2.4T-A95B-FP8', 'Qwen/Qwen3.8-2.4T-A95B-FP8'),
            ], TemplateType.qwen3_8),
        ],
        Qwen3_5MoeLoader,
        model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen3_5MoeForConditionalGeneration'],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))


class Qwen3_5Loader(Qwen3VLLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5PreTrainedModel
        self.auto_model_cls = self.auto_model_cls or Qwen3_5ForConditionalGeneration
        _patch_qwen3_5_linear_attention_sequence_parallel()
        _disable_cudnn_sdpa_for_head_dim_256(config)
        keep_in_fp32_modules = _get_qwen3_5_keep_in_fp32_modules(model_dir, config, model_kwargs)
        with _patch_qwen3_5_keep_in_fp32_modules(Qwen3_5PreTrainedModel, keep_in_fp32_modules):
            model = Qwen2VLLoader.get_model(self, model_dir, config, processor, model_kwargs)
        _register_qwen3_5_vision_kwargs_hook(model)
        return model


register_model(
    ModelMeta(
        MLLMModelType.qwen3_5,
        [
            ModelGroup(
                [
                    Model('Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-0.8B'),
                    Model('Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-2B'),
                    Model('Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-4B'),
                    Model('Qwen/Qwen3.5-9B', 'Qwen/Qwen3.5-9B'),
                    Model('Qwen/Qwen3.5-27B', 'Qwen/Qwen3.5-27B'),
                    # FP8
                    Model('Qwen/Qwen3.5-27B-FP8', 'Qwen/Qwen3.5-27B-FP8'),
                    # base
                    Model('Qwen/Qwen3.5-0.8B-Base', 'Qwen/Qwen3.5-0.8B-Base'),
                    Model('Qwen/Qwen3.5-2B-Base', 'Qwen/Qwen3.5-2B-Base'),
                    Model('Qwen/Qwen3.5-4B-Base', 'Qwen/Qwen3.5-4B-Base'),
                    Model('Qwen/Qwen3.5-9B-Base', 'Qwen/Qwen3.5-9B-Base'),
                ],
                TemplateType.qwen3_5),
            ModelGroup([
                Model('Qwen/Qwen3.6-27B', 'Qwen/Qwen3.6-27B'),
                Model('Qwen/Qwen3.6-27B-FP8', 'Qwen/Qwen3.6-27B-FP8'),
            ], TemplateType.qwen3_5),
            ModelGroup([
                Model('Qwen/Qwen3.8-27B', 'Qwen/Qwen3.8-27B'),
                Model('Qwen/Qwen3.8-27B-FP8', 'Qwen/Qwen3.8-27B-FP8'),
            ], TemplateType.qwen3_8),
        ],
        Qwen3_5Loader,
        model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen3_5ForConditionalGeneration'],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))

register_model(
    ModelMeta(
        MLLMModelType.ovis_ocr2, [
            ModelGroup([
                Model('ATH-MaaS/OvisOCR2', 'ATH-MaaS/OvisOCR2'),
            ]),
        ],
        Qwen3_5Loader,
        template=TemplateType.ovis_ocr2,
        model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen3_5ForConditionalGeneration'],
        requires=['transformers>=5.2.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision']))


class _HostEmbeddingProxy(nn.Module):
    """Host-resident embedding table kept out of `nn.Parameter` so sharders never see it.

    Gathering into a pinned staging buffer lets the device copy run asynchronously.
    """

    _fsdp2_skip_buffer_sync = True

    def __init__(self, host_embedding: nn.Embedding):
        super().__init__()
        object.__setattr__(self, '_host_embedding', host_embedding)
        object.__setattr__(self, '_staging', None)

    @property
    def weight(self):
        return self._host_embedding.weight

    def _staging_buffer(self, n: int, use_event: bool):
        table = self._host_embedding.weight
        buffer, event = self._staging or (None, None)
        if buffer is None or buffer.shape[0] < n:
            if event is not None:
                event.synchronize()  # an in-flight copy may still be reading the old buffer
            # Later training steps also write into buffers allocated during inference.
            with torch.inference_mode(False):
                buffer = torch.empty(n, table.shape[-1], dtype=table.dtype, pin_memory=torch.cuda.is_available())
            event = torch.cuda.Event() if use_event and buffer.is_pinned() else None
            object.__setattr__(self, '_staging', (buffer, event))
        return buffer[:n], event

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        table = self._host_embedding.weight
        # A CPU result must not alias the staging buffer reused by the next lookup.
        if table.device.type != 'cpu' or input_ids.device.type == 'cpu':
            return self._host_embedding(input_ids.to(table.device)).to(input_ids.device)
        ids = input_ids.detach().to('cpu', copy=False)
        # `torch.cuda.Event` only orders streams on CUDA devices.
        buffer, event = self._staging_buffer(ids.numel(), use_event=input_ids.device.type == 'cuda')
        if event is not None:
            event.synchronize()  # the previous asynchronous copy must land before refilling
        torch.index_select(table, 0, ids.reshape(-1).long(), out=buffer)
        rows = buffer.to(input_ids.device, non_blocking=event is not None)
        if event is not None:
            event.record()
        return rows.view(*input_ids.shape, table.shape[-1])

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # The table is not a registered Parameter, so save/export paths would silently drop it.
        weight = self._host_embedding.weight
        destination[prefix + 'weight'] = weight if keep_vars else weight.detach()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        # Full-model resume restores the unregistered table directly on CPU.
        key = prefix + 'weight'
        if key in state_dict:
            value = state_dict.pop(key)
            if value.shape != self.weight.shape:
                error_msgs.append(f'size mismatch for {key}: got {value.shape}, expected {self.weight.shape}')
            else:
                self.weight.copy_(value)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)


def _restore_qwen4_exp_ple_state_dict(model, state_dict):
    """Include host tables only after FSDP gathering, when saving a full model."""
    state_dict = dict(model.state_dict() if state_dict is None else state_dict)
    for name, module in model.named_modules():
        if isinstance(module, _HostEmbeddingProxy):
            key = f'{name}.weight'.replace('_checkpoint_wrapped_module.', '')
            state_dict[key] = module.weight.detach()
    return state_dict


def _iter_qwen4_exp_ple_ngram_modules(model: PreTrainedModel):
    language_model = getattr(getattr(model, 'model', None), 'language_model', None)
    if language_model is None or not hasattr(language_model, 'layers'):
        return
    for layer in language_model.layers:
        ple = getattr(layer, 'ple', None)
        if ple is None:
            continue
        ngram_mod = getattr(getattr(ple, 'ple_embedding', None), 'ngram_embedding', None)
        if isinstance(ngram_mod, nn.Embedding):
            yield ple, ngram_mod


def _qwen4_exp_ple_ngram_source_fingerprint(model_dir: str) -> str:
    import hashlib
    import json

    # The cache is derived from this checkpoint; track source metadata without
    # rereading the full (~96 GiB) PLE shards on every launch.
    manifest = {}
    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    for name in ('config.json', 'model.safetensors.index.json'):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            with open(path, 'rb') as f:
                manifest[name] = hashlib.sha256(f.read()).hexdigest()
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)['weight_map']
        shards = {filename for name, filename in weight_map.items() if '.ngram_embedding.' in name}
    else:
        shards = {'model.safetensors'}
    for name in sorted(shards):
        stat = os.stat(os.path.join(model_dir, name))
        manifest[name] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _qwen4_exp_single_ngram_module(model: PreTrainedModel):
    pairs = list(_iter_qwen4_exp_ple_ngram_modules(model))
    if len(pairs) > 1:
        raise ValueError('Qwen4Exp FSDP2 currently supports at most one PLE n-gram embedding table.')
    return pairs[0][1] if pairs else None


def _check_qwen4_exp_ple_ngram_cache(cache_path: str, fingerprint: str, expected_weight: torch.Tensor) -> None:
    """Validate from the safetensors header alone; the payload is not read."""
    from safetensors import safe_open

    with safe_open(cache_path, framework='pt', device='cpu') as f:
        if (f.metadata() or {}).get('source_fingerprint') != fingerprint:
            raise ValueError('Qwen4Exp PLE cache does not match the source checkpoint.')
        weight_slice = f.get_slice('weight')
        shape = tuple(weight_slice.get_shape())
        dtype = weight_slice.get_dtype()
    expected_dtype = {
        torch.bfloat16: 'BF16',
        torch.float16: 'F16',
        torch.float32: 'F32',
        torch.float64: 'F64',
    }.get(expected_weight.dtype)
    if shape != tuple(expected_weight.shape) or (expected_dtype is not None and dtype != expected_dtype):
        raise ValueError('Qwen4Exp PLE cache shape or dtype does not match the model.')


def _export_qwen4_exp_ple_ngram_cache(model: PreTrainedModel, cache_path: str, model_dir: str) -> None:
    import tempfile
    from safetensors import SafetensorError
    from safetensors.torch import save_file

    module = _qwen4_exp_single_ngram_module(model)
    if module is None:
        return
    weight = module.weight
    if weight.is_meta:
        raise ValueError('Cannot export a Qwen4Exp PLE cache from a meta tensor.')
    fingerprint = _qwen4_exp_ple_ngram_source_fingerprint(model_dir)
    if os.path.isfile(cache_path):
        try:
            _check_qwen4_exp_ple_ngram_cache(cache_path, fingerprint, weight)
            return
        except (OSError, ValueError, SafetensorError) as exc:
            logger.warning(f'Rebuilding invalid Qwen4Exp PLE cache: {exc}')
    cache_dir = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(cache_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix='.ple_ngram_', suffix='.safetensors', dir=cache_dir)
    os.close(fd)
    try:
        save_file({'weight': weight.detach().cpu().contiguous()},
                  tmp_path,
                  metadata={'source_fingerprint': fingerprint})
        _check_qwen4_exp_ple_ngram_cache(tmp_path, fingerprint, weight)
        os.replace(tmp_path, cache_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    logger.info(f'Exported Qwen4Exp PLE n-gram cache to {cache_path}')


def _sync_qwen4_exp_ple_ngram_cache(model: PreTrainedModel, model_dir: str) -> None:
    """Export the bf16 table once on rank 0, then load that cache on every rank."""
    if not is_dist() or get_dist_setting()[2] <= 1:
        return
    if not _parse_qwen4_exp_ple_cpu_offload():
        return  # the table stays on the accelerator; the cache would never be read
    import hashlib
    import torch.distributed as dist
    from modelscope.hub.utils.utils import get_cache_dir
    from safetensors import safe_open

    model_key = hashlib.sha256(os.path.realpath(model_dir).encode()).hexdigest()
    cache_path = os.path.join(get_cache_dir(), 'ms_swift', 'ple', model_key, 'ple_ngram_embedding.safetensors')
    if get_dist_setting()[1] == 0:
        _export_qwen4_exp_ple_ngram_cache(model, cache_path, model_dir)
    dist.barrier()

    module = _qwen4_exp_single_ngram_module(model)
    if module is None:
        return
    fingerprint = _qwen4_exp_ple_ngram_source_fingerprint(model_dir)
    _check_qwen4_exp_ple_ngram_cache(cache_path, fingerprint, module.weight)
    with safe_open(cache_path, framework='pt', device='cpu') as f:
        weight = f.get_tensor('weight')
    module.weight = nn.Parameter(weight, requires_grad=module.weight.requires_grad)
    logger.info(f'Loaded Qwen4Exp PLE n-gram embedding from cache: {cache_path}')


def _parse_qwen4_exp_ple_cpu_offload() -> bool:
    """Offload the Engram/PLE table to host memory; on by default.

    A host-resident table cannot receive gradients, so offloading freezes it -- including
    under full fine-tuning. Set `NGRAM_EMBEDDING_CPU_OFFLOAD=0` to keep the table trainable.
    """
    if 'NGRAM_EMBEDDING_CPU_OFFLOAD' in os.environ:
        return get_env_args('NGRAM_EMBEDDING_CPU_OFFLOAD', bool, True)
    if 'PLE_CPU_OFFLOAD' in os.environ:
        logger.warning_once('`PLE_CPU_OFFLOAD` is deprecated; use `NGRAM_EMBEDDING_CPU_OFFLOAD`.')
        return get_env_args('PLE_CPU_OFFLOAD', bool, True)
    return True


def _build_qwen4_exp_ple_offload_device_map(model: nn.Module, target_device: str) -> Optional[Dict[str, str]]:
    """Put the PLE table on CPU and every other weight on `target_device`.

    The two sets must be exclusive and cover all tensors, or `dispatch_model` leaves
    entries on `meta` or drags the table back to the accelerator.
    """
    ngram_ids = {id(mod) for _, mod in _iter_qwen4_exp_ple_ngram_modules(model)}
    cpu_paths = {name for name, mod in model.named_modules() if id(mod) in ngram_ids}
    if not cpu_paths:
        return None
    device_map: Dict[str, str] = {}

    def _walk(module: nn.Module, prefix: str = '') -> None:
        if prefix in cpu_paths:
            device_map[prefix] = 'cpu'
            return
        # `prefix=''` always has descendants to inspect; a named one only when it is
        # an ancestor of a CPU-placed table.
        if prefix and not any(path.startswith(f'{prefix}.') for path in cpu_paths):
            device_map[prefix] = target_device
            return
        for child_name, child in module.named_children():
            _walk(child, f'{prefix}.{child_name}' if prefix else child_name)
        for param_name, _ in module.named_parameters(recurse=False):
            device_map[f'{prefix}.{param_name}' if prefix else param_name] = target_device
        for buffer_name, _ in module.named_buffers(recurse=False):
            device_map[f'{prefix}.{buffer_name}' if prefix else buffer_name] = target_device

    _walk(model)
    return device_map


def _pin_qwen4_exp_ple_ngram_on_host(model: PreTrainedModel) -> None:
    """Move PLE tables to host memory so no sharder splits or all-gathers them.

    On by default; `NGRAM_EMBEDDING_CPU_OFFLOAD=0` keeps the table on the accelerator.
    """
    offload = _parse_qwen4_exp_ple_cpu_offload()

    pinned = kept = 0
    for ple, ngram_mod in _iter_qwen4_exp_ple_ngram_modules(model):
        weight = ngram_mod.weight
        if not offload:
            kept += 1
            continue
        if weight.device.type == 'meta':
            # A structure-only (dummy) model has no storage to move.
            continue
        if weight.dim() != 2:
            # Already flattened by a partitioner (e.g. DeepSpeed zero.Init).
            logger.warning('Skipping PLE host offload: the n-gram table was flattened by the partitioner.')
            continue
        if weight.requires_grad:
            weight.requires_grad_(False)
            logger.warning('NGRAM_EMBEDDING_CPU_OFFLOAD: the PLE n-gram table is offloaded to host CPU '
                           'and frozen, so it will not be trained.')
        if weight.device.type != 'cpu':
            ngram_mod.to('cpu')
        ple.ple_embedding.ngram_embedding = _HostEmbeddingProxy(ngram_mod)
        pinned += 1

    if pinned:
        logger.info('Pinned Qwen4Exp PLE n-gram embedding(s) on host CPU and excluded them from the '
                    'optimizer/sharding.')
    if kept:
        logger.info('NGRAM_EMBEDDING_CPU_OFFLOAD is disabled: the PLE n-gram table stays on the accelerator.')


def _patch_qwen4_exp_qsa_indexer_no_grad() -> None:
    """QSA indexer is not trained by the causal-LM loss; avoid autograd on its Python-loop forward."""
    # Modular expansion gives each model type its own class, so patch every family member.
    class_specs = (
        ('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextQSAIndexer'),
        ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextQSAIndexer'),
    )
    for module_name, class_name in class_specs:
        try:
            indexer_cls = getattr(import_module(module_name), class_name)
        except (ImportError, AttributeError):
            continue
        if getattr(indexer_cls.forward, '_ms_swift_no_grad_patched', False):
            continue
        forward = torch.no_grad()(indexer_cls.forward)
        forward._ms_swift_no_grad_patched = True
        indexer_cls.forward = forward


def _patch_qwen4_exp_fsdp2_loading(model_cls) -> None:
    """Keep non-main FSDP2 weights on meta until Accelerate distributes rank 0's state."""
    from transformers.distributed.utils import is_local_dist_rank_0
    from transformers.integrations import is_fsdp_enabled
    from transformers.modeling_utils import _load_parameter_into_model

    if getattr(model_cls, '_swift_fsdp2_loading_patched', False):
        return
    original_load = model_cls._load_pretrained_model
    original_move = model_cls._move_missing_keys_from_meta_to_device

    def defer_weights():
        return os.environ.get('FSDP_VERSION') == '2' and is_fsdp_enabled() and not is_local_dist_rank_0()

    @wraps(original_load)
    def load(model, state_dict, checkpoint_files, load_config, *args, **kwargs):
        if defer_weights() and not load_config.is_quantized:
            # Reuse from_pretrained's construction and finalization; only defer
            # checkpoint reads on peers, whose weights come from Accelerate.
            info, offload_index = original_load(model, {}, None, load_config, *args, **kwargs)
            info.missing_keys.clear()  # These weights are deferred, not missing from the checkpoint.
            return info, offload_index
        return original_load(model, state_dict, checkpoint_files, load_config, *args, **kwargs)

    @wraps(original_move)
    def move(model, missing_keys, device_map, device_mesh, hf_quantizer):
        if defer_weights() and hf_quantizer is None:
            # Transformers otherwise allocates a full CPU zero tensor for every
            # parameter. Buffers still need real storage for normal initialization.
            for name, buffer in model.named_buffers():
                _load_parameter_into_model(model, name, torch.zeros_like(buffer, device='cpu'))
            return
        return original_move(model, missing_keys, device_map, device_mesh, hf_quantizer)

    model_cls._load_pretrained_model = staticmethod(load)
    model_cls._move_missing_keys_from_meta_to_device = move
    model_cls._swift_fsdp2_loading_patched = True


def _patch_qwen4_exp_ple_input_ids(model) -> None:
    """Supply PLE ids for precomputed multimodal embeddings without reverse lookup."""
    if not getattr(model.config.text_config, 'ple_layer_ids', None):
        return
    core = model.model
    if getattr(core, '_swift_ple_input_ids_patched', False):
        return
    forward = core.forward
    if 'ple_input_ids' in inspect.signature(forward).parameters:
        return
    language_model = core.language_model
    # Scope the ids to one forward, including nested calls and exception cleanup.
    # Do not store batch tensors on the model or change Transformers globally.

    @wraps(getattr(language_model.reverse_embedding, '__func__', language_model.reverse_embedding))
    def _reverse_embedding(self, inputs_embeds):
        context = _QWEN4_EXP_PLE_INPUT_IDS.get()
        if context is not None and context[0] is self and context[1] is not None:
            return context[1]
        return self._swift_reverse_embedding(inputs_embeds)

    @wraps(getattr(forward, '__func__', forward))
    def _forward(self, *args, ple_input_ids=None, **kwargs):
        inputs_embeds = kwargs.get('inputs_embeds')
        if ple_input_ids is not None and inputs_embeds is not None:
            if ple_input_ids.shape != inputs_embeds.shape[:2]:
                raise ValueError('ple_input_ids must match the batch and sequence dimensions of inputs_embeds.')
        token = _QWEN4_EXP_PLE_INPUT_IDS.set((self.language_model, ple_input_ids))
        try:
            return self._swift_ple_forward(*args, **kwargs)
        finally:
            _QWEN4_EXP_PLE_INPUT_IDS.reset(token)

    language_model._swift_reverse_embedding = language_model.reverse_embedding
    language_model.reverse_embedding = MethodType(_reverse_embedding, language_model)
    core._swift_ple_forward = forward
    core.forward = MethodType(_forward, core)
    core._swift_ple_input_ids_patched = True


class Qwen4ExpLoader(Qwen3VLLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

        self.auto_model_cls = self.auto_model_cls or Qwen4ExpForConditionalGeneration
        _disable_cudnn_sdpa_for_head_dim_256(config)
        fsdp2 = (os.environ.get('ACCELERATE_USE_FSDP', '').lower() == 'true' and os.environ.get('FSDP_VERSION') == '2')
        if not fsdp2:
            ple_device_map = None
            dev_map = model_kwargs.get('device_map')
            # On a 96 GiB card the table alone would OOM the load, so place it on CPU before the
            # weights are read. 'auto' means model parallelism; leave that placement alone.
            if (not self.return_dummy_model and _parse_qwen4_exp_ple_cpu_offload() and isinstance(dev_map, str)
                    and dev_map.split(':')[0] in {'cuda', 'npu', 'musa', 'mps', 'xpu'}
                    and getattr(config, 'text_config', config).ple_layer_ids):
                from accelerate import init_empty_weights
                from accelerate.hooks import remove_hook_from_module

                with init_empty_weights():
                    ple_device_map = _build_qwen4_exp_ple_offload_device_map(self.auto_model_cls(config), dev_map)
            elif (dev_map == 'auto' and _parse_qwen4_exp_ple_cpu_offload()
                  and getattr(config, 'text_config', config).ple_layer_ids):
                logger.info("device_map='auto' (model parallelism): PLE placement is left to accelerate.")

            if ple_device_map is not None:
                model_kwargs = dict(model_kwargs, device_map=ple_device_map)
                _patch_qwen4_exp_qsa_indexer_no_grad()
            model = Qwen2VLLoader.get_model(self, model_dir, config, processor, model_kwargs)
            _patch_qwen4_exp_ple_input_ids(model)
            if ple_device_map is not None:
                # Dropping `hf_device_map` is load-bearing for full fine-tuning: Trainer then runs
                # `model.to(device)` and moves the table back to the accelerator.
                remove_hook_from_module(model, recurse=True)
                if hasattr(model, 'hf_device_map'):
                    delattr(model, 'hf_device_map')
                logger.info(f'Loaded the Qwen4 PLE n-gram table on CPU and the rest on {dev_map}.')
            return model
        from ..fsdp import apply_patch as apply_fsdp_patch

        apply_fsdp_patch()
        text_config = getattr(config, 'text_config', config)
        if len(getattr(text_config, 'ple_layer_ids', [])) > 1:
            raise ValueError('Qwen4Exp FSDP2 currently supports at most one PLE layer.')
        _patch_qwen3_5_linear_attention_sequence_parallel()
        _patch_qwen4_exp_qsa_indexer_no_grad()

        _patch_qwen4_exp_fsdp2_loading(self.auto_model_cls)
        # Keep the regular Transformers loading/initialization path on every rank.
        model = Qwen2VLLoader.get_model(self, model_dir, config, processor, model_kwargs)
        _patch_qwen4_exp_ple_input_ids(model)
        _sync_qwen4_exp_ple_ngram_cache(model, model_dir)
        # The tuner decides which parameters are trainable after loading. Only
        # then can frozen PLE tables be excluded from FSDP without changing full FT.
        return model


register_model(
    ModelMeta(
        MLLMModelType.qwen4_exp, [
            ModelGroup([
                Model('Qwen/Qwen3.8-Flash-Next', 'Qwen/Qwen3.8-Flash-Next'),
                Model('Qwen/Qwen3.8-Flash-Next-FP8', 'Qwen/Qwen3.8-Flash-Next-FP8'),
            ], TemplateType.qwen3_8),
        ],
        Qwen4ExpLoader,
        model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen4ExpForConditionalGeneration'],
        requires=['transformers>=5.16.0', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))


class Qwen4MoeLoader(Qwen4ExpLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

        self.auto_model_cls = self.auto_model_cls or Qwen4MoeForConditionalGeneration
        return super().get_model(model_dir, config, processor, model_kwargs)


register_model(
    ModelMeta(
        MLLMModelType.qwen4_moe, [
            ModelGroup([
                Model('Qwen/Qwen4-35B-A3B', 'Qwen/Qwen4-35B-A3B'),
                Model('Qwen/Qwen4-35B-A3B-FP8', 'Qwen/Qwen4-35B-A3B-FP8'),
            ], TemplateType.qwen4_moe),
        ],
        Qwen4MoeLoader,
        model_arch=ModelArch.qwen2_vl,
        architectures=['Qwen4MoeForConditionalGeneration'],
        additional_saved_files=['qwen4_detector.py', 'tokenizer-compat', 'video_preprocessor_config.json'],
        requires=['transformers>=5.26.0', 'qwen_vl_utils>=0.0.14', 'decord', 'tiktoken', 'xgrammar'],
        tags=['vision', 'video']))


def _read_num_eos_tokens(model_dir: str) -> int:
    import json
    sparse_info_path = os.path.join(model_dir, 'sparse_info.json')
    if not os.path.exists(sparse_info_path):
        return 0
    try:
        with open(sparse_info_path, 'r', encoding='utf-8') as f:
            return int(json.load(f).get('num_eos_tokens', 0))
    except (json.JSONDecodeError, ValueError, TypeError):
        return 0


def _register_embedding_pooling_hook(model: PreTrainedModel, num_eos_tokens: int):
    from swift.utils.torch_utils import get_last_valid_indices

    def _pooling_hook(module, args, kwargs, output):
        attention_mask = kwargs.get('attention_mask', None)
        hidden_states = output.last_hidden_state
        if attention_mask is None:
            last_indices = torch.tensor(
                hidden_states.shape[1] - 1, device=hidden_states.device).repeat(hidden_states.shape[0])
        else:
            last_indices = get_last_valid_indices(attention_mask)
        target_indices = last_indices - num_eos_tokens
        batch_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        embeddings = hidden_states[batch_indices, target_indices]
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return {'last_hidden_state': embeddings.contiguous()}

    model.register_forward_hook(_pooling_hook, with_kwargs=True)


class Qwen3_5EmbLoader(Qwen3_5Loader):

    def _check_qwen_vl_utils(self):
        os.environ.setdefault('IMAGE_MAX_TOKEN_NUM', '1800')
        os.environ.setdefault('FPS', '1')
        os.environ.setdefault('FPS_MAX_FRAMES', '64')
        super()._check_qwen_vl_utils()

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5PreTrainedModel
        self.auto_model_cls = self.auto_model_cls or Qwen3_5ForConditionalGeneration

        _patch_qwen3_5_linear_attention_sequence_parallel()
        _disable_cudnn_sdpa_for_head_dim_256(config)

        keep_in_fp32_modules = _get_qwen3_5_keep_in_fp32_modules(model_dir, config, model_kwargs)
        with _patch_qwen3_5_keep_in_fp32_modules(Qwen3_5PreTrainedModel, keep_in_fp32_modules):
            model = ModelLoader.get_model(self, model_dir, config, processor, model_kwargs)

        inner = getattr(model, 'model', None) or model
        visual = getattr(inner, 'visual', None)

        if visual is not None:
            patch_get_input_embeddings(visual, 'patch_embed')
            _compat_qwen3_vl_mixed_data(inner, processor)
        else:
            logger.debug('No visual module found. Skipping visual patches.')

        num_eos_tokens = _read_num_eos_tokens(model_dir)
        if num_eos_tokens > 0:
            _register_embedding_pooling_hook(model, num_eos_tokens)

        return model


def register_uembed_model():
    from vllm import ModelRegistry

    arch = 'UEmbedForConditionalGeneration'
    if arch in ModelRegistry.get_supported_archs():
        return

    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from vllm.model_executor.models.utils import WeightsMapper

    class UEmbedForConditionalGeneration(Qwen3_5ForConditionalGeneration):
        hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
            'language_model.': 'model.language_model.',
            'visual.': 'model.visual.',
        }) | Qwen3_5ForConditionalGeneration.hf_to_vllm_mapper

    ModelRegistry.register_model(arch, UEmbedForConditionalGeneration)


register_model(
    ModelMeta(
        MLLMModelType.qwen3_5_emb, [
            ModelGroup([
                Model('iic/UEmbed-2B', 'iic/UEmbed-2B'),
            ]),
        ],
        Qwen3_5EmbLoader,
        template=TemplateType.qwen3_5_emb,
        model_arch=ModelArch.qwen3_5,
        architectures=['Qwen3_5ForConditionalGeneration'],
        additional_saved_files=['sparse_info.json', 'sparse_weights.pt'],
        requires=['transformers>=5.0.0.dev', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))


class WeMMEmbeddingLoader(Qwen3_5EmbLoader):

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        self.auto_model_cls = self.auto_model_cls or AutoModel
        model = Qwen3_5EmbLoader.get_model(self, model_dir, config, processor, model_kwargs)
        model.config.architectures = ['Qwen3_5ForConditionalGeneration']

        inner = getattr(model, 'model', None) or model
        visual = getattr(inner, 'visual', None)

        if visual is not None:
            _deepspeed_forward = inner.forward.__func__
            _original_forward = inner.origin_forward.__func__

            def _wemm_forward(self, *args, **kwargs):
                if kwargs.get('input_ids') is None and kwargs.get('inputs_embeds') is not None:
                    return _original_forward(self, *args, **kwargs)
                return _deepspeed_forward(self, *args, **kwargs)

            inner.forward = MethodType(_wemm_forward, inner)

        @wraps(type(model).forward)
        def _embedding_forward(self, *args, **kwargs):
            embeddings = self.embedding(*args, **kwargs)
            return {'last_hidden_state': embeddings.contiguous()}

        patch_module_forward(model, _embedding_forward)

        _original_save_pretrained = model.save_pretrained

        def _save_pretrained(*args, **kwargs):
            result = _original_save_pretrained(*args, **kwargs)
            model.config.architectures = ['Qwen3_5ForConditionalGeneration']
            import json
            if len(args) > 1:
                save_dir = args[1]
            else:
                save_dir = kwargs.get('save_directory') or kwargs.get('output_dir')
                if save_dir is None and args:
                    save_dir = args[0]
            if save_dir:
                config_path = os.path.join(str(save_dir), 'config.json')
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        saved_config = json.load(f)
                    saved_config['architectures'] = ['Qwen3_5ForConditionalGeneration']
                    with open(config_path, 'w') as f:
                        json.dump(saved_config, f, indent=2, ensure_ascii=False)
            return result

        model.save_pretrained = _save_pretrained

        return model


register_model(
    ModelMeta(
        MLLMModelType.wemm_embedding, [
            ModelGroup([
                Model('Tencent-Hunyuan/WeMM-Embedding-2B', 'tencent/WeMM-Embedding-2B'),
                Model('Tencent-Hunyuan/WeMM-Embedding-4B', 'tencent/WeMM-Embedding-4B'),
                Model('Tencent-Hunyuan/WeMM-Embedding-9B', 'tencent/WeMM-Embedding-9B'),
            ]),
        ],
        WeMMEmbeddingLoader,
        template=TemplateType.wemm_embedding,
        model_arch=ModelArch.wemm_embedding,
        architectures=['WeMMEmbedding', 'Qwen3_5ForConditionalGeneration'],
        requires=['transformers>=5.0.0.dev', 'qwen_vl_utils>0.0.14', 'decord'],
        tags=['vision', 'video', 'embedding']))


class Qwen2_5OmniLoader(ModelLoader):

    def _check_qwen_omni_utils(self):
        try:
            qwen_omni_utils_version = importlib.metadata.version('qwen_omni_utils')
        except importlib.metadata.PackageNotFoundError:
            raise importlib.metadata.PackageNotFoundError(
                "The 'qwen_omni_utils' distribution was not found and is required by this application.")
        if version.parse(qwen_omni_utils_version) >= version.parse('0.0.9'):
            compat_qwen_vl_utils(image_patch_size=14)

    def get_config(self, model_dir):
        self._check_qwen_omni_utils()
        enable_audio_output = get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)
        config = super().get_config(model_dir)
        if enable_audio_output is not None:
            config.enable_audio_output = enable_audio_output
        return config

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Qwen2_5OmniForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen2_5OmniForConditionalGeneration
        model = super().get_model(model_dir, *args, **kwargs)
        base_model = model.model if 'AWQ' in model.__class__.__name__ else model
        use_submodel_func(base_model, 'thinker')
        base_model.config.keys_to_ignore_at_inference += ['hidden_states', 'attention_mask']
        base_model.config.talker_config.pad_token_id = None
        patch_get_input_embeddings(get_nested_submodule(base_model.thinker, 'visual'), 'patch_embed')
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        from qwen_omni_utils import vision_process
        from transformers import Qwen2_5OmniProcessor
        processor = Qwen2_5OmniProcessor.from_pretrained(model_dir, trust_remote_code=True)
        global_vars = patch_qwen_vl_utils(vision_process)
        processor.global_vars = global_vars
        return processor


register_model(
    ModelMeta(
        MLLMModelType.qwen2_5_omni,
        [
            ModelGroup([
                Model('Qwen/Qwen2.5-Omni-3B', 'Qwen/Qwen2.5-Omni-3B'),
                Model('Qwen/Qwen2.5-Omni-7B', 'Qwen/Qwen2.5-Omni-7B'),
            ], TemplateType.qwen2_5_omni),
        ],
        Qwen2_5OmniLoader,
        model_arch=ModelArch.qwen2_5_omni,
        architectures=['Qwen2_5OmniModel', 'Qwen2_5OmniForConditionalGeneration'],
        requires=['transformers>=4.50', 'soundfile', 'qwen_omni_utils', 'decord'],
        tags=['vision', 'video', 'audio'],
        additional_saved_files=['spk_dict.pt'],
        ignore_patterns=[],
    ))


def _get_qwen3_omni_output_cls():
    try:
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerCausalLMOutputWithPast
    except ImportError:
        # transformers>=5.23 drops rope_deltas from ModelOutput (huggingface/transformers#50153).
        from transformers.modeling_outputs import MoeCausalLMOutputWithPast
        return MoeCausalLMOutputWithPast
    return Qwen3OmniMoeThinkerCausalLMOutputWithPast


def _compat_qwen3_omni_mixed_data(model, processor):
    if hasattr(model, 'origin_forward'):
        return
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import can_return_tuple, load_balancing_loss_func
    output_cls = _get_qwen3_omni_output_cls()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        input_features=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        feature_attention_mask=None,
        audio_feature_lengths=None,
        position_ids=None,
        past_key_values=None,
        cache=None,
        inputs_embeds=None,
        rope_deltas=None,
        labels=None,
        use_cache=None,
        output_router_logits: Optional[bool] = None,
        use_audio_in_video=None,
        cache_position=None,
        video_second_per_grid=None,
        **kwargs,
    ) -> Union[tuple, output_cls]:
        # transformers>=5.24 renames `past_key_values` to `cache` (huggingface/transformers#50585).
        if past_key_values is None:
            past_key_values = cache
        if not is_deepspeed_enabled():
            origin_kwargs = dict(
                input_ids=input_ids,
                input_features=input_features,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_router_logits=output_router_logits,
                use_audio_in_video=use_audio_in_video,
                cache_position=cache_position,
                video_second_per_grid=video_second_per_grid,
                **kwargs,
            )
            if origin_accepts_rope_deltas:
                origin_kwargs['rope_deltas'] = rope_deltas
            return self.origin_forward(**origin_kwargs)
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits)

        inputs_embeds, visual_pos_masks, visual_embeds_multiscale = _forward_qwen3_vl_or_qwen3_omni(
            self, processor, input_ids, inputs_embeds, pixel_values, pixel_values_videos, image_grid_thw,
            video_grid_thw)

        if input_features is None:
            audio_tower = get_nested_submodule(self, 'audio_tower')
            input_features = input_ids.new_zeros([1, 128, 128], dtype=audio_tower.dtype)
            feature_attention_mask = input_ids.new_ones([1, 128], dtype=torch.bool)
            audio_res = self.get_audio_features(input_features, feature_attention_mask)
            if hasattr(audio_res, 'last_hidden_state'):
                audio_embeds = audio_res.last_hidden_state
            else:
                audio_embeds = audio_res
            inputs_embeds = inputs_embeds + audio_embeds.mean() * 0.
        else:
            audio_res = self.get_audio_features(input_features, feature_attention_mask)
            if hasattr(audio_res, 'last_hidden_state'):
                audio_embeds = audio_res.last_hidden_state
            else:
                audio_embeds = audio_res
            audio_mask = (input_ids == self.config.audio_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            audio_embeds = audio_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_embeds)

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None

        if attention_mask is not None and position_ids is None:
            rope_deltas = getattr(self, 'rope_deltas', None)
            if (cache_position is None or (cache_position is not None and cache_position[0] == 0)
                    or rope_deltas is None):
                delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask,
                    use_audio_in_video,
                    audio_feature_lengths,
                    video_second_per_grid,
                )
                rope_deltas = rope_deltas - delta0
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length = input_ids.shape
                delta = cache_position[0] + rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=input_ids.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        model_kwargs = dict(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            **kwargs,
        )
        # transformers>=5.23 nests the text model under `.language_model`. Its `ThinkerModel` would re-merge
        # the (already merged) inputs_embeds and forward deepstack kwargs twice, so call the text model directly.
        language_model = getattr(self.model, 'language_model', None)
        if language_model is not None:
            outputs = language_model(
                deepstack_visual_embeds=visual_embeds_multiscale, visual_pos_masks=visual_pos_masks, **model_kwargs)
        else:
            outputs = self.model(
                deepstack_visual_embeds=visual_embeds_multiscale, visual_pos_masks=visual_pos_masks, **model_kwargs)

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.get_text_config().vocab_size)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss += self.config.text_config.router_aux_loss_coef * aux_loss.to(
                    loss.device)  # make sure to reside in the same device

        output_kwargs = dict(
            loss=loss,
            logits=logits,
            aux_loss=aux_loss,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            **_output_cache_kwarg(output_cls, _get_output_cache(outputs)),
        )
        if 'rope_deltas' in getattr(output_cls, '__dataclass_fields__', {}):
            output_kwargs['rope_deltas'] = self.rope_deltas
        return output_cls(**output_kwargs)

    model.origin_forward = model.forward
    origin_accepts_rope_deltas = 'rope_deltas' in inspect.signature(model.origin_forward).parameters
    model.forward = MethodType(forward, model)
    _patch_deepstack_process(getattr(model.model, 'language_model', model.model))


class Qwen3OmniLoader(ModelLoader):

    def _check_qwen_omni_utils(self):
        require_version('qwen_omni_utils>=0.0.9')
        compat_qwen_vl_utils(image_patch_size=16)

    def get_config(self, model_dir: str):
        self._check_qwen_omni_utils()
        config = super().get_config(model_dir)
        enable_audio_output = get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)
        if enable_audio_output is not None:
            config.enable_audio_output = enable_audio_output
        return config

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from transformers import Qwen3OmniMoeForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen3OmniMoeForConditionalGeneration
        Qwen3OmniMoeForConditionalGeneration._no_split_modules.append('Qwen3OmniMoeThinkerTextDecoderLayer')
        model = super().get_model(model_dir, config, processor, model_kwargs)
        _compat_qwen3_omni_mixed_data(model.thinker, processor)
        base_model = model.model if 'AWQ' in model.__class__.__name__ else model
        use_submodel_func(base_model, 'thinker')
        base_model.config.keys_to_ignore_at_inference += ['hidden_states', 'attention_mask']
        base_model.config.talker_config.pad_token_id = None
        patch_get_input_embeddings(get_nested_submodule(base_model.thinker, 'visual'), 'patch_embed')
        patch_get_input_embeddings(get_nested_submodule(base_model.thinker, 'audio_tower'), 'conv_out')
        return model

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        from qwen_omni_utils import vision_process
        from transformers import Qwen3OmniMoeProcessor
        processor = Qwen3OmniMoeProcessor.from_pretrained(model_dir, trust_remote_code=True)
        config.thinker_config.audio_token_id = processor.tokenizer.encode('<|audio_pad|>')[0]
        global_vars = patch_qwen_vl_utils(vision_process)
        processor.global_vars = global_vars
        return processor


register_model(
    ModelMeta(
        MLLMModelType.qwen3_omni_moe,
        [
            ModelGroup([
                Model('Qwen/Qwen3-Omni-30B-A3B-Instruct', 'Qwen/Qwen3-Omni-30B-A3B-Instruct'),
                Model('Qwen/Qwen3-Omni-30B-A3B-Thinking', 'Qwen/Qwen3-Omni-30B-A3B-Thinking'),
                Model('Qwen/Qwen3-Omni-30B-A3B-Captioner', 'Qwen/Qwen3-Omni-30B-A3B-Captioner'),
            ], TemplateType.qwen3_omni)
        ],
        Qwen3OmniLoader,
        model_arch=ModelArch.qwen3_omni,
        architectures=['Qwen3OmniMoeForConditionalGeneration'],
        requires=['transformers>=4.57.dev0', 'soundfile', 'decord', 'qwen_omni_utils>=0.0.9'],
        tags=['vision', 'video', 'audio'],
    ))


class Qwen3ASRLoader(ModelLoader):

    def get_config(self, model_dir: str):
        import qwen_asr
        return super().get_config(model_dir)

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        self.auto_model_cls = self.auto_model_cls or AutoModel
        model = super().get_model(model_dir, config, processor, model_kwargs)
        use_submodel_func(model, 'thinker')
        return model


register_model(
    ModelMeta(
        MLLMModelType.qwen3_asr,
        [
            ModelGroup([
                Model('Qwen/Qwen3-ASR-1.7B', 'Qwen/Qwen3-ASR-1.7B'),
                Model('Qwen/Qwen3-ASR-0.6B', 'Qwen/Qwen3-ASR-0.6B'),
            ], TemplateType.qwen3_asr)
        ],
        Qwen3ASRLoader,
        model_arch=ModelArch.qwen3_asr,
        architectures=['Qwen3ASRForConditionalGeneration'],
        requires=['qwen-asr', 'transformers==4.57.6'],
        tags=['audio'],
    ))


def _patch_qwen3_tts_forward(model):
    """Patch model.forward to implement Qwen3-TTS dual-channel training logic."""

    def tts_forward(self,
                    input_ids=None,
                    attention_mask=None,
                    speaker_embedding=None,
                    text_embedding_mask=None,
                    codec_embedding_mask=None,
                    codec_0_labels=None,
                    codec_ids=None,
                    codec_mask=None,
                    **kwargs):

        # Separate dual-channel input_ids
        input_text_ids = input_ids[:, :, 0]
        input_codec_ids = input_ids[:, :, 1]

        # Build text and codec embeddings
        input_text_embedding = self.talker.text_projection(
            self.talker.model.text_embedding(input_text_ids)) * text_embedding_mask
        input_codec_embedding = self.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
        # Inject speaker embedding at position 6
        input_codec_embedding[:, 6, :] = speaker_embedding

        # Sum text and codec embeddings
        input_embeddings = input_text_embedding + input_codec_embedding

        # Add sub-talker codec embeddings (layers 1-15)
        for i in range(1, 16):
            codec_i_embedding = self.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
            codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
            input_embeddings = input_embeddings + codec_i_embedding

        outputs = self.talker(
            inputs_embeds=input_embeddings,
            attention_mask=attention_mask,
            labels=codec_0_labels,
            output_hidden_states=True,
        )

        # Compute sub_talker_loss from hidden states at codec positions
        hidden_states = outputs.hidden_states[0][-1][:, :-1, :]
        talker_hidden_states = hidden_states[codec_mask[:, 1:]]
        talker_codec_ids = codec_ids[codec_mask]

        sub_talker_logits, _ = self.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
        sub_talker_loss = F.cross_entropy(
            sub_talker_logits.reshape(-1, sub_talker_logits.shape[-1]).float(),
            talker_codec_ids[:, 1:].reshape(-1).to(sub_talker_logits.device),
        )

        outputs['loss'] = outputs.loss + 0.3 * sub_talker_loss

        return outputs

    model.forward = MethodType(tts_forward, model)


class Qwen3TTSLoader(ModelLoader):

    def get_config(self, model_dir: str):
        from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration, Qwen3TTSProcessor
        from transformers import AutoProcessor
        AutoConfig.register('qwen3_tts', Qwen3TTSConfig)
        AutoModel.register(Qwen3TTSConfig, Qwen3TTSForConditionalGeneration)
        AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor)

        return super().get_config(model_dir)

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        self.auto_model_cls = self.auto_model_cls or AutoModel
        model = super().get_model(model_dir, config, processor, model_kwargs)
        # Redirect gradient_checkpointing and get_input_embeddings to talker
        use_submodel_func(model, 'talker', func_list=['get_input_embeddings', 'gradient_checkpointing_enable'])
        if model.speaker_encoder is not None:
            # Freeze speaker_encoder (only talker is trained)
            for param in model.speaker_encoder.parameters():
                param.requires_grad = False
        # Patch forward for TTS dual-channel training
        _patch_qwen3_tts_forward(model)
        from qwen_tts import Qwen3TTSTokenizer
        tokenizer_path = get_env_args('tts_tokenizer_path', str, 'Qwen/Qwen3-TTS-Tokenizer-12Hz')
        tokenizer_path = safe_snapshot_download(tokenizer_path)
        processor.tts_tokenizer = Qwen3TTSTokenizer.from_pretrained(tokenizer_path, device_map='cpu')
        model.config = config
        return model


register_model(
    ModelMeta(
        MLLMModelType.qwen3_tts,
        [
            ModelGroup([
                Model('Qwen/Qwen3-TTS-12Hz-1.7B-Base', 'Qwen/Qwen3-TTS-12Hz-1.7B-Base'),
                Model('Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice', 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'),
                Model('Qwen/Qwen3-TTS-12Hz-0.6B-Base', 'Qwen/Qwen3-TTS-12Hz-0.6B-Base'),
                Model('Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice', 'Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice'),
            ], TemplateType.qwen3_tts)
        ],
        Qwen3TTSLoader,
        model_arch=ModelArch.qwen3_tts,
        architectures=['Qwen3TTSForConditionalGeneration'],
        requires=['qwen-tts', 'transformers<5'],
        tags=['audio', 'tts'],
    ))


class MidashengLMLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, *args, **kwargs)
        model.audio_encoder.float()
        patch_output_clone(model.decoder.model.embed_tokens)
        return model


register_model(
    ModelMeta(
        MLLMModelType.midashenglm,
        [ModelGroup([
            Model('mispeech/midashenglm-7b', 'mispeech/midashenglm-7b'),
        ], TemplateType.midashenglm)],
        MidashengLMLoader,
        model_arch=ModelArch.midashenglm,
        architectures=['MiDashengLMModel'],
        requires=['transformers>=4.52', 'soundfile'],
        tags=['audio'],
    ))


class Qwen2AudioLoader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        from transformers import Qwen2AudioForConditionalGeneration
        self.auto_model_cls = self.auto_model_cls or Qwen2AudioForConditionalGeneration
        return super().get_model(model_dir, *args, **kwargs)


register_model(
    ModelMeta(
        MLLMModelType.qwen2_audio,
        [
            ModelGroup([
                Model('Qwen/Qwen2-Audio-7B-Instruct', 'Qwen/Qwen2-Audio-7B-Instruct'),
                Model('Qwen/Qwen2-Audio-7B', 'Qwen/Qwen2-Audio-7B'),
            ], TemplateType.qwen2_audio),
        ],
        Qwen2AudioLoader,
        model_arch=ModelArch.qwen2_audio,
        architectures=['Qwen2AudioForConditionalGeneration'],
        requires=['transformers>=4.45,<4.49', 'librosa'],
        tags=['audio'],
    ))


class OvisLoader(ModelLoader):

    def get_processor(self, model_dir, config) -> Processor:
        self.auto_tokenizer_cls = AutoTokenizer
        return super().get_processor(model_dir, config)

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        self.attn_impl_keys = ['llm_attn_implementation']
        model = super().get_model(model_dir, *args, **kwargs)
        model.visual_tokenizer.to(model.dtype)
        model.vte.to(model.dtype)

        model.generation_config.cache_implementation = None
        func_list = ['generate', 'forward', 'get_input_embeddings']
        use_submodel_func(model, 'llm', func_list)
        embedding = model.get_input_embeddings()
        patch_output_clone(embedding)
        if hasattr(model.visual_tokenizer, 'backbone'):
            backbone = model.visual_tokenizer.backbone
            if hasattr(backbone, 'vision_model'):
                patch_get_input_embeddings(model.visual_tokenizer, 'backbone.vision_model.embeddings')
            elif hasattr(backbone, 'preprocessor'):
                patch_get_input_embeddings(model.visual_tokenizer, 'backbone.preprocessor.patchifier')
        try:
            # fix device_map
            from transformers.cache_utils import HybridCache

            def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args,
                       **kwargs) -> Tuple[torch.Tensor]:
                self.key_cache[layer_idx] = self.key_cache[layer_idx].to(key_states.device)
                self.value_cache[layer_idx] = self.value_cache[layer_idx].to(value_states.device)
                return self._update_origin(key_states, value_states, layer_idx, *args, **kwargs)

            if not hasattr(HybridCache, '_update_origin'):
                HybridCache._update_origin = HybridCache.update
                HybridCache.update = update
        except ImportError:
            pass
        return model


register_model(
    ModelMeta(
        MLLMModelType.ovis1_6,
        [
            ModelGroup([
                Model('AIDC-AI/Ovis1.6-Gemma2-9B', 'AIDC-AI/Ovis1.6-Gemma2-9B'),
                Model('AIDC-AI/Ovis1.6-Gemma2-9B-GPTQ-Int4', 'AIDC-AI/Ovis1.6-Gemma2-9B-GPTQ-Int4'),
                Model('AIDC-AI/Ovis1.6-Gemma2-27B', 'AIDC-AI/Ovis1.6-Gemma2-27B'),
            ],
                       TemplateType.ovis1_6,
                       requires=['transformers>=4.42']),
            ModelGroup([
                Model('AIDC-AI/Ovis1.6-Llama3.2-3B', 'AIDC-AI/Ovis1.6-Llama3.2-3B'),
            ], TemplateType.ovis1_6_llama3),
        ],
        OvisLoader,
        model_arch=ModelArch.ovis,
        architectures=['Ovis'],
        tags=['vision'],
    ))

register_model(
    ModelMeta(
        MLLMModelType.ovis2,
        [
            ModelGroup([
                Model('AIDC-AI/Ovis2-1B', 'AIDC-AI/Ovis2-1B'),
                Model('AIDC-AI/Ovis2-2B', 'AIDC-AI/Ovis2-2B'),
                Model('AIDC-AI/Ovis2-4B', 'AIDC-AI/Ovis2-4B'),
                Model('AIDC-AI/Ovis2-8B', 'AIDC-AI/Ovis2-8B'),
                Model('AIDC-AI/Ovis2-16B', 'AIDC-AI/Ovis2-16B'),
                Model('AIDC-AI/Ovis2-34B', 'AIDC-AI/Ovis2-34B'),
            ]),
        ],
        OvisLoader,
        template=TemplateType.ovis2,
        model_arch=ModelArch.ovis,
        architectures=['Ovis'],
        tags=['vision'],
        requires=['transformers>=4.46.2', 'moviepy<2'],
    ))


class Ovis2_5Loader(ModelLoader):

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        model = super().get_model(model_dir, *args, **kwargs)
        model.visual_tokenizer.to(model.dtype)
        model.vte.to(model.dtype)

        func_list = ['generate', 'forward', 'get_input_embeddings']
        use_submodel_func(model, 'llm', func_list)
        embedding = model.get_input_embeddings()
        patch_output_clone(embedding)
        patch_get_input_embeddings(model.visual_tokenizer.vit, 'vision_model.embeddings.patch_embedding')
        return model


register_model(
    ModelMeta(
        MLLMModelType.ovis2_5,
        [
            ModelGroup([
                Model('AIDC-AI/Ovis2.5-2B', 'AIDC-AI/Ovis2.5-2B'),
                Model('AIDC-AI/Ovis2.5-9B', 'AIDC-AI/Ovis2.5-9B'),
            ]),
        ],
        Ovis2_5Loader,
        template=TemplateType.ovis2_5,
        model_arch=ModelArch.ovis2_5,
        architectures=['Ovis2_5'],
        tags=['vision'],
        requires=['transformers>=4.46.2', 'moviepy<2'],
    ))

register_model(
    ModelMeta(
        RMModelType.qwen2_reward,
        [
            ModelGroup([
                Model('Qwen/Qwen2-Math-RM-72B', 'Qwen/Qwen2-Math-RM-72B'),
            ], TemplateType.qwen),
            ModelGroup([
                Model('Qwen/Qwen2.5-Math-RM-72B', 'Qwen/Qwen2.5-Math-RM-72B'),
            ], TemplateType.qwen2_5_math),
        ],
        RewardModelLoader,
        architectures=['Qwen2ForRewardModel'],
        requires=['transformers>=4.37'],
    ))

register_model(
    ModelMeta(
        RMModelType.qwen2_5_prm,
        [
            ModelGroup([
                Model('Qwen/Qwen2.5-Math-PRM-7B', 'Qwen/Qwen2.5-Math-PRM-7B'),
                Model('Qwen/Qwen2.5-Math-7B-PRM800K', 'Qwen/Qwen2.5-Math-7B-PRM800K'),
                Model('Qwen/Qwen2.5-Math-PRM-72B', 'Qwen/Qwen2.5-Math-PRM-72B'),
            ]),
        ],
        RewardModelLoader,
        template=TemplateType.qwen2_5_math_prm,
        task_type='prm',
        architectures=['Qwen2ForProcessRewardModel'],
        requires=['transformers>=4.37'],
    ))

register_model(
    ModelMeta(
        LLMModelType.qwen3_emb, [
            ModelGroup([
                Model('Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Embedding-0.6B'),
                Model('Qwen/Qwen3-Embedding-4B', 'Qwen/Qwen3-Embedding-4B'),
                Model('Qwen/Qwen3-Embedding-8B', 'Qwen/Qwen3-Embedding-8B'),
            ]),
        ],
        template=TemplateType.qwen3_emb,
        mcore_model_type='qwen3_emb',
        additional_saved_files=['config_sentence_transformers.json', '1_Pooling', 'modules.json'],
        architectures=['Qwen3ForCausalLM']))

register_model(
    ModelMeta(
        LLMModelType.qwen3_reranker,
        [
            ModelGroup([
                Model('Qwen/Qwen3-Reranker-0.6B', 'Qwen/Qwen3-Reranker-0.6B'),
                Model('Qwen/Qwen3-Reranker-4B', 'Qwen/Qwen3-Reranker-4B'),
                Model('Qwen/Qwen3-Reranker-8B', 'Qwen/Qwen3-Reranker-8B'),
            ]),
        ],
        template=TemplateType.qwen3_reranker,
        mcore_model_type='gpt',
        architectures=['Qwen3ForCausalLM'],
    ))


class Qwen3VLEmbLoader(Qwen3VLLoader):

    def _check_qwen_vl_utils(self):
        os.environ.setdefault('IMAGE_MAX_TOKEN_NUM', '1800')
        os.environ.setdefault('FPS', '1')
        os.environ.setdefault('FPS_MAX_FRAMES', '64')
        super()._check_qwen_vl_utils()


register_model(
    ModelMeta(
        MLLMModelType.qwen3_vl_emb, [
            ModelGroup([
                Model('Qwen/Qwen3-VL-Embedding-2B', 'Qwen/Qwen3-VL-Embedding-2B'),
                Model('Qwen/Qwen3-VL-Embedding-8B', 'Qwen/Qwen3-VL-Embedding-8B'),
            ])
        ],
        Qwen3VLEmbLoader,
        template=TemplateType.qwen3_vl_emb,
        model_arch=ModelArch.qwen3_vl,
        mcore_model_type='qwen3_vl',
        architectures=['Qwen3VLForConditionalGeneration'],
        requires=['transformers>=4.57', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))


class Qwen3VLRerankerLoader(Qwen3VLLoader):

    def _check_qwen_vl_utils(self):
        os.environ.setdefault('IMAGE_MAX_TOKEN_NUM', '1280')
        os.environ.setdefault('FPS', '1')
        os.environ.setdefault('FPS_MAX_FRAMES', '64')
        super()._check_qwen_vl_utils()


register_model(
    ModelMeta(
        MLLMModelType.qwen3_vl_reranker, [
            ModelGroup([
                Model('Qwen/Qwen3-VL-Reranker-2B', 'Qwen/Qwen3-VL-Reranker-2B'),
                Model('Qwen/Qwen3-VL-Reranker-8B', 'Qwen/Qwen3-VL-Reranker-8B'),
            ])
        ],
        Qwen3VLRerankerLoader,
        template=TemplateType.qwen3_vl_reranker,
        model_arch=ModelArch.qwen3_vl,
        mcore_model_type='qwen3_vl',
        architectures=['Qwen3VLForConditionalGeneration'],
        requires=['transformers>=4.57', 'qwen_vl_utils>=0.0.14', 'decord'],
        tags=['vision', 'video']))
