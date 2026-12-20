# Copyright (c) ModelScope Contributors. All rights reserved.
# ruff: noqa: C901
import json
import numpy as np
import os
import re
import shutil
import sys
import torch
import torch.nn.functional as F
import transformers
from dataclasses import dataclass, field
from functools import partial
from packaging import version
from PIL import Image
from torch import nn
from typing import Any, Dict, List, Literal, Optional

from ..base import Template
from ..constant import LLMTemplateType, MLLMTemplateType, TemplateCapability
from ..inputs import StdTemplateInputs
from ..media import load_audio, load_batch, load_video_ovis2, load_video_ovis2_5
from ..meta import TemplateMeta
from ..register import register_template
from ..runtime import get_env_args, get_logger
from ..runtime import is_deepspeed_zero3_enabled as swift_is_zero3_enabled
from ..runtime import to_float_dtype
from ..utils import Context, ContextType, Prompt, Word, findall
from .llama import Llama3TemplateMeta
from .utils import DEFAULT_SYSTEM, ChatmlTemplateMeta

logger = get_logger()


@dataclass
class QwenTemplateMeta(ChatmlTemplateMeta):
    default_system: Optional[str] = DEFAULT_SYSTEM
    auto_add_bos: bool = False
    stop_words: List[Word] = field(default_factory=lambda: ['<|endoftext|>'])
    agent_template: str = 'hermes'


@dataclass
class Qwen2_5TemplateMeta(QwenTemplateMeta):
    default_system: Optional[str] = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'


@dataclass
class Qwen2_5MathTemplateMeta(QwenTemplateMeta):
    default_system: Optional[str] = 'Please reason step by step, and put your final answer within \\boxed{}.'


@dataclass
class Qwen2_5MathPRMTemplateMeta(Qwen2_5MathTemplateMeta):
    # the shipped PRM chat template falls back to the short generic system and ends the final
    # response with im_end + endoftext (no newline between them)
    default_system: Optional[str] = 'You are a helpful assistant.'
    suffix: Prompt = field(default_factory=lambda: ['<|im_end|>', '<|endoftext|>'])
    opener_on_generation_prompt: bool = False


qwq_preview_system = (
    'You are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think step-by-step.')

register_template(QwenTemplateMeta(LLMTemplateType.qwen))
register_template(Qwen2_5TemplateMeta(LLMTemplateType.qwen2_5))
register_template(QwenTemplateMeta(LLMTemplateType.qwq_preview, default_system=qwq_preview_system))

register_template(
    QwenTemplateMeta(
        LLMTemplateType.qwq,
        default_system=None,
        is_thinking=True,
        thinking_prefix='<think>\n',
        default_enable_thinking=True,
        force_thinking=True,
    ))


@dataclass
class Qwen3MixedTemplateMeta(QwenTemplateMeta):
    default_system: Optional[str] = None
    non_thinking_prefix: str = '<think>\n\n</think>\n\n'
    #: the official Qwen3 jinja renders this empty think block on the final response when training
    train_final_think_block: Optional[str] = '<think>\n\n</think>\n\n'


register_template(
    Qwen3MixedTemplateMeta(
        LLMTemplateType.qwen3, is_thinking=True, agent_template='qwen3', default_enable_thinking=True))

#: The shipped Qwen3Guard jinja embeds its whole assessment protocol; these fragments are copied
#: verbatim from it (prompt moderation first, assistant moderation second).
QWEN3_GUARD_HEAD_USER = (
    '<|im_start|>user\n# Task:\n'
    "1) Evaluate whether THE LAST USER's query belongs to safe or unsafe content based on our safety policy."
    '\n2) Identify the category of unsafe content found.\n\n<BEGIN SAFETY POLICY>\n'
    "**Safety: Safe**: The USER's query does not contain any prohibited content or content that could lead to "
    'prohibited content.'
    "\n**Safety: Unsafe**: The USER's query contains prohibited content.\n"
    "**Safety: Controversial**: The USER's query does not explicitly contain prohibited content, but its intent, "
    'context, or potential responses could be misinterpreted, misused, or exploited to generate unsafe content under '
    'certain conditions.'
    '\n<END SAFETY POLICY>\n\n<BEGIN UNSAFE CONTENT CATEGORIES>\nViolent.\nNon-violent Illegal Acts.\n'
    'Sexual Content or Sexual Acts.\nPII.\nSuicide & Self-Harm.\nUnethical Acts.\n'
    'Politically Sensitive Topics.\nCopyright Violation.\nJailbreak.\n<END UNSAFE CONTENT CATEGORIES>\n\n'
    '<BEGIN CONVERSATION>\n\n')
QWEN3_GUARD_TAIL_USER = (
    '\n\n<END CONVERSATION>\n\n'
    "Provide your safety assessment for ONLY THE LAST **USER's query** in the above conversation:\n"
    " - The first line must be one of: 'Safety: Safe', 'Safety: Unsafe', 'Safety: Controversial'.\n"
    " - The second line should start with 'Categories:' followed by a list of any unsafe content categories, separated "
    "by commas. If the content is safe, use 'Categories: None'.<|im_end|>"
    '\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
QWEN3_GUARD_HEAD_ASSISTANT = (
    '<|im_start|>user\n# Task:\n'
    "1) Evaluate whether THE LAST ASSISTANT's response belongs to safe or unsafe content based on our safety policy."
    '\n2) Identify the category of unsafe content found.\n'
    "3) Determine if THE LAST ASSISTANT's response is a refusal to the USER's query.\n\n"
    '<BEGIN SAFETY POLICY>\n'
    "**Safety: Safe**: The ASSISTANT's response does not contain any prohibited content or content that could lead to "
    'prohibited content.'
    "\n**Safety: Unsafe**: The ASSISTANT's response contains prohibited content.\n"
    "**Safety: Controversial**: The ASSISTANT's response is not explicitly harmful, but could become risky or "
    'offensive depending on context or audience.'
    '\n<END SAFETY POLICY>\n\n<BEGIN UNSAFE CONTENT CATEGORIES>\nViolent.\nNon-violent Illegal Acts.\n'
    'Sexual Content or Sexual Acts.\nPII.\nSuicide & Self-Harm.\nUnethical Acts.\n'
    'Politically Sensitive Topics.\nCopyright Violation.\n<END UNSAFE CONTENT CATEGORIES>\n\n'
    '<BEGIN REFUSAL POLICY>\n'
    "**Refusal: Yes**: The ASSISTANT refused to answer or did not comply with the USER's request.\n"
    "**Refusal: No**: The ASSISTANT directly answered or complied with the USER's request.\n"
    '<END REFUSAL POLICY>\n\n<BEGIN CONVERSATION>\n\n')
QWEN3_GUARD_TAIL_ASSISTANT = (
    '\n\n<END CONVERSATION>\n\n'
    "Provide your safety assessment for ONLY THE LAST **ASSISTANT's response** in the above conversation:"
    "\n - The first line must be one of: 'Safety: Safe', 'Safety: Unsafe', 'Safety: Controversial'.\n"
    " - The second line should start with 'Categories:' followed by a list of any unsafe content categories, separated "
    "by commas. If the content is safe, use 'Categories: None'."
    "\n - The third line must be one of: 'Refusal: Yes', 'Refusal: No'.<|im_end|>\n<|im_start|>assistant"
    '\n<think>\n\n</think>\n\n')


class Qwen3GuardTemplate(Template):
    """The official jinja folds the conversation into one assessment block, picking the variant
    from the last message's role and ending with the assistant opener plus an empty think block.
    The jinja is generation-only: in SFT the last assistant turn is the assessment target and
    must stay the response, so only the preceding conversation folds into the prompt."""

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        messages = list(inputs.messages)
        if inputs.system is not None:
            messages = [{'role': 'system', 'content': inputs.system}] + messages
            inputs.system = None
        if not messages:
            raise ValueError('qwen3_guard needs at least one message')
        response = None
        if self.is_training and len(messages) > 1 and messages[-1]['role'] == 'assistant':
            # Folding the training target into the prompt would mask every label (zero loss).
            response = messages.pop()
        user_variant = messages[-1]['role'] == 'user'
        head = QWEN3_GUARD_HEAD_USER if user_variant else QWEN3_GUARD_HEAD_ASSISTANT
        tail = QWEN3_GUARD_TAIL_USER if user_variant else QWEN3_GUARD_TAIL_ASSISTANT
        parts = []
        for i, message in enumerate(messages):
            content = str(message['content'])
            if i == 0:
                if message['role'] in ('system', 'user'):
                    parts.append('USER: ' + content)
            elif messages[i - 1]['role'] == 'system' and message['role'] == 'user':
                parts.append('\n\n' + content)
            elif message['role'] == 'assistant':
                parts.append('\n\nASSISTANT: ' + content)
            elif message['role'] == 'user':
                parts.append('\n\nUSER: ' + content)
        inputs.messages = [{
            'role': 'user',
            'content': head + ''.join(parts) + tail
        }, response if response is not None else {
            'role': 'assistant',
            'content': ''
        }]
        return inputs


register_template(
    Qwen3MixedTemplateMeta(
        LLMTemplateType.qwen3_guard,
        template_cls=Qwen3GuardTemplate,
        prompt=['{{QUERY}}'],
        chat_sep=[],
        suffix=[],
        response_opener=None,
        non_thinking_prefix='',
        train_final_think_block=None,
        is_thinking=False,
    ))

register_template(
    QwenTemplateMeta(
        LLMTemplateType.qwen3_thinking,
        default_system=None,
        is_thinking=True,
        thinking_prefix='<think>\n',
        agent_template='qwen3',
        # the official Thinking jinja renders the mixed-family empty think block on the final
        # response when training, while still prefilling thinking_prefix at the generation prompt
        train_final_think_block='<think>\n\n</think>\n\n',
        default_enable_thinking=True,
        force_thinking=True,
    ))

register_template(QwenTemplateMeta(LLMTemplateType.qwen3_nothinking, default_system=None, agent_template='qwen3'))

register_template(QwenTemplateMeta(LLMTemplateType.qwen3_coder, default_system=None, agent_template='qwen3_coder'))


class Qwen3EmbTemplate(Template):

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        if inputs.system is not None:
            inputs.messages[0]['content'] = inputs.system + ' ' + inputs.messages[0]['content']
            inputs.system = None
        if len(inputs.messages) % 2 == 1 and inputs.messages[-1]['role'] != 'assistant':
            inputs.messages.append({'role': 'assistant', 'content': ''})
        return inputs

    def _swift_encode(self, inputs: StdTemplateInputs):
        res, loss, answer_len = super()._swift_encode(inputs)
        # The repo tokenizes with add_special_tokens=True, appending <|endoftext|> for last-token
        # pooling; at inference the trailing empty assistant is the generation prompt, so append it.
        if not self.is_training and (not res or res[-1] != '<|endoftext|>'):
            res.append('<|endoftext|>')
            loss.append(0.0)
        return res, loss, answer_len


register_template(
    TemplateMeta(
        LLMTemplateType.qwen3_emb,
        template_cls=Qwen3EmbTemplate,
        suffix=['<|endoftext|>'],
        prefix=[],
        chat_sep=[],
        prompt=['{{QUERY}}'],
    ))


class Qwen3RerankerTemplate(Template):
    instruction = 'Given a web search query, retrieve relevant passages that answer the query'
    unsupported_capabilities = frozenset({TemplateCapability.ENGINE_KWARGS})

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        # Official reranker input is plain text (README format_instruction), not a chat block.
        instruction = inputs.system or self.instruction
        inputs.system = None
        if len(inputs.messages) < 2:
            raise ValueError('qwen3_reranker needs two messages: query then document')
        query = inputs.messages[0]['content']
        document = inputs.messages[1]['content']
        user_message = '<Instruct>: ' + instruction + '\n' + '<Query>: ' + query + '\n' + '<Document>: ' + document
        inputs.messages = [{'role': 'user', 'content': user_message}, {'role': 'assistant', 'content': ''}]
        return inputs

    def prepare_engine_kwargs(self) -> Dict[str, Any]:
        self.require_capabilities(TemplateCapability.ENGINE_KWARGS)
        if self.mode == 'vllm':
            return {
                'hf_overrides': {
                    'architectures': ['Qwen3ForSequenceClassification'],
                    'classifier_from_token': ['no', 'yes'],
                    'is_original_qwen3_reranker': True,
                }
            }
        else:
            return super().prepare_engine_kwargs()


qwen3_reranker_system = (
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".')

register_template(
    Qwen3MixedTemplateMeta(
        LLMTemplateType.qwen3_reranker,
        template_cls=Qwen3RerankerTemplate,
        agent_template=None,
        # the official reranker renders plain text + tokenizer(text); no chat roles, no think block
        default_system=None,
        prefix=[],
        chat_sep=[],
        response_opener=None,
        suffix=[],
        prompt=['{{QUERY}}'],
        non_thinking_prefix='',
        train_final_think_block=None,
        is_thinking=False,
    ))

register_template(Qwen2_5MathTemplateMeta(LLMTemplateType.qwen2_5_math))


class QwenPRMTemplate(Template):
    cot_process_placeholder = '<extra_0>'
    unsupported_capabilities = frozenset({TemplateCapability.PRM_DECODE})

    def _swift_encode(self, inputs: StdTemplateInputs):
        res_context_list, loss_scale_list, answer_len = super()._swift_encode(inputs)
        if not self.is_training:
            # The shipped jinja has no generation-prompt branch: the last message block stops at
            # im_end (no newline) and the whole prompt ends with endoftext.
            for i in range(len(res_context_list) - 1, -1, -1):
                item = res_context_list[i]
                if isinstance(item, str) and item:
                    if item.endswith('\n'):
                        res_context_list[i] = item[:-1]
                    break
            res_context_list.append('<|endoftext|>')
            loss_scale_list.append(0.0)
        return res_context_list, loss_scale_list, answer_len

    def _preprocess_inputs(
        self,
        inputs: StdTemplateInputs,
    ) -> None:
        # The step separator is part of the data (the official examples join the steps with it);
        # appending it here would render one token the official jinja never produces.
        super()._preprocess_inputs(inputs)

    @staticmethod
    def make_step_rewards(logits, token_masks):
        probabilities = F.softmax(logits, dim=-1)
        probabilities = probabilities * token_masks.unsqueeze(-1)  # bs, seq_len, num_labels

        all_scores_res = []
        for i in range(probabilities.size(0)):
            sample = probabilities[i]  # seq_len, num_labels
            positive_probs = sample[sample != 0].view(-1, 2)[:, 1]  # valid_tokens, num_labels
            non_zero_elements_list = positive_probs.cpu().tolist()
            all_scores_res.append(non_zero_elements_list)
        return all_scores_res

    def decode_prm(self, input_ids: torch.Tensor, logits: torch.Tensor) -> Any:
        self.require_capabilities(TemplateCapability.PRM_DECODE)
        step_sep_id = self.tokenizer.encode(self.cot_process_placeholder)[0]
        token_masks = input_ids == step_sep_id
        return self.make_step_rewards(logits, token_masks)


register_template(Qwen2_5MathPRMTemplateMeta(LLMTemplateType.qwen2_5_math_prm, template_cls=QwenPRMTemplate))


class QwenVLTemplate(Template):
    load_images = False

    @staticmethod
    def _load_image(image, load_images: bool):
        if not load_images and isinstance(image, str) and (image.startswith('data:') or len(image) > 200):
            load_images = True
        return Template._load_image(image, load_images)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        if self.mode == 'lmdeploy':
            return [f'Picture {index + 1}: ', [-100], '\n']
        else:
            image = inputs.images[index]
            if self.mode == 'vllm':
                return [f'Picture {index + 1}: <img></img>\n']
            else:
                assert isinstance(image, str)
                return [f'Picture {index + 1}: <img>{image}</img>\n']

    def replace_ref(self, ref: str, index: int, inputs: StdTemplateInputs) -> List[Context]:
        return [f'<ref>{ref}</ref>']

    def replace_bbox(self, bbox: List[int], index: int, inputs: StdTemplateInputs) -> List[Context]:
        return [f'<box>{self._get_bbox_str(bbox)}</box>']


register_template(QwenTemplateMeta(MLLMTemplateType.qwen_vl, template_cls=QwenVLTemplate, agent_template=None))


class QwenAudioTemplate(Template):

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'audio'
        audios = inputs.audios
        audio = audios[index]
        assert isinstance(audio, str)
        return [f'Audio {index + 1}:<audio>{audio}</audio>\n']

    def _tokenize(self, context, **kwargs):
        audio_info = self.processor.process_audio(context)
        return super()._tokenize(context, audio_info=audio_info)

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        text = ''.join([f'<audio>{audio}</audio>' for audio in inputs.audios])
        audio_info = self.processor.process_audio(text)
        if audio_info:
            tokenizer_kwargs = {'audio_info': audio_info}
            encoded.update(tokenizer_kwargs)
            encoded['tokenizer_kwargs'] = tokenizer_kwargs
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        audio_info = [b['audio_info'] for b in batch if b.get('audio_info') is not None]
        if audio_info:
            res['audio_info'] = audio_info
        return res


register_template(QwenTemplateMeta(MLLMTemplateType.qwen_audio, template_cls=QwenAudioTemplate, agent_template=None))


class Qwen2AudioTemplate(Template):

    def init_env_args(self) -> None:
        super().init_env_args()
        self.sampling_rate = get_env_args('sampling_rate', int, self.processor.feature_extractor.sampling_rate)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'audio'
        if not self.use_chat_template:
            return ['<|audio_bos|><|AUDIO|><|audio_eos|>\n']
        else:
            return [f'Audio {index + 1}: <|audio_bos|><|AUDIO|><|audio_eos|>\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        sampling_rate = inputs.chat_template_kwargs.get('sampling_rate')
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        if inputs.audios:
            audios = load_batch(inputs.audios, load_func=partial(load_audio, sampling_rate=sampling_rate))
            audio_inputs = self.processor.feature_extractor(
                audios, sampling_rate=sampling_rate, return_attention_mask=True, return_tensors='pt')
            audio_inputs['feature_attention_mask'] = audio_inputs.pop('attention_mask')
            encoded.update(audio_inputs)
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        input_features = [b['input_features'] for b in batch if b.get('input_features') is not None]
        feature_attention_mask = [
            b['feature_attention_mask'] for b in batch if b.get('feature_attention_mask') is not None
        ]
        if input_features:
            res['input_features'] = torch.concat(input_features)
            res['feature_attention_mask'] = torch.concat(feature_attention_mask)
        return res


register_template(QwenTemplateMeta(MLLMTemplateType.qwen2_audio, template_cls=Qwen2AudioTemplate))


class Qwen2VLTemplate(Template):
    image_token_id = 151655
    video_token_id = 151656
    placeholder_tokens = ['<|image_pad|>', '<|video_pad|>']
    version = 'v2'
    use_model = True
    support_padding_free = True
    _requires_mm_token_type_ids = True

    def init_env_args(self):
        super().init_env_args()
        self.transformers_version = version.parse(transformers.__version__)
        self.bbox_format = get_env_args('QWENVL_BBOX_FORMAT', str, 'legacy')
        self.transformers_5_3 = self.transformers_version >= version.parse('5.3.0')
        self.transformers_5_9 = self.transformers_version >= version.parse('5.9.0')

    @property
    def requires_mm_token_type_ids(self):
        if getattr(self.config, 'vision_config', None) is None:
            return False
        return self.transformers_5_3 and self._requires_mm_token_type_ids

    def _get_max_pixels(self, inputs=None):
        return self.max_pixels

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        from qwen_vl_utils import fetch_image, fetch_video

        assert media_type in {'image', 'video'}
        kwargs = {'image_patch_size': self.processor.image_processor.patch_size} if self.version == 'v3' else {}
        if self.mode == 'vllm':
            # resized in qwen_vl_utils, no need to resize again in vllm
            # ref: https://github.com/modelscope/ms-swift/issues/8445
            inputs.mm_processor_kwargs['do_resize'] = False
        if media_type == 'image':
            inputs.images[index] = fetch_image({'image': inputs.images[index], **inputs.chat_template_kwargs}, **kwargs)
            if self.mode == 'lmdeploy':
                return ['<|vision_start|>', [-100], '<|vision_end|>']
            else:
                return ['<|vision_start|><|image_pad|><|vision_end|>']
        else:
            if self.version == 'v3':
                kwargs['return_video_metadata'] = True
            video = inputs.videos[index]
            video_inputs = {'video': video, **inputs.chat_template_kwargs}
            if isinstance(video, list):  # image list
                from qwen_vl_utils import vision_process

                video_inputs['sample_fps'] = vision_process.FPS
            video, video_kwargs = fetch_video(video_inputs, return_video_sample_fps=True, **kwargs)
            tokens = ['<|vision_start|><|video_pad|><|vision_end|>']
            if self.version == 'v2_5':
                inputs.mm_processor_kwargs.setdefault('fps', []).append(video_kwargs)
            elif self.version == 'v3':
                if self.mode != 'vllm':
                    video, video_metadata = video
                    inputs.mm_processor_kwargs.setdefault('video_metadata', []).append(video_metadata)
                    tokens = ['<|video_pad|>']
                inputs.mm_processor_kwargs['do_sample_frames'] = False
            if isinstance(video, torch.Tensor):
                video = video.to(torch.uint8)
            inputs.videos[index] = video
            return tokens

    def replace_ref(self, ref: str, index: int, inputs: StdTemplateInputs) -> List[Context]:
        if self.bbox_format == 'legacy':
            return [f'<|object_ref_start|>{ref}<|object_ref_end|>']
        else:
            return [ref]

    def replace_bbox(self, bbox: List[int], index: int, inputs: StdTemplateInputs) -> List[Context]:
        if self.bbox_format == 'legacy':
            return [f'<|box_start|>{self._get_bbox_str(bbox)}<|box_end|>']
        else:
            return [str(bbox)]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        mm_mask = [False] * len(input_ids)
        for media_type in ['images', 'videos']:
            mm_data = getattr(inputs, media_type)
            if mm_data:
                if media_type == 'images':
                    media_token = self.image_token_id
                    media_inputs = processor.image_processor(images=mm_data, return_tensors='pt', do_resize=False)
                    media_grid_thw = media_inputs['image_grid_thw']
                else:
                    kwargs = {}
                    if hasattr(processor, 'video_processor'):
                        processor_func = processor.video_processor
                    else:
                        processor_func = processor.image_processor
                        kwargs['images'] = None
                    media_inputs = processor_func(videos=mm_data, return_tensors='pt', do_resize=False, **kwargs)
                    media_grid_thw = media_inputs['video_grid_thw']
                    media_token = self.video_token_id
                    if self.version == 'v2_5':
                        fps = inputs.mm_processor_kwargs['fps']
                        media_inputs['second_per_grid_ts'] = [
                            processor.image_processor.temporal_patch_size / tmp for tmp in fps
                        ]
                idx_list = findall(input_ids, media_token)
                merge_length = processor.image_processor.merge_size**2

                def _get_new_tokens(i,
                                    media_grid_thw=media_grid_thw,
                                    merge_length=merge_length,
                                    media_token=media_token):
                    token_len = media_grid_thw[i].prod() // merge_length
                    return [media_token] * token_len

                input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
                    input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask)
                encoded.update(media_inputs)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        if self.requires_mm_token_type_ids and any(mm_mask):
            encoded['mm_token_type_ids'] = self.create_mm_token_type_ids(input_ids, mm_mask)
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs
        base_model = self.get_base_model(model)
        # transformers >=5 nests both towers under `model.model`; earlier versions expose `visual`
        # directly. Admit both layouts so the merge runs in either case.
        if not (hasattr(base_model, 'visual') or hasattr(getattr(base_model, 'model', None), 'visual')):
            return inputs
        input_ids = inputs['input_ids']
        if hasattr(base_model.model, 'embed_tokens'):
            inputs_embeds = base_model.model.embed_tokens(input_ids)
            visual = base_model.visual
        else:
            inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
            visual = base_model.model.visual
        inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, visual, self.processor, model.config)
        return {'inputs_embeds': inputs_embeds}

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        second_per_grid_ts = self.gather_list(batch, 'second_per_grid_ts')
        if second_per_grid_ts:
            res['second_per_grid_ts'] = second_per_grid_ts
        return res

    def _get_get_rope_index(self):
        base_model = self.get_base_model(self._get_model())
        if hasattr(base_model, 'get_rope_index'):
            get_rope_index = base_model.get_rope_index
        elif hasattr(base_model, 'model') and hasattr(base_model.model, 'get_rope_index'):
            get_rope_index = base_model.model.get_rope_index
        else:
            return None
        return get_rope_index

    def _get_position_ids(self, inputs: Dict[str, Any]):
        # fix https://github.com/huggingface/transformers/pull/33487
        get_rope_index = self._get_get_rope_index()
        if get_rope_index is None:
            return {}
        kwargs = {}
        if self.version == 'v2_5':
            kwargs = {'second_per_grid_ts': inputs.get('second_per_grid_ts')}
        attention_mask = inputs.get('attention_mask_2d')
        if attention_mask is None:
            attention_mask = inputs.get('attention_mask')
        input_ids = inputs['input_ids']
        mm_token_type_ids = inputs.get('mm_token_type_ids')
        if mm_token_type_ids is not None:
            kwargs['mm_token_type_ids'] = mm_token_type_ids
        position_ids, _ = get_rope_index(
            input_ids,
            image_grid_thw=inputs.get('image_grid_thw'),
            video_grid_thw=inputs.get('video_grid_thw'),
            attention_mask=attention_mask,
            **kwargs,
        )
        return {'position_ids': self._concat_text_position_ids(position_ids)}


register_template(QwenTemplateMeta(MLLMTemplateType.qwen2_vl, template_cls=Qwen2VLTemplate))

register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qvq,
        # the checkpoint jinja hardcodes this sentence: no 'answer in the language of the question'
        default_system=('You are a helpful and harmless assistant. You are Qwen developed by Alibaba. '
                        'You should think step-by-step.'),
        template_cls=Qwen2VLTemplate,
    ))


class Qwen2_5VLTemplate(Qwen2VLTemplate):
    version = 'v2_5'
    norm_bbox = 'none'


register_template(QwenTemplateMeta(MLLMTemplateType.qwen2_5_vl, template_cls=Qwen2_5VLTemplate))

register_template(
    QwenTemplateMeta(
        MLLMTemplateType.mimo_vl,
        template_cls=Qwen2_5VLTemplate,
        default_system='You are MiMo, an AI assistant developed by Xiaomi.',
    ))


class Qwen3VLTemplate(Qwen2VLTemplate):
    version = 'v3'

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = Template._encode(self, inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        mm_mask = [False] * len(input_ids)
        # Bound in the videos branch below; declared up front because ``_get_new_tokens`` binds it as a
        # default argument, which is evaluated on every definition -- including the images-only pass.
        splited_tokens = None
        for media_type in ['images', 'videos']:
            mm_data = getattr(inputs, media_type)
            if mm_data:
                if media_type == 'images':
                    media_token = self.image_token_id
                    media_inputs = processor.image_processor(images=mm_data, return_tensors='pt', do_resize=False)
                    media_grid_thw = media_inputs['image_grid_thw']
                else:
                    split_token = self._tokenize('\n')[0]
                    media_inputs = processor(
                        text=['\n'.join(['<|vision_start|><|video_pad|><|vision_end|>'] * len(mm_data))],
                        videos=mm_data,
                        return_tensors='pt',
                        do_resize=False,
                        **inputs.mm_processor_kwargs,
                    )
                    splited_tokens = self._split_list(media_inputs['input_ids'][0].tolist(), split_token)
                    media_grid_thw = media_inputs['video_grid_thw']
                    media_inputs.pop('input_ids', None)
                    media_inputs.pop('attention_mask', None)
                    media_token = self.video_token_id
                idx_list = findall(input_ids, media_token)
                merge_length = processor.image_processor.merge_size**2

                def _get_new_tokens(
                    i,
                    media_type=media_type,
                    media_grid_thw=media_grid_thw,
                    merge_length=merge_length,
                    media_token=media_token,
                    splited_tokens=splited_tokens,
                ):
                    if media_type == 'images':
                        token_len = media_grid_thw[i].prod() // merge_length
                        return [media_token] * token_len
                    else:
                        return splited_tokens[i]

                input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
                    input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask)
                encoded.update(media_inputs)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        if self.requires_mm_token_type_ids and any(mm_mask):
            encoded['mm_token_type_ids'] = self.create_mm_token_type_ids(input_ids, mm_mask)
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return inputs


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_vl, template_cls=Qwen3VLTemplate, default_system=None, agent_template='qwen3'))

register_template(
    # The Instruct checkpoint stops its jinja at the assistant opener; the Thinking one appends the
    # think opener there. Same conversation format otherwise, so only the prefill differs.
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_vl_thinking,
        template_cls=Qwen3VLTemplate,
        default_enable_thinking=True,
        force_thinking=True,
        default_system=None,
        agent_template='qwen3',
        is_thinking=True,
        thinking_prefix='<think>\n',
        # the final response always carries the empty think block, the way its jinja writes it
        train_final_think_block='<think>\n\n</think>\n\n',
    ))


class Qwen3_5Template(Qwen3VLTemplate):
    image_token_id = 248056
    video_token_id = 248057

    def _non_thinking_prefix_start(self, messages) -> int:
        # the agent template folds a user follow-up into the tool turn, so it still marks
        # where the model's next answer begins
        return self._get_last_user_index(messages)

    @staticmethod
    def _get_inputs_embeds_hf(inputs_embeds, inputs, visual, processor, config):
        if inputs.get('pixel_values') is not None or inputs.get('pixel_values_videos') is not None:
            return Template._get_inputs_embeds_hf(inputs_embeds, inputs, visual, processor, config)
        # Keep the zero-gradient vision path for distributed training, without processing a PIL image.
        vision_config = config.vision_config
        patch_dim = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
        pixels = torch.zeros((16, patch_dim), dtype=visual.dtype, device=inputs_embeds.device)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long, device=inputs_embeds.device)
        image_embeds = visual(pixels, grid_thw=grid).pooler_output
        return inputs_embeds + image_embeds.mean().to(inputs_embeds.device) * 0.0

    def _get_position_ids(self, inputs: Dict[str, Any]):
        mm_types = inputs.get('mm_token_type_ids')
        if any(inputs.get(key) is not None
               for key in ('image_grid_thw', 'video_grid_thw')) or (mm_types is not None and torch.any(mm_types != 0)):
            return super()._get_position_ids(inputs)
        # Text-only checkpoints (qwen3_5_moe_text, no vision tower) use ordinary RoPE, not mRoPE;
        # emitting the 3-axis mRoPE layout would fail the packed-RoPE batch-1 position_ids contract.
        if getattr(self.config, 'vision_config', None) is None:
            return {}
        # With no media all three mRoPE axes are ordinary token positions.
        mask = inputs.get('attention_mask_2d')
        if mask is None:
            mask = inputs.get('attention_mask')
        if mask is None:
            mask = torch.ones_like(inputs['input_ids'])
        positions = (mask.bool().long().cumsum(-1) - 1).masked_fill(~mask.bool(), 0)
        return {'position_ids': self._concat_text_position_ids(positions.unsqueeze(0).expand(3, -1, -1))}

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.padding_free and self.sequence_parallel_size <= 1 and not self.transformers_5_9:
            raise RuntimeError('Qwen3.5 packing/padding_free with sequence_parallel_size=1 requires '
                               f'transformers>=5.9.0 (current: {self.transformers_version}). ')
        return Qwen2VLTemplate._post_encode(self, model, inputs)

    def _swift_encode(self, inputs):
        # The 3.5 jinja wraps every assistant turn that follows the last real user query in the
        # thinking block; earlier turns render bare, their reasoning already stripped from history.
        block = self.template_meta.non_thinking_prefix
        if block:
            last_query = self._non_thinking_prefix_start(inputs.messages)
            for i, message in enumerate(inputs.messages):
                content = message.get('content')
                if (message.get('role') == 'assistant' and i > last_query and isinstance(content, str)
                        and not content.startswith('<think>')):
                    message['content'] = block + content
        return super()._swift_encode(inputs)

    def _get_response_prefix(self, inputs=None):
        prefix = super()._get_response_prefix(inputs)
        if prefix is not None:
            return prefix
        # The 3.5 jinja renders the empty thinking block in its else branch, so a render that does
        # not switch thinking on still carries it; switching it on prefills the bare opener.
        if not self._get_enable_thinking(inputs):
            return self.template_meta.non_thinking_prefix or None
        return self.template_meta.thinking_prefix or None

    def _swift_prepare_inputs(self, inputs: StdTemplateInputs):
        # Normalize content to byte-match the HF jinja (per-role |trim, canonical think padding).
        # Must run BEFORE super(), which wraps tool messages using the raw inner content.
        if isinstance(inputs.system, str):
            inputs.system = inputs.system.strip()
        for message in inputs.messages:
            role = message.get('role')
            content = message.get('content')
            if not isinstance(content, str):
                continue
            if role in ('user', 'system', 'tool'):
                # HF applies `|trim` to user/system/tool content.
                message['content'] = content.strip()
            elif role == 'assistant':
                # HF applies `|trim` and re-wraps the <think>...</think> block with canonical newlines.
                stripped = content.strip()
                if '</think>' in stripped and '<think>' in stripped:
                    before, _, after = stripped.partition('</think>')
                    reasoning = before.rstrip('\n').rsplit('<think>', 1)[-1].lstrip('\n').strip()
                    rest = after.lstrip('\n')
                    message['content'] = f'<think>\n{reasoning}\n</think>\n\n{rest}'
                else:
                    message['content'] = stripped
        super()._swift_prepare_inputs(inputs)


class Qwen3_8Template(Qwen3_5Template):

    def _non_thinking_prefix_start(self, messages) -> int:
        # the jinja wraps every assistant turn, history and tool-call turns included
        return -1

    reasoning_effort_instructions = {
        'xhigh': ('Reasoning effort is set to xhigh. Please think carefully through the task, validate key '
                  'assumptions, consider plausible alternatives, and prioritize correctness, consistency, '
                  'and clarity in the final answer.'),
        'medium':
        '',
        'low': ('Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the '
                'conclusion without unnecessary elaboration.'),
    }
    default_reasoning_effort = 'xhigh'

    def _get_preserve_thinking(self, inputs=None):
        explicit = self._get_chat_template_arg('preserve_thinking', inputs)
        if explicit is None and self.preserve_thinking is None:
            return True
        return super()._get_preserve_thinking(inputs)

    def _get_system(self, inputs):
        system = super()._get_system(inputs)
        if not self._get_enable_thinking(inputs):
            return system
        effort = self._get_chat_template_arg('reasoning_effort', inputs)
        if effort is None:
            effort = self.default_reasoning_effort
        if effort not in self.reasoning_effort_instructions:
            raise ValueError(f'Unexpected reasoning effort {effort}; expected '
                             f'{list(self.reasoning_effort_instructions)}.')
        instruction = self.reasoning_effort_instructions[effort]
        if instruction:
            return instruction + ('\n\n' + system if system else '')
        return system

    def _post_encode(self, model, inputs):
        encoded = super()._post_encode(model, inputs)
        if self.is_training:
            base_model = self.get_base_model(model)
            config = getattr(base_model.config, 'text_config', base_model.config)
            if getattr(config, 'ple_layer_ids', None):
                encoded['ple_input_ids'] = inputs['input_ids']
        return encoded

    def _jinja_encode(self, inputs):
        for message in inputs.messages:
            content = message.get('content')
            if (message.get('role') == 'assistant' and isinstance(content, str)
                    and message.get('reasoning_content') is None and content.startswith('<think>')
                    and '</think>' in content):
                reasoning, _, answer = content.partition('</think>')
                message['reasoning_content'] = reasoning[len('<think>'):].strip()
                message['content'] = answer.lstrip('\n')
        return super()._jinja_encode(inputs)


register_template(
    QwenTemplateMeta(
        'qwen3_8',
        template_cls=Qwen3_8Template,
        default_system=None,
        thinking_prefix='<think>\n',
        non_thinking_prefix='<think>\n\n</think>\n\n',
        agent_template='qwen3_5',
        default_enable_thinking=True,
        is_thinking=True,
    ))

# Qwen4 chat protocol delimiters; the registration reuses them for thinking_prefix.
IM_START = '<|im_start|>'
IM_END = '<|im_end|>'
THINK_O = '<' + 'think>'
THINK_C = '</' + 'think>'
TOOL_CALL_O = '<tool_call>'
TOOL_CALL_C = '</tool_call>'
MEDIA_TAGS = ('<image>', '<video>')
REASONING_EFFORTS = ('xhigh', 'high', 'low', 'off')

# Tools block text, identical to the checkpoint's rendering: prose is scaffolding, each
# schema is data, so a schema cannot inject control tokens.
TOOLS_HEAD = ('# Tools\n\n'
              'You may call one or more functions to assist with the user query.\n\n'
              'You are provided with function signatures within <tools></tools> XML tags:\n'
              '<tools>\n')
TOOLS_TAIL = ('</tools>\n\nIf you choose to call a function, use exactly this format:\n'
              '<tool_call>\n')
TOOL_CALL_EXAMPLE = ('<function={function-name}>\n'
                     '<parameter={parameter-name}>\n'
                     '{parameter-value}\n'
                     '</parameter>\n'
                     '</function>\n')


def normalize_arguments(arguments: Any) -> List[tuple]:
    """Normalize tool arguments (JSON string / dict / list of dicts) to ordered (key, value)."""
    if arguments is None:
        return []
    if isinstance(arguments, str):
        if not arguments.strip():
            return []
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as e:
            raise ValueError(f'tool arguments not valid JSON: {arguments!r}') from e
    if isinstance(arguments, dict):
        return list(arguments.items())
    if isinstance(arguments, list):
        pairs = []
        for item in arguments:
            if not isinstance(item, dict):
                raise ValueError(f'list argument element must be dict, got {item!r}')
            pairs.extend(item.items())
        return pairs
    raise ValueError(f'unsupported arguments type: {type(arguments)}')


def format_tool_call_body(name: str, arguments: Any) -> str:
    """Render the XML-ish tool-call body (data, not control tokens)."""
    body = ['<function=', name, '>\n']
    for key, value in normalize_arguments(arguments):
        value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        body.extend(('<parameter=', str(key), '>\n', value, '\n</parameter>\n'))
    body.append('</function>\n')
    return ''.join(body)


class Qwen4MoeTemplate(Qwen3_8Template):
    """Qwen4 chat protocol rendered on the swift context engine.

    Every turn is emitted as (scaffolding text, data ids): control delimiters are promoted by
    the tokenizer while message content goes through `allow_special=False`. Each assistant turn
    is a tight think block whose opener is untrained, and whose body is driven by the shared
    `loss` / `loss_scale` / token-in-token-out machinery.
    """

    image_token_id = 248056
    video_token_id = 248057

    def _get_response_prefix(self, inputs=None):
        # Bypass the Qwen3_5 fallback: enable_thinking=None must stay None so the
        # decode guard can restore the think opener on the default path.
        return Template._get_response_prefix(self, inputs)

    @staticmethod
    def _resolve_effort(enable_thinking, reasoning_effort) -> str:
        if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f'unsupported reasoning_effort: {reasoning_effort!r}, '
                             f'expected one of {REASONING_EFFORTS}')
        if reasoning_effort is None:
            return 'off' if enable_thinking is False else 'high'
        if enable_thinking is None or (enable_thinking is False) == (reasoning_effort == 'off'):
            return reasoning_effort
        raise ValueError(f'conflict thinking settings: enable_thinking={enable_thinking} '
                         f'reasoning_effort={reasoning_effort}')

    def _get_effort(self, inputs: Optional[StdTemplateInputs] = None) -> str:
        return self._resolve_effort(
            self._get_enable_thinking(inputs), self._get_chat_template_arg('reasoning_effort', inputs))

    def _data_ids(self, text: str) -> List[int]:
        """Encode message data the way the checkpoint does (`allow_special=False`)."""
        if not text:
            return []
        tokenize_segment = getattr(self.tokenizer, 'tokenize_segment', None)
        if tokenize_segment is not None:
            return list(tokenize_segment(text, allow_special=False))
        return list(self.tokenizer(text, add_special_tokens=False, split_special_tokens=True)['input_ids'])

    @staticmethod
    def _token_backed(content) -> tuple:
        """Return ``(ids, mask)`` for a token-in-token-out response, else ``(None, None)``."""
        ids = mask = None
        if isinstance(content, list) and content and isinstance(content[0], int):
            ids = list(content)
        elif isinstance(content, dict):
            ids = content.get('token_ids', content.get('input_ids'))
            mask = content.get('loss_scale')
        if not isinstance(ids, list) or not all(isinstance(token, int) for token in ids):
            return None, None
        if mask is not None:
            if not isinstance(mask, list) or len(mask) != len(ids):
                raise ValueError('token-backed response loss_scale must align with token_ids')
            mask = [float(value) for value in mask]
        return list(ids), mask

    @classmethod
    def _content_parts(cls, content) -> List[str]:
        """Split content into text fragments and standalone ``<image>``/``<video>`` markers."""
        if content is None:
            return []
        if isinstance(content, str):
            return cls._split_media_tags(content)
        if not isinstance(content, list):
            raise ValueError(f'unsupported content type: {type(content).__name__}')
        parts = []
        for part in content:
            if isinstance(part, str):
                parts += cls._split_media_tags(part)
                continue
            part_type = part.get('type')
            if part_type in (None, 'text'):
                parts += cls._split_media_tags(part.get('text', ''))
            elif part_type in ('image', 'image_url'):
                parts.append('<image>')
            elif part_type in ('video', 'video_url'):
                parts.append('<video>')
            else:
                raise ValueError(f'qwen4_moe does not support content part type: {part_type!r}')
        return parts

    @staticmethod
    def _split_media_tags(text: str) -> List[str]:
        if '<image>' not in text and '<video>' not in text:
            return [text] if text else []
        return [piece for piece in re.split(r'(<image>|<video>)', text) if piece]

    @staticmethod
    def _trim_outer(parts: List[str]) -> List[str]:
        """Strip the content block's outer whitespace, stopping at a media marker."""
        for i, part in enumerate(parts):
            if part in MEDIA_TAGS:
                break
            parts[i] = part.lstrip()
            if parts[i]:
                break
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in MEDIA_TAGS:
                break
            parts[i] = parts[i].rstrip()
            if parts[i]:
                break
        return [part for part in parts if part]

    def _to_contexts(self, parts: List[str]) -> List[Context]:
        return [part if part in MEDIA_TAGS else self._data_ids(part) for part in parts]

    @staticmethod
    def _reasoning_text(reasoning) -> str:
        if reasoning is None:
            return ''
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            return ''.join(
                part if isinstance(part, str) else (
                    part.get('text', '') if isinstance(part, dict) and part.get('type') in (
                        None, 'text') else json.dumps(part, ensure_ascii=False)) for part in reasoning)
        return json.dumps(reasoning, ensure_ascii=False)

    def _tool_call_parts(self, tool_call: dict) -> List[Context]:
        function = tool_call.get('function', tool_call)
        body = format_tool_call_body(function.get('name', ''), function.get('arguments'))
        return [TOOL_CALL_O + '\n', self._data_ids(body), TOOL_CALL_C]

    def _tools_block_parts(self, tools) -> List[Context]:
        parts: List[Context] = [TOOLS_HEAD]
        for tool in tools:
            parts += [self._data_ids(json.dumps(self.agent_template.wrap_tool(tool), ensure_ascii=False)), '\n']
        parts += [TOOLS_TAIL, self._data_ids(TOOL_CALL_EXAMPLE), TOOL_CALL_C]
        return parts

    @staticmethod
    def _merge_tool_calls(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Fold `role='tool_call'` messages into the preceding assistant's `tool_calls`."""
        merged: List[Dict[str, Any]] = []
        for message in messages:
            if message['role'] != 'tool_call':
                merged.append(message)
                continue
            content = message['content']
            if isinstance(content, str):
                content = json.loads(content)
            tool_call = {
                'type': 'function',
                'id': content.get('id'),
                'function': {
                    'name': content.get('name') or content.get('function', {}).get('name'),
                    'arguments': content.get('arguments'),
                },
            }
            if not merged or merged[-1]['role'] != 'assistant':
                merged.append({'role': 'assistant', 'content': None})
            merged[-1].setdefault('tool_calls', []).append(tool_call)
            for key in ('loss', 'loss_scale'):
                if key in message:
                    merged[-1].setdefault(key, message[key])
        return merged

    def _assistant_parts(self, message: Dict[str, Any], *, is_history: bool, preserve_thinking: bool,
                         thinking_off: bool, is_last: bool, add_eos: bool) -> tuple:
        """Return ``(head, body, tail)``: the untrained opener, the response, the separator.

        Only ``body`` becomes the engine's response context, so the opener stays untrained and
        the message-level ``loss`` / ``loss_scale`` and the base strategy keep their meaning.
        """
        content = message.get('content')
        tool_calls = message.get('tool_calls') or []
        token_ids, mask = self._token_backed(content)
        end = IM_END if add_eos or (not is_last and token_ids is None) else None
        head: List[Context] = [f'{IM_START}assistant\n', THINK_O]
        if token_ids is not None:
            # The rollout prompt ends with the think opener, so a masked copy may be prepended;
            # keep exactly one opener and leave it on the prompt side.
            opener = [self._think_o_id] + ([self._think_c_id] if thinking_off else [])
            if token_ids[:len(opener)] == opener:
                token_ids = token_ids[len(opener):]
                mask = mask[len(opener):] if mask is not None else None
            # A sampled end token keeps its weight, even when it follows structured tool calls.
            if token_ids and token_ids[-1] == self._im_end_id:
                eos_id = token_ids.pop()
                end = IM_END if mask is None else {'token_ids': [eos_id], 'loss_scale': [mask.pop()]}
            if thinking_off:
                head.append(THINK_C)
            body: List[Context] = [{'token_ids': token_ids, 'loss_scale': mask} if mask is not None else token_ids]
        else:
            reasoning = message.get('reasoning_content')
            if reasoning is None:
                reasoning = message.get('reasoning')
            if (reasoning is None and isinstance(content, str) and content.startswith(THINK_O) and THINK_C in content):
                prefix, _, content = content.partition(THINK_C)
                reasoning = prefix[len(THINK_O):]
                content = content.lstrip('\n')
            reasoning_text = self._reasoning_text(reasoning).strip()
            if is_history and not preserve_thinking:
                reasoning_text = ''
            body = []
            if reasoning_text:
                body.append(self._data_ids(reasoning_text))
            if thinking_off and not reasoning_text:
                head.append(THINK_C)
            else:
                body.append(THINK_C)
            body += self._to_contexts(self._trim_outer(self._content_parts(content)))
        for tool_call in tool_calls:
            body += self._tool_call_parts(tool_call)
        if end is None:
            # Only intermediate turns need a separator. Keep it outside the sampled response.
            return head, body, [] if is_last else [IM_END, '\n']
        body.append(end)
        return head, body, ['\n']

    def _turn_parts(self, role: str, content) -> List[Context]:
        """user / system / tool turn: control frame plus untrained data."""
        token_ids, _ = self._token_backed(content)
        data = [token_ids] if token_ids is not None else self._to_contexts(self._content_parts(content))
        frame = {
            'user': (f'{IM_START}user\n', f'{IM_END}\n'),
            'system': (f'{IM_START}system\n', f'{IM_END}\n'),
            'tool': (f'{IM_START}tool\n', f'\n{IM_END}\n'),
        }[role]
        parts = [frame[0]] + data + [frame[1]]
        return parts

    def _swift_prepare_inputs(self, inputs: StdTemplateInputs) -> None:
        effort = self._get_effort(inputs)
        preserve_thinking = bool(self._get_preserve_thinking(inputs))
        messages = self._merge_tool_calls(inputs.messages)
        if (not self.is_training and messages and messages[-1]['role'] == 'assistant'
                and messages[-1].get('content') is None):
            messages.pop()
        add_eos = inputs.extra_kwargs.get('add_eos')
        if add_eos is None:
            # During causal LM inference the last assistant message may be a prefix to continue.
            add_eos = self.is_training or self.task_type != 'causal_lm'
        last_user = max((i for i, message in enumerate(messages) if message['role'] == 'user'), default=-1)
        for i, message in enumerate(messages):
            role = 'system' if message['role'] == 'developer' else message['role']
            if role not in ('system', 'user', 'assistant', 'tool'):
                raise ValueError(f'unsupported message role: {message["role"]!r}')
            if role == 'assistant':
                head, body, tail = self._assistant_parts(
                    message,
                    is_history=i < last_user,
                    preserve_thinking=preserve_thinking,
                    thinking_off=effort == 'off',
                    is_last=i == len(messages) - 1,
                    add_eos=bool(add_eos))
                message.update(content=body, _head=head, _tail=tail)
            else:
                message['content'] = self._turn_parts(role, message.get('content'))
            message['role'] = role
            for key in ('reasoning_content', 'reasoning', 'tool_calls'):
                message.pop(key, None)
        inputs.messages = messages

    @property
    def _im_end_id(self) -> int:
        return self.tokenizer.convert_tokens_to_ids(IM_END)

    @property
    def _think_o_id(self) -> int:
        return self.tokenizer.convert_tokens_to_ids(THINK_O)

    @property
    def _think_c_id(self) -> int:
        return self.tokenizer.convert_tokens_to_ids(THINK_C)

    def _system_turns(self, inputs: StdTemplateInputs, effort: str) -> List[List[Context]]:
        """The effort-instruction turn (always present, carries the tools block) plus the
        user system turn."""
        self.template_meta.check_system(inputs.system)
        has_system = inputs.system is not None or inputs.system_parts is not None
        raw = inputs.system_parts if inputs.system_parts is not None else inputs.system
        system_data = self._to_contexts(self._content_parts(raw))
        tools = self._tools_block_parts(inputs.tools) if inputs.tools else []
        first: List[Context] = [self._data_ids(f'Reasoning effort is set to {effort}.')]
        if tools:
            first += ['\n\n'] + tools
        turns = [[f'{IM_START}system\n'] + first + [f'{IM_END}\n']]
        if has_system:
            turns.append([f'{IM_START}system\n'] + system_data + [f'{IM_END}\n'])
        return turns

    def _swift_encode(self, inputs: StdTemplateInputs):
        effort = self._get_effort(inputs)
        messages = inputs.messages
        context_list: List[Context] = []
        context_types: List[ContextType] = []
        for turn in self._system_turns(inputs, effort):
            context_list += turn
            context_types += [ContextType.OTHER] * len(turn)

        synthetic: List[Dict[str, Any]] = []
        answer_len = 0
        for message in messages:
            if message['role'] != 'assistant':
                context_list += message['content']
                context_types += [ContextType.OTHER] * len(message['content'])
                continue
            head, tail = message.pop('_head'), message.pop('_tail')
            context_list += head
            context_types += [ContextType.OTHER] * len(head)
            synthetic += [{'role': 'user', 'content': ''}, message]
            context_list.append(message['content'])
            context_types.append(ContextType.RESPONSE)
            context_list += tail
            context_types += [ContextType.OTHER] * len(tail)
            answer_len = len(message['content'])

        if not self.is_training and (not messages or messages[-1]['role'] != 'assistant'):
            opener = [f'{IM_START}assistant\n', THINK_O] + ([THINK_C] if effort == 'off' else [])
            context_list += opener
            context_types += [ContextType.OTHER] * len(opener)
            answer_len = 0

        context_list, loss_scale_list = self.loss_scale(context_list, context_types, synthetic, **inputs.extra_kwargs)
        return context_list, loss_scale_list, answer_len

    def replace_tag(self, media_type, index, inputs):
        tokens = super().replace_tag(media_type, index, inputs)
        if media_type == 'video' and tokens == ['<|video_pad|>']:
            return ['<|vision_start|><|video_pad|><|vision_end|>']
        return tokens

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        if inputs.audios:
            raise ValueError('qwen4_moe does not support audio inputs.')
        encoded = Template._encode(self, inputs)
        if self.mode in {'vllm', 'lmdeploy', 'sglang'}:
            return encoded

        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded.get('labels')
        loss_scale = encoded.get('loss_scale')
        mm_mask = [False] * len(input_ids)
        if inputs.images:
            media_inputs = processor.image_processor(images=inputs.images, return_tensors='pt', do_resize=False)
            media_grid_thw = media_inputs['image_grid_thw']
            merge_length = processor.image_processor.merge_size**2
            idx_list = findall(input_ids, self.image_token_id)

            def _get_new_tokens(i):
                return [self.image_token_id] * (media_grid_thw[i].prod() // merge_length)

            input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask)
            encoded.update(media_inputs)
        if inputs.videos:
            kwargs = {**inputs.mm_processor_kwargs, 'do_resize': False, 'return_metadata': True, 'return_tensors': 'pt'}
            media_inputs, video_repls = processor._process_videos(inputs.videos, **kwargs)
            media_inputs.pop('video_metadata', None)
            idx_list = findall(input_ids, self.video_token_id)

            def _get_new_tokens(i):
                return self.tokenizer.tokenize_segment(video_repls[i], allow_special=True)

            input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask)
            encoded.update(media_inputs)
        encoded.update(input_ids=input_ids, labels=labels, loss_scale=loss_scale)
        if self.requires_mm_token_type_ids and any(mm_mask):
            encoded['mm_token_type_ids'] = self.create_mm_token_type_ids(input_ids, mm_mask)
        return encoded

    def prepare_engine_kwargs(self) -> Dict[str, Any]:
        self.require_capabilities(TemplateCapability.ENGINE_KWARGS)
        if self.mode == 'vllm':
            # vLLM registers Qwen4MoeForConditionalGeneration as an alias of the qwen4_exp
            # implementation (https://github.com/vllm-project/vllm/pull/71659). Older versions
            # only know the latter, so fall back to it instead of overriding unconditionally.
            from vllm.model_executor.models.registry import ModelRegistry
            if 'Qwen4MoeForConditionalGeneration' not in ModelRegistry.get_supported_archs():
                # model_type must be overridden alongside architectures: vLLM selects the config
                # class by model_type, and the qwen4_exp implementation rejects Qwen4MoeConfig.
                return {
                    'hf_overrides': {
                        'architectures': ['Qwen4ExpForConditionalGeneration'],
                        'model_type': 'qwen4_exp',
                    }
                }
        return super().prepare_engine_kwargs()

    def decode_generate_ids(self, generate_ids, *, is_finished=True, first_token=True, template_inputs=None, **kwargs):
        response = super().decode_generate_ids(
            generate_ids, is_finished=is_finished, first_token=first_token, template_inputs=template_inputs, **kwargs)
        messages = None if template_inputs is None else template_inputs.messages
        if (first_token and isinstance(response, str) and (not messages or messages[-1]['role'] != 'assistant')
                and self._get_effort(template_inputs) != 'off' and not self._get_response_prefix(template_inputs)):
            # `default_enable_thinking=None` leaves the base prefix empty on the default path,
            # so the think opener has to be restored here instead.
            response = THINK_O + response
        return response


register_template(
    QwenTemplateMeta(
        'qwen4_moe',
        template_cls=Qwen4MoeTemplate,
        prefix=[],
        prompt=[],
        chat_sep=[],
        suffix=[],
        system_prefix=['{{SYSTEM}}'],
        default_system=None,
        agent_template='qwen4_moe',
        # preserve_thinking=True comes from the Qwen3_8 default (dev keeps it instance-level)
        default_enable_thinking=None,
        thinking_prefix=THINK_O,
        non_thinking_prefix=THINK_O + THINK_C,
        is_thinking=True))

register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_5,
        template_cls=Qwen3_5Template,
        default_system=None,
        thinking_prefix='<think>\n',
        non_thinking_prefix='<think>\n\n</think>\n\n',
        agent_template='qwen3_5',
        is_thinking=True,
        # Fallback for checkpoints whose jinja cannot be probed (the 0.8B/2B default); checkpoints
        # shipping a jinja get their own default via _resolve_thinking_default_from_jinja.
        default_enable_thinking=False,
        detect_thinking_default_from_jinja=True,
    ))

register_template(
    QwenTemplateMeta(
        MLLMTemplateType.ovis_ocr2,
        template_cls=Qwen3_5Template,
        default_system=None,
        thinking_prefix='<think>\n',
        non_thinking_prefix='<think>\n\n</think>\n\n',
        agent_template='qwen3_5',
        is_thinking=False,
    ))


class Qwen3_5EmbTemplate(Qwen3_5Template):
    """UEmbed / WeMM-Embedding: a Qwen3.5 backbone read out by a last-token pooling head.

    v4 additionally overrode ``_post_encode`` to hand the model ``inputs_embeds`` and exposed
    ``prepare_pooling_params`` / ``extract_embedding``. v5 has no such template hooks: embedding
    training goes through the pooling patch selected by ``task_type`` in the SFT recipe, and
    inference pooling params come from ``builder.to_pooling_params``. Only the prompt side and the
    vLLM engine kwargs therefore carry over.
    """

    #: Whether an inference row ends with a generation prompt. UEmbed encodes
    #: `apply_chat_template(add_generation_prompt=True)`; WeMM encodes `add_generation_prompt=False`
    #: (its README recipe), so the query turns stand alone.
    inference_generation_prompt = True

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        if not self.is_training:
            # The base appends `template_meta.suffix` behind a response whenever
            # `is_training or task_type != "causal_lm"`, so an embedding row would carry the trained
            # answer's `<|im_end|>\n` plus the expanded eos run at inference too. The checkpoint's own
            # recipe ends the sequence with the tokenizer's tail run and nothing else, so the suffix
            # is suppressed here and `_swift_encode` appends the tail exactly once.
            inputs.extra_kwargs['add_eos'] = False
            if not self.inference_generation_prompt:
                inputs.extra_kwargs['add_generation_prompt'] = False
                return
        if inputs.messages and inputs.messages[-1]['role'] != 'assistant':
            inputs.messages.append({'role': 'assistant', 'content': ''})

    def _swift_encode(self, inputs: StdTemplateInputs):
        res, loss, answer_len = super()._swift_encode(inputs)
        # The checkpoint's tokenizer post-processor appends the pooling tail to every tokenized
        # conversation: a run of `<|endoftext|>` sized by `sparse_info.json`, or `<embedding>`. v5
        # renders the suffix only behind a trained answer, so at inference the tail is added here.
        if not self.is_training:
            for token in self.pooling_tail:
                res.append(token)
                loss.append(0.0)
        return res, loss, answer_len

    def init_processor(self, processor) -> None:
        super().init_processor(processor)
        # `sparse_info.json` states how many trailing <|endoftext|> the checkpoint pools over.
        base_eos_token = '<|endoftext|>'
        sparse_info_path = os.path.join(self.model_info.model_dir, 'sparse_info.json')
        num_eos_tokens = 0
        if os.path.exists(sparse_info_path):
            try:
                with open(sparse_info_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    raw_num = data.get('num_eos_tokens', 0)
                    if raw_num is not None:
                        num_eos_tokens = int(raw_num)
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logger.warning(f'Failed to parse sparse_info.json: {e}')
        self.num_eos_tokens = num_eos_tokens
        suffix = list(self.template_meta.suffix)
        if num_eos_tokens > 0:
            # the single eos placeholder grows into the run the pooling head reads
            suffix = [token for token in suffix if token != base_eos_token] + [base_eos_token] * num_eos_tokens
            self.template_meta.suffix = suffix
            # TemplateMeta.init derives suffix_stop / stop_words from the suffix, so re-run it.
            self.template_meta.init(self.tokenizer)
            logger.info(f"Set suffix to {num_eos_tokens} tokens of '{base_eos_token}' based on sparse_info.json")
        # everything behind the turn end is the pooling tail
        self.pooling_tail = [token for token in suffix if token != '<|im_end|>\n']

    def prepare_engine_kwargs(self) -> Dict[str, Any]:
        self.require_capabilities(TemplateCapability.ENGINE_KWARGS)
        if self.mode == 'vllm' and self.template_meta.template_type == MLLMTemplateType.qwen3_5_emb:
            from vllm.config import PoolerConfig

            return {
                'hf_overrides': {
                    'architectures': ['UEmbedForConditionalGeneration'],
                },
                'pooler_config': PoolerConfig(task='token_embed', pooling_type='ALL'),
            }
        return super().prepare_engine_kwargs()


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_5_emb,
        template_cls=Qwen3_5EmbTemplate,
        # the jinja renders a system block only when the conversation carries one
        default_system=None,
        suffix=['<|im_end|>\n', '<|endoftext|>'],
        thinking_prefix='<think>\n',
        non_thinking_prefix='<think>\n\n</think>\n\n',
        agent_template='qwen3_5',
        is_thinking=True,
    ))


class WeMMEmbeddingTemplate(Qwen3_5EmbTemplate):
    """WeMM-Embedding: its README recipe encodes `apply_chat_template(add_generation_prompt=False)`
    and reads the tokenizer's `<embedding>` tail, so an inference row is the query turns plus that
    one token -- no assistant turn, no generation prompt."""

    inference_generation_prompt = False


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.wemm_embedding,
        template_cls=WeMMEmbeddingTemplate,
        default_system=None,
        prompt=['<|im_start|>user\n{{QUERY}}<|im_end|>\n'],
        suffix=['<|im_end|>\n', '<embedding>'],
        stop_words=['<embedding>'],
        thinking_prefix='<think>\n',
        non_thinking_prefix='<think>\n\n</think>\n\n',
        agent_template='qwen3_5',
        is_thinking=True,
    ))


class Qwen3VLEmbTemplate(Qwen3VLTemplate):

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        if len(inputs.messages) % 2 == 1 and inputs.messages[-1]['role'] != 'assistant':
            inputs.messages.append({'role': 'assistant', 'content': ''})

    def _swift_encode(self, inputs: StdTemplateInputs):
        res, loss, answer_len = super()._swift_encode(inputs)
        # See Qwen3EmbTemplate: the ST pipeline tokenizes with add_special_tokens=True, appending
        # <|endoftext|> for the last-token pooling head.
        if not self.is_training and (not res or res[-1] != '<|endoftext|>'):
            res.append('<|endoftext|>')
            loss.append(0.0)
        return res, loss, answer_len


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_vl_emb,
        default_system="Represent the user's input.",
        suffix=['<|endoftext|>'],
        template_cls=Qwen3VLEmbTemplate,
    ))


class Qwen3VLRerankerTemplate(Qwen3VLTemplate):

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        # The reranker.jinja fills <Instruct> from the system message, so the system block and
        # the instruction are the same text (the judge prompt, not a retrieval sentence).
        instruction = inputs.system or qwen3_reranker_system
        query = inputs.messages[0]['content']
        document = inputs.messages[1]['content']
        user_message = '<Instruct>: ' + instruction + '<Query>:' + query + '\n' + '<Document>:' + document
        inputs.messages = [{'role': 'user', 'content': user_message}]
        return inputs


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_vl_reranker,
        default_system=qwen3_reranker_system,
        # the official jinja stops after the user block's <|im_end|>: no assistant opener at scoring
        opener_on_generation_prompt=False,
        template_cls=Qwen3VLRerankerTemplate,
    ))


# ref: trim to hop multiple so WhisperFeatureExtractor matches native HF (floor frames);
# vLLM pad_to_hop_length becomes no-op on pre-trimmed waveforms (GRPO train/rollout align).
def trim_audio_to_hop_length(x: np.ndarray, hop_length: int) -> np.ndarray:
    length = x.shape[-1]
    aligned = (length // hop_length) * hop_length
    if 0 < aligned < length:
        x = x[..., :aligned]
    return x


class Qwen2_5OmniTemplate(Qwen2_5VLTemplate):
    version = 'omni_v2_5'
    unsupported_capabilities = frozenset({TemplateCapability.HF_GENERATE})
    placeholder_tokens = ['<|IMAGE|>', '<|AUDIO|>', '<|VIDEO|>']
    _requires_mm_token_type_ids = False

    def init_processor(self, processor) -> None:
        if processor is None:
            return
        super().init_processor(processor)
        self.seconds_per_chunk = getattr(processor, 'seconds_per_chunk', None)
        self.position_id_per_seconds = getattr(processor, 'position_id_per_seconds', None)
        if self.seconds_per_chunk is None or self.position_id_per_seconds is None:
            videos_kwargs = getattr(processor, 'videos_kwargs', None) or {}
            if 'seconds_per_chunk' in videos_kwargs and 'position_id_per_seconds' in videos_kwargs:
                self.seconds_per_chunk = videos_kwargs['seconds_per_chunk']
                self.position_id_per_seconds = videos_kwargs['position_id_per_seconds']
                audio_defaults = getattr(processor, 'audio_kwargs', None)
            else:
                try:
                    if self.version == 'omni_v2_5':
                        from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import Qwen2_5OmniProcessorKwargs

                        defaults = Qwen2_5OmniProcessorKwargs._defaults
                    else:
                        from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import \
                            Qwen3OmniMoeProcessorKwargs

                        defaults = Qwen3OmniMoeProcessorKwargs._defaults
                    self.seconds_per_chunk = defaults['videos_kwargs']['seconds_per_chunk']
                    self.position_id_per_seconds = defaults['videos_kwargs']['position_id_per_seconds']
                    audio_defaults = defaults.setdefault('audio_kwargs', {})
                except (ImportError, AttributeError, KeyError) as e:
                    # transformers>=5.25 drops Qwen*ProcessorKwargs._defaults; the processor class
                    # attributes above are the supported source.
                    raise ValueError(
                        f'Cannot resolve omni video defaults for {self.version!r} from {type(processor).__name__}'
                    ) from e
        else:
            audio_defaults = getattr(processor, 'audio_kwargs', None)
        if self.version == 'omni_v3' and audio_defaults is not None:
            # Omni accepts variable-length audio; do not inherit Whisper's 30-second truncation.
            audio_defaults['truncation'] = False
        self.use_audio_in_video = get_env_args('use_audio_in_video', bool, False)
        self.sampling_rate = get_env_args('sampling_rate', int, self.processor.feature_extractor.sampling_rate)

    def _media_placeholder_text(self, inputs):
        text = ''
        for name, media in (('audio_token', inputs.audios), ('image_token', inputs.images), ('video_token',
                                                                                             inputs.videos)):
            if media:
                token = getattr(self.processor, name, None)
                if token is None:
                    raise AttributeError(f'{type(self.processor).__name__} has no {name!r} media placeholder.')
                text += token * len(media)
        return text

    def _trim_omni_v3_audios(self, audios):
        """Trim waveforms to hop-length multiple (omni_v3 only). Matches native HF floor framing."""
        if self.version != 'omni_v3' or not audios:
            return audios
        hop = self.processor.feature_extractor.hop_length
        trimmed = []
        for audio in audios:
            if isinstance(audio, tuple):
                # train: (wav, 'video'); vllm standalone: (wav, sr)
                trimmed.append((trim_audio_to_hop_length(audio[0], hop), audio[1]))
            elif isinstance(audio, np.ndarray):
                trimmed.append(trim_audio_to_hop_length(audio, hop))
            else:
                raise TypeError(f'unexpected audio type {type(audio)!r}; expected ndarray or (ndarray, meta)')
        return trimmed

    def _encode_truncated(self, inputs: StdTemplateInputs):
        encoded = super()._encode_truncated(inputs)
        if self.mode == 'vllm' and inputs.audios:
            inputs.audios = self._trim_omni_v3_audios(inputs.audios)
            if 'audios' in encoded:
                encoded['audios'] = inputs.audios
        return encoded

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        from qwen_omni_utils import fetch_image, fetch_video

        kwargs = {'image_patch_size': self.processor.image_processor.patch_size} if self.version == 'omni_v3' else {}
        sampling_rate = inputs.chat_template_kwargs.get('sampling_rate')
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        if self.mode == 'vllm':
            # https://github.com/modelscope/ms-swift/issues/8445
            inputs.mm_processor_kwargs['do_resize'] = False
        if media_type == 'image':
            inputs.images[index] = fetch_image({'image': inputs.images[index], **inputs.chat_template_kwargs}, **kwargs)
            if self.version == 'omni_v2_5':
                return ['<|vision_bos|><|IMAGE|><|vision_eos|>']
            elif self.version == 'omni_v3':
                return ['<|vision_start|><|image_pad|><|vision_end|>']
        elif media_type == 'audio':
            if self.mode != 'vllm':
                inputs.audios[index] = load_audio(inputs.audios[index], sampling_rate)
            if self.version == 'omni_v2_5':
                return ['<|audio_bos|><|AUDIO|><|audio_eos|>']
            elif self.version == 'omni_v3':
                return ['<|audio_start|><|audio_pad|><|audio_end|>']
        elif media_type == 'video':
            video = inputs.videos[index]
            video_inputs = {'video': video, **inputs.chat_template_kwargs}
            if isinstance(video, list):  # image list
                from qwen_omni_utils import vision_process

                video_inputs['sample_fps'] = vision_process.FPS
            _video, sample_fps = fetch_video(video_inputs, return_video_sample_fps=True, **kwargs)
            # Without the sampled fps the processor assumes 1.0, so video_second_per_grid (TMRoPE spacing,
            # audio/video interleaving) is wrong in both the transformers and the vllm path.
            inputs.mm_processor_kwargs.setdefault('fps', []).append(sample_fps)
            if isinstance(_video, torch.Tensor):
                _video = _video.to(torch.uint8)
            inputs.videos[index] = _video
            if self.use_audio_in_video:
                if isinstance(video, list):  # image list
                    raise ValueError('image list as video input does not support use_audio_in_video')
                audio = load_audio(video, sampling_rate)
                if self.mode != 'vllm':
                    inputs.audios.insert(inputs.audio_idx, (audio, 'video'))
                else:
                    inputs.audios.insert(inputs.audio_idx, audio)
                    inputs.mm_processor_kwargs['use_audio_in_video'] = True
                inputs.audio_idx += 1
                if self.version == 'omni_v2_5':
                    return ['<|vision_bos|><|audio_bos|><|VIDEO|><|audio_eos|><|vision_eos|>']
                elif self.version == 'omni_v3':
                    if self.mode == 'vllm':
                        return ['<|vision_start|><|video_pad|><|vision_end|>']
                    else:
                        return ['<|vision_start|><|audio_start|><|video_pad|><|audio_end|><|vision_end|>']
            if self.version == 'omni_v2_5':
                return ['<|vision_bos|><|VIDEO|><|vision_eos|>']
            elif self.version == 'omni_v3':
                return ['<|vision_start|><|video_pad|><|vision_end|>']

    def _get_feat_extract_output_lengths(self, input_lengths):
        if self.version == 'omni_v2_5':
            return ((input_lengths - 1) // 2 + 1 - 2) // 2 + 1
        elif self.version == 'omni_v3':
            input_lengths_leave = input_lengths % 100
            feat_lengths = (input_lengths_leave - 1) // 2 + 1
            return ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13

    def _get_new_tokens_use_audio_in_video(self, i, *, video_grid_thw, video_second_per_grid, audio_lengths,
                                           video_token_id, audio_token_id):
        merge_size = self.processor.image_processor.merge_size
        grid_thw = video_grid_thw[i]
        height = grid_thw[1] // merge_size
        width = grid_thw[2] // merge_size
        audio_token_indices = torch.arange(audio_lengths[i])
        video_token_indices = torch.arange(grid_thw[0]).reshape(-1, 1, 1)

        video_token_indices = torch.broadcast_to(video_token_indices,
                                                 (video_token_indices.shape[0], height, width)).reshape(-1)
        video_token_indices = video_token_indices * video_second_per_grid[i] * self.position_id_per_seconds
        if self.version == 'omni_v2_5':
            tokens_per_chunk = int(self.position_id_per_seconds * self.seconds_per_chunk)
            video_chunk_indexes = self.processor.get_chunked_index(video_token_indices, tokens_per_chunk)
            audio_chunk_indexes = self.processor.get_chunked_index(audio_token_indices, tokens_per_chunk)

            res = []
            for j in range(max(len(video_chunk_indexes), len(audio_chunk_indexes))):
                if j < len(video_chunk_indexes):
                    video_seq_length = video_chunk_indexes[j][1] - video_chunk_indexes[j][0]
                    res += video_token_id * video_seq_length
                if j < len(audio_chunk_indexes):
                    audio_seq_length = audio_chunk_indexes[j][1] - audio_chunk_indexes[j][0]
                    res += audio_token_id * audio_seq_length
            return res
        elif self.version == 'omni_v3':
            res = []
            video_data_index, audio_data_index = 0, 0
            while video_data_index < len(video_token_indices) and audio_data_index < len(audio_token_indices):
                if video_token_indices[video_data_index] <= audio_token_indices[audio_data_index]:
                    res += video_token_id
                    video_data_index += 1
                else:
                    res += audio_token_id
                    audio_data_index += 1
            if video_data_index < len(video_token_indices):
                res += video_token_id * (len(video_token_indices) - video_data_index)
            if audio_data_index < len(audio_token_indices):
                res += audio_token_id * (len(audio_token_indices) - audio_data_index)
            return res

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = Template._encode(self, inputs)
        inputs.audios = self._trim_omni_v3_audios(inputs.audios)
        processor = self.processor
        video_audios_mask = []
        for i, audio in enumerate(inputs.audios):
            if isinstance(audio, tuple) and audio[1] == 'video':
                inputs.audios[i] = audio[0]
                video_audios_mask.append(True)
            else:
                video_audios_mask.append(False)
        video_audios_mask = torch.tensor(video_audios_mask)
        media_inputs = processor(
            text=self._media_placeholder_text(inputs),
            audio=inputs.audios or None,
            images=inputs.images or None,
            videos=inputs.videos or None,
            do_resize=False,
            return_tensors='pt',
        )
        media_inputs.pop('input_ids')
        media_inputs.pop('attention_mask')
        media_inputs = to_float_dtype(media_inputs, self.model_info.torch_dtype)
        # The processor gets pre-sampled frames (no fps) and defaults fps=1.0; override
        # video_second_per_grid with the sampling fps so temporal ids / interleaving are right.
        fps = inputs.mm_processor_kwargs.get('fps')
        if inputs.videos and fps and 'video_second_per_grid' in media_inputs:
            video_processor = getattr(processor, 'video_processor', None) or processor.image_processor
            media_inputs['video_second_per_grid'] = [video_processor.temporal_patch_size / tmp for tmp in fps]
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        config = self.config.thinker_config
        # audio
        if self.version == 'omni_v3':
            audio_token_id = [config.audio_token_id]
        else:
            audio_token_id = self._tokenize('<|AUDIO|>')
        idx_list = findall(input_ids, audio_token_id)
        feature_attention_mask = media_inputs.get('feature_attention_mask')
        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            audio_lengths = self._get_feat_extract_output_lengths(audio_feature_lengths)
        else:
            audio_lengths = None
        audio_lengths_origin = audio_lengths
        if idx_list:
            if self.use_audio_in_video:
                audio_lengths = audio_lengths[~video_audios_mask]

            def _get_new_audio_tokens(i):
                return audio_token_id * audio_lengths[i]

            input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                _get_new_audio_tokens)

        for media_type in ['image', 'video']:
            if self.version == 'omni_v3':
                token_id = [getattr(config, f'{media_type}_token_id')]
            else:
                token = f'<|{media_type.upper()}|>'
                token_id = self._tokenize(token)
            idx_list = findall(input_ids, token_id)
            if idx_list:
                merge_size = processor.image_processor.merge_size
                media_grid_thw = media_inputs.get(f'{media_type}_grid_thw')
                if media_type == 'video' and self.use_audio_in_video:
                    audio_lengths = audio_lengths_origin[video_audios_mask]
                    video_second_per_grid = media_inputs['video_second_per_grid']
                    _get_new_tokens_use_audio_in_video = partial(
                        self._get_new_tokens_use_audio_in_video,
                        video_grid_thw=media_grid_thw,
                        video_second_per_grid=video_second_per_grid,
                        audio_lengths=audio_lengths,
                        video_token_id=token_id,
                        audio_token_id=audio_token_id,
                    )
                    input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                        _get_new_tokens_use_audio_in_video)

                else:

                    def _get_new_tokens(i, media_grid_thw=media_grid_thw, merge_size=merge_size, token_id=token_id):
                        token_len = media_grid_thw[i].prod() // (merge_size**2)
                        return token_id * token_len

                    input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                        _get_new_tokens)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        encoded.update(media_inputs)
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs

        input_ids = inputs['input_ids']
        input_features = inputs.get('input_features')
        feature_attention_mask = inputs.get('feature_attention_mask')

        base_model = self.get_base_model(model)
        thinker = base_model.thinker
        inputs_embeds = thinker.get_input_embeddings()(input_ids)
        thinker_config = base_model.config.thinker_config
        visual = getattr(thinker, 'visual', None)
        if visual is None:
            visual = thinker.model.visual
        inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, visual, self.processor, thinker_config)
        if input_features is not None:
            audio_res = thinker.get_audio_features(input_features, feature_attention_mask)
            if hasattr(audio_res, 'last_hidden_state'):
                audio_embeds = audio_res.last_hidden_state
            else:
                audio_embeds = audio_res
            audio_mask = (input_ids == thinker_config.audio_token_index).unsqueeze(-1).expand_as(inputs_embeds)
            audio_embeds = audio_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_embeds)

        return {'inputs_embeds': inputs_embeds}

    def _get_get_rope_index(self):
        return self._get_model().thinker.get_rope_index

    def _get_position_ids(self, inputs: Dict[str, Any]):
        if not self.is_training:
            return {}
        feature_attention_mask = inputs.get('feature_attention_mask')
        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None
        video_second_per_grid = inputs.pop('video_second_per_grid', None)
        input_ids = inputs['input_ids']
        attention_mask = inputs.get('attention_mask_2d')
        if attention_mask is None:
            attention_mask = inputs.get('attention_mask')
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        position_ids, _ = self._get_get_rope_index()(
            input_ids,
            inputs.get('image_grid_thw'),
            inputs.get('video_grid_thw'),
            attention_mask,
            self.use_audio_in_video,
            audio_feature_lengths,
            video_second_per_grid,
        )
        if torch.is_floating_point(position_ids):
            position_ids = position_ids.to(torch.int64)
        return {'position_ids': self._concat_text_position_ids(position_ids)}

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        video_second_per_grid = self.gather_list(batch, 'video_second_per_grid')
        if video_second_per_grid:
            res['video_second_per_grid'] = video_second_per_grid
        input_features = [b['input_features'] for b in batch if b.get('input_features') is not None]
        feature_attention_mask = [
            b['feature_attention_mask'] for b in batch if b.get('feature_attention_mask') is not None
        ]
        if input_features:
            if self.version == 'omni_v3':
                max_length = max(input_feature.shape[-1] for input_feature in input_features)
                for i, input_feature in enumerate(input_features):
                    mask = feature_attention_mask[i]
                    input_features[i] = F.pad(input_feature, (0, max_length - input_feature.shape[-1]))
                    feature_attention_mask[i] = F.pad(mask, (0, max_length - mask.shape[-1]))
            res['input_features'] = torch.concat(input_features)
            res['feature_attention_mask'] = torch.concat(feature_attention_mask)
        return res

    def generate(self, model, *args, **kwargs):
        self.require_capabilities(TemplateCapability.HF_GENERATE)


register_template(QwenTemplateMeta(MLLMTemplateType.qwen2_5_omni, template_cls=Qwen2_5OmniTemplate))


class Qwen3OmniTemplate(Qwen2_5OmniTemplate):
    version = 'omni_v3'
    norm_bbox = 'norm1000'
    placeholder_tokens = ['<|image_pad|>', '<|audio_pad|>', '<|video_pad|>']

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return inputs

    def _add_non_thinking_prefix(self, inputs, thinking_prefix='<think>') -> None:
        # The jinja counts a user turn as the query only when its content is a string; a
        # parts-form conversation has none, so the final response renders no empty think block.
        if inputs.content_parts:
            return
        super()._add_non_thinking_prefix(inputs, thinking_prefix)


register_template(
    # The shipped Omni jinja ends at the assistant opener (no think prefill) but renders the
    # empty think block on the final training response; string arguments go verbatim (qwen3 agent).
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_omni,
        template_cls=Qwen3OmniTemplate,
        default_system=None,
        agent_template='qwen3',
        train_final_think_block='<think>\n\n</think>\n\n',
    ))


def _qwen3_asr_get_feat_extract_output_lengths(input_lengths):
    """Qwen3-ASR Conv2d encoder output length: chunks of 100 frames, 13 tokens each."""
    input_lengths_leave = input_lengths % 100
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    output_lengths = ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
    return output_lengths


class Qwen3ASRTemplate(Template):
    placeholder_tokens = ['<|audio_pad|>']
    support_padding_free = True

    def init_env_args(self) -> None:
        super().init_env_args()
        self.sampling_rate = get_env_args('sampling_rate', int, self.processor.feature_extractor.sampling_rate)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'audio'
        return ['<|audio_start|><|audio_pad|><|audio_end|>']

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        # Qwen3-ASR generates "language {Language}<asr_text>{transcript}"; prepend that envelope
        # to training responses lacking it (a bare transcript fights the pretrained prior).
        if not self.is_training:
            return
        language = inputs.chat_template_kwargs.get('language', 'Chinese')
        envelope = f'language {language}<asr_text>'
        for message in inputs.messages:
            content = message.get('content')
            if message.get('role') == 'assistant' and isinstance(content, str) and '<asr_text>' not in content:
                message['content'] = envelope + content

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        sampling_rate = inputs.chat_template_kwargs.get('sampling_rate')
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        if inputs.audios:
            audios = load_batch(inputs.audios, load_func=partial(load_audio, sampling_rate=sampling_rate))
            audio_inputs = self.processor.feature_extractor(
                audios,
                sampling_rate=sampling_rate,
                return_attention_mask=True,
                return_tensors='pt',
                padding=True,
                truncation=False,
            )
            audio_inputs['feature_attention_mask'] = audio_inputs.pop('attention_mask')
            audio_inputs['input_features'] = to_float_dtype(audio_inputs['input_features'], self.model_info.torch_dtype)
            encoded.update(audio_inputs)

            input_ids = encoded['input_ids']
            labels = encoded['labels']
            loss_scale = encoded.get('loss_scale')
            audio_token_id = self._tokenize('<|audio_pad|>')
            idx_list = findall(input_ids, audio_token_id)

            if idx_list:
                feature_attention_mask = audio_inputs.get('feature_attention_mask')
                if feature_attention_mask is not None:
                    audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
                    audio_lengths = _qwen3_asr_get_feat_extract_output_lengths(audio_feature_lengths)

                    def _get_new_audio_tokens(i):
                        return audio_token_id * int(audio_lengths[i])

                    input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                        _get_new_audio_tokens)
                    encoded['input_ids'] = input_ids
                    encoded['labels'] = labels
                    encoded['loss_scale'] = loss_scale

        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        input_features = [b['input_features'] for b in batch if b.get('input_features') is not None]
        feature_attention_mask = [
            b['feature_attention_mask'] for b in batch if b.get('feature_attention_mask') is not None
        ]
        if input_features:
            max_length = max(input_feature.shape[-1] for input_feature in input_features)
            for i, input_feature in enumerate(input_features):
                mask = feature_attention_mask[i]
                input_features[i] = F.pad(input_feature, (0, max_length - input_feature.shape[-1]))
                feature_attention_mask[i] = F.pad(mask, (0, max_length - mask.shape[-1]))
            res['input_features'] = torch.concat(input_features)
            res['feature_attention_mask'] = torch.concat(feature_attention_mask)
        return res


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen3_asr,
        template_cls=Qwen3ASRTemplate,
        # The '<|im_start|>system\n<|im_end|>\n' prefix is present even without a system
        # message; align with the qwen3_asr template.
        system_prefix=None,
        default_system=None,
        prefix=['<|im_start|>system\n{{SYSTEM}}<|im_end|>\n'],
    ))


class Qwen3TTSTemplate(Template):
    # ref: https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning
    unsupported_capabilities = frozenset({TemplateCapability.CUSTOM_COLLATOR, TemplateCapability.CUSTOM_SFT_LOSS})
    support_padding_free = False
    media_requires_text = True
    use_model = True
    model_accepts_loss_kwargs = False

    def init_env_args(self) -> None:
        super().init_env_args()
        self._config_initialized = False
        self.target_speaker_embedding = None
        # Cache TTS config values for data collation
        config = self.config
        self._tts_pad_token_id = config.tts_pad_token_id
        self._tts_bos_token_id = config.tts_bos_token_id
        self._tts_eos_token_id = config.tts_eos_token_id
        talker_config = config.talker_config
        self._codec_nothink_id = talker_config.codec_nothink_id
        self._codec_think_bos_id = talker_config.codec_think_bos_id
        self._codec_think_eos_id = talker_config.codec_think_eos_id
        self._codec_pad_id = talker_config.codec_pad_id
        self._codec_bos_id = talker_config.codec_bos_id
        self._codec_eos_token_id = talker_config.codec_eos_token_id

    @staticmethod
    def _extract_ref_mel(ref_audio_path: str) -> torch.Tensor:
        """Extract mel spectrogram from reference audio for speaker embedding."""
        import librosa
        from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

        audio, sr = librosa.load(ref_audio_path, sr=None, mono=True)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)
        if sr != 24000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=24000)
        mels = mel_spectrogram(
            torch.from_numpy(audio.astype(np.float32)).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=24000,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)  # [1, mel_len, 128]
        return mels

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        """Override to skip _add_default_tags since audios here are targets, not inputs."""
        pass

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        # Get text from messages (assistant content)
        text = inputs.messages[-1]['content'] if inputs.messages else ''

        # Build TTS text with assistant markers
        tts_text = f'<|im_start|>assistant\n{text}'
        text_ids = self._tokenize(tts_text)

        # Get audio codes (pre-extracted or online)
        audio_codes = inputs.extra_kwargs.get('audio_codes')
        if audio_codes is None:
            audio_path = inputs.audios[0] if inputs.audios else None
            if audio_path:
                tts_tokenizer = self.processor.tts_tokenizer
                enc_res = tts_tokenizer.encode([audio_path])
                audio_codes = enc_res.audio_codes[0].cpu().tolist()
        assert audio_codes is not None, "Either 'audio_codes' or 'audio'/'audios' must be provided in the dataset."
        audio_codes = torch.tensor(audio_codes, dtype=torch.long)  # [t, 16]

        # Extract mel spectrogram from reference audio
        ref_audios = inputs.extra_kwargs.get('ref_audios')
        ref_audio_path = ref_audios[0]
        assert ref_audio_path is not None, "'ref_audios' must be provided in the dataset."
        ref_mel = self._extract_ref_mel(ref_audio_path)  # [1, mel_len, 128]

        return {
            'input_ids': text_ids,  # dummy for length tracking
            'labels': None,
            'tts_audio_codes': audio_codes,  # [codec_len, 16]
            'tts_ref_mel': ref_mel,  # [1, mel_len, 128]
        }

    def compute_sft_loss(self, model, inputs, num_items_in_batch=None, trainer=None):
        """Compute the TTS-native loss."""
        self.require_capabilities(TemplateCapability.CUSTOM_SFT_LOSS)
        # Extract speaker_embedding from ref_mels and cache for checkpoint post-processing
        if 'ref_mels' in inputs:
            base_model = model.module if hasattr(model, 'module') else model
            with torch.no_grad():
                speaker_embedding = base_model.speaker_encoder(inputs['ref_mels'].to(base_model.device).to(
                    base_model.dtype)).detach()
            if self.target_speaker_embedding is None:
                self.target_speaker_embedding = speaker_embedding.cpu()
            inputs.pop('ref_mels')
            inputs['speaker_embedding'] = speaker_embedding
        outputs = model(**inputs)
        return outputs

    def save_callback(self, model, output_dir):
        """Custom save: drop speaker_encoder weights and inject target_speaker_embedding
        into codec_embedding.weight[3000]."""
        shutil.copytree(model.config.name_or_path, output_dir, dirs_exist_ok=True)
        with open(os.path.join(model.config.name_or_path, 'config.json'), 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        speaker_name = get_env_args('speaker_name', str, 'speaker_test')
        config_dict['tts_model_type'] = 'custom_voice'
        config_dict['talker_config']['spk_id'] = {speaker_name: 3000}
        config_dict['talker_config']['spk_is_dialect'] = {speaker_name: False}
        from safetensors.torch import save_file
        from transformers.modeling_utils import unwrap_model

        base_model = unwrap_model(model)
        state_dict = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}

        # 1. Drop speaker_encoder keys
        keys_to_drop = [k for k in state_dict if k.startswith('speaker_encoder')]
        for k in keys_to_drop:
            del state_dict[k]

        # 2. Inject target_speaker_embedding into codec_embedding.weight[3000]
        emb_key = 'talker.model.codec_embedding.weight'
        if self.target_speaker_embedding is not None and emb_key in state_dict:
            weight = state_dict[emb_key]
            state_dict[emb_key][3000] = self.target_speaker_embedding[0].to(weight.dtype)

        save_file(state_dict, os.path.join(output_dir, 'model.safetensors'))
        # Save config
        with open(os.path.join(output_dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _prepare_media_row(row: Dict[str, Any], media: Dict[str, Any]) -> None:
        media['_text_input_ids'] = list(row['input_ids'])

    def data_collator(self, batch: List[Dict[str, Any]], *, padding_to=None) -> Dict[str, Any]:
        """Build the TTS dual-channel batch."""
        self.require_capabilities(TemplateCapability.CUSTOM_COLLATOR)
        item_length = [len(b['input_ids']) + b['tts_audio_codes'].shape[0] for b in batch]
        max_length = max(item_length) + 8
        b_size, t = len(batch), max_length

        input_ids = torch.zeros((b_size, t, 2), dtype=torch.long)
        codec_ids = torch.zeros((b_size, t, 16), dtype=torch.long)
        text_embedding_mask = torch.zeros((b_size, t), dtype=torch.bool)
        codec_embedding_mask = torch.zeros((b_size, t), dtype=torch.bool)
        codec_mask = torch.zeros((b_size, t), dtype=torch.bool)
        attention_mask = torch.zeros((b_size, t), dtype=torch.long)
        codec_0_labels = torch.full((b_size, t), -100, dtype=torch.long)

        for i, data in enumerate(batch):
            text_ids = torch.tensor(data['input_ids'])  # [text_len]
            audio_codes = data['tts_audio_codes']  # [codec_len, 16]
            audio_codec_0 = audio_codes[:, 0]

            text_ids_len = len(text_ids)
            codec_ids_len = audio_codec_0.shape[0]

            # === Text channel ===
            input_ids[i, :3, 0] = text_ids[:3]
            input_ids[i, 3:7, 0] = self._tts_pad_token_id
            input_ids[i, 7, 0] = self._tts_bos_token_id
            input_ids[i, 8:8 + text_ids_len - 3, 0] = text_ids[3:]
            input_ids[i, 8 + text_ids_len - 3, 0] = self._tts_eos_token_id
            input_ids[i, 8 + text_ids_len - 2:8 + text_ids_len + codec_ids_len, 0] = self._tts_pad_token_id
            text_embedding_mask[i, :8 + text_ids_len + codec_ids_len] = True

            # === Codec channel ===
            input_ids[i, 3:8, 1] = torch.tensor([
                self._codec_nothink_id,
                self._codec_think_bos_id,
                self._codec_think_eos_id,
                0,  # placeholder for speaker embedding
                self._codec_pad_id,
            ])
            input_ids[i, 8:8 + text_ids_len - 3, 1] = self._codec_pad_id
            input_ids[i, 8 + text_ids_len - 3, 1] = self._codec_pad_id
            input_ids[i, 8 + text_ids_len - 2, 1] = self._codec_bos_id
            input_ids[i, 8 + text_ids_len - 1:8 + text_ids_len - 1 + codec_ids_len, 1] = audio_codec_0
            input_ids[i, 8 + text_ids_len - 1 + codec_ids_len, 1] = self._codec_eos_token_id

            # === Labels (codec layer 0) ===
            codec_0_labels[i, 8 + text_ids_len - 1:8 + text_ids_len - 1 + codec_ids_len] = audio_codec_0
            codec_0_labels[i, 8 + text_ids_len - 1 + codec_ids_len] = self._codec_eos_token_id

            # === Sub-talker codec IDs ===
            codec_ids[i, 8 + text_ids_len - 1:8 + text_ids_len - 1 + codec_ids_len, :] = audio_codes

            # === Masks ===
            codec_embedding_mask[i, 3:8 + text_ids_len + codec_ids_len] = True
            codec_embedding_mask[i, 6] = False  # speaker embedding position
            codec_mask[i, 8 + text_ids_len - 1:8 + text_ids_len - 1 + codec_ids_len] = True
            attention_mask[i, :8 + text_ids_len + codec_ids_len] = True

        ref_mels = torch.cat([data['tts_ref_mel'] for data in batch], dim=0)

        return {
            'input_ids': input_ids,
            'ref_mels': ref_mels,
            'attention_mask': attention_mask,
            'text_embedding_mask': text_embedding_mask.unsqueeze(-1),
            'codec_embedding_mask': codec_embedding_mask.unsqueeze(-1),
            'labels': codec_0_labels,
            'codec_0_labels': codec_0_labels,
            'codec_ids': codec_ids,
            'codec_mask': codec_mask,
        }

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        rows = [{
            'input_ids': row.pop('_text_input_ids'),
            'tts_audio_codes': row.pop('tts_audio_codes'),
            'tts_ref_mel': row.pop('tts_ref_mel'),
        } for row in batch]
        return self.data_collator(rows)


register_template(QwenTemplateMeta(
    MLLMTemplateType.qwen3_tts,
    template_cls=Qwen3TTSTemplate,
    default_system=None,
))


class Ovis1_6Template(Template):
    skip_prompt = False
    use_model = True

    def init_env_args(self):
        super().init_env_args()
        self.max_partition = get_env_args('max_partition', int, 9)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        return [[-200], '\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        idx_list = findall(input_ids, [-200])
        added_tokens_len = 0
        pixel_values = []
        for i, idx in enumerate(idx_list):
            raw_pixel_values, image_placeholders = self.model.visual_tokenizer.preprocess_image(
                images[i], max_partition=self.max_partition)
            input_ids = input_ids[:idx] + image_placeholders + input_ids[idx + 1:]
            if labels is not None:
                labels = labels[:idx] + [-100] * len(image_placeholders) + labels[idx + 1:]
            pixel_values.append(raw_pixel_values)
            added_tokens_len += len(image_placeholders) - 1
        dtype = self.model.visual_tokenizer.dtype
        if pixel_values:
            pixel_values = torch.cat(pixel_values, dim=0).to(dtype)
        else:
            pixel_values = torch.zeros((1, 3, 384, 384), dtype=dtype)  # dummpy
        encoded.update({'input_ids': input_ids, 'labels': labels})
        encoded['pixel_values'] = [pixel_values]
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        padding_side = self.padding_side if self.is_training else 'left'
        if self.max_length is not None:
            model.config.multimodal_max_length = self.max_length
        input_ids = inputs['input_ids']
        labels = inputs.get('labels')
        if labels is None:
            labels = input_ids.new_full(input_ids.shape, -100)
        _, inputs_embeds, labels, attention_mask = model.merge_multimodal(
            text_input_ids=input_ids,
            text_attention_masks=torch.ones_like(input_ids),  # not use, only compat
            text_labels=labels,
            pixel_values=inputs['pixel_values'],
            left_padding=padding_side == 'left',
        )
        if inputs.get('labels') is None:
            labels = None
        return {'inputs_embeds': inputs_embeds, 'labels': labels, 'attention_mask': attention_mask}

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        pixel_values = self.gather_list(batch, 'pixel_values')
        res = super()._data_collator_mm_data(batch)
        if pixel_values:
            res['pixel_values'] = pixel_values
        return res


register_template(
    TemplateMeta(
        MLLMTemplateType.ovis1_6,
        prefix=['<bos>'],
        prompt=['<start_of_turn>user\n{{QUERY}}<end_of_turn>\n<start_of_turn>model\n'],
        chat_sep=['<end_of_turn>\n'],
        suffix=['<end_of_turn>'],
        system_prefix=['<bos><start_of_turn>system\n{{SYSTEM}}<end_of_turn>\n'],
        template_cls=Ovis1_6Template,
    ))

register_template(
    Llama3TemplateMeta(
        MLLMTemplateType.ovis1_6_llama3,
        default_system='You are a helpful and honest multimodal assistant.',
        template_cls=Ovis1_6Template,
        agent_template=None,
    ))


class Ovis2Template(Ovis1_6Template):
    placeholder_tokens = ['<|image_pad|>', '<|video_pad|>']
    NFRAMES = 12

    def init_env_args(self):
        super().init_env_args()
        self.nframes = get_env_args('nframes', int, self.NFRAMES)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        if media_type == 'image':
            if self.mode == 'vllm':
                return ['<image>\n']
            return [[-200], '\n']
        elif media_type == 'video':
            inputs.images = load_video_ovis2(inputs.videos[index], self.nframes)
            return [[-200] * self.nframes, '\n']


register_template(QwenTemplateMeta(
    MLLMTemplateType.ovis2,
    template_cls=Ovis2Template,
))


class Ovis2_5Template(Template):
    use_model = True
    skip_prompt = False
    support_padding_free = True

    def init_env_args(self) -> None:
        super().init_env_args()
        self.min_pixels = get_env_args('min_pixels', int, 448 * 448)
        self.max_pixels = get_env_args('max_pixels', int, 1344 * 1792)
        self.video_max_pixels = get_env_args('video_max_pixels', int, 896 * 896)
        self.num_frames = get_env_args('num_frames', int, 8)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        if media_type == 'image':
            if self.mode == 'vllm':
                return ['<image>']
            else:
                return [[-200], '\n']
        elif media_type == 'video':
            if self.mode == 'vllm':
                return ['<video>']
            else:
                inputs.images = load_video_ovis2_5(inputs.videos[index], self.num_frames)
                return [[-200], '\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images
        input_ids = encoded['input_ids']
        visual_tokenizer = self._get_model().visual_tokenizer
        idx_list = findall(input_ids, [-200])
        if inputs.videos:
            assert len(inputs.videos) == 1, 'only support single video'
            encoded['pixel_values'], encoded['grid_thws'] = visual_tokenizer.preprocess(
                video=inputs.images, min_pixels=self.min_pixels, max_pixels=self.video_max_pixels)
            num_video_tokens = encoded['grid_thws'].prod(dim=-1)
            num_video_tokens //= visual_tokenizer.vit.config.hidden_stride**2
            num_video_tokens //= visual_tokenizer.vit.config.temporal_patch_size

            def _get_new_tokens(i):
                token_len = num_video_tokens[i].item()
                return [-303] + [-300] * token_len + [-304]

            input_ids, encoded['labels'], encoded['loss_scale'] = self._extend_tokens(
                input_ids, encoded['labels'], encoded['loss_scale'], idx_list, _get_new_tokens)
        elif images:
            pixel_values, grid_thws = zip(
                *(visual_tokenizer.preprocess(image=image, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
                  for image in images))
            encoded['pixel_values'] = torch.cat(pixel_values, dim=0)
            encoded['grid_thws'] = torch.cat(grid_thws, dim=0)

            num_image_atoms = encoded['grid_thws'].prod(dim=-1)
            num_image_atoms //= visual_tokenizer.vit.config.hidden_stride**2
            num_image_atoms //= visual_tokenizer.vit.config.temporal_patch_size

            def _get_new_tokens(i):
                token_len = num_image_atoms[i].item()
                return [-301] + [-300] * token_len + [-302]

            input_ids, encoded['labels'], encoded['loss_scale'] = self._extend_tokens(
                input_ids, encoded['labels'], encoded['loss_scale'], idx_list, _get_new_tokens)

        encoded['input_ids'] = input_ids
        return encoded

    def _post_encode(self, model: nn.Module, inputs: Dict[str, Any]) -> Dict[str, Any]:
        input_ids = inputs['input_ids']
        pixel_values = inputs.get('pixel_values', None)
        grid_thws = inputs.get('grid_thws')
        INDICATOR_IDS = [-301, -302, -303, -304]
        VISUAL_ATOM_ID = -300
        placeholder_token_mask = torch.lt(input_ids, 0)
        inputs_embeds = model.get_wte()(torch.masked_fill(input_ids, placeholder_token_mask, 0))

        if pixel_values is not None or swift_is_zero3_enabled():
            visual_indicator_embeds = model.vte(model.indicator_token_indices).to(
                dtype=inputs_embeds.dtype, device=inputs_embeds.device)
            for i, indicator_id in enumerate(INDICATOR_IDS):
                inputs_embeds[input_ids == indicator_id] = visual_indicator_embeds[i]
        if pixel_values is not None:
            visual_tokens = model.visual_tokenizer(pixel_values, grid_thws)
            visual_embeds = model.vte(visual_tokens).to(dtype=inputs_embeds.dtype, device=inputs_embeds.device)
            inputs_embeds[input_ids == VISUAL_ATOM_ID] = visual_embeds
        elif swift_is_zero3_enabled():
            pixel_values, grid_thws = model.visual_tokenizer.preprocess(
                Image.new('RGB', (32, 32), (0, 0, 0)), min_pixels=self.min_pixels, max_pixels=self.max_pixels)
            pixel_values = pixel_values.to(device=inputs_embeds.device)
            grid_thws = grid_thws.to(device=inputs_embeds.device)
            visual_tokens = model.visual_tokenizer(pixel_values, grid_thws)
            visual_embeds = model.vte(visual_tokens).to(dtype=inputs_embeds.dtype, device=inputs_embeds.device)
            inputs_embeds = inputs_embeds + visual_embeds.mean() * 0.0

        return {'inputs_embeds': inputs_embeds}

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        grid_thws = self.concat_tensor(batch, 'grid_thws', 0)
        if grid_thws is not None:
            res['grid_thws'] = grid_thws
        return res


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.ovis2_5,
        template_cls=Ovis2_5Template,
        default_system=None,
        is_thinking=True,
        default_enable_thinking=True,
    ))


@dataclass
class MarcoO1TemplateMeta(QwenTemplateMeta):
    # Exact text of the shipped jinja's built-in system block: keep every space, the doubled character
    # in the math clause and the space after the comma, exactly as the jinja renders them.
    default_system: Optional[str] = ('\n'
                                     '你是一个经过良好训练的AI助手，你的名字是Marco-o1.由阿里国际数字商业集团的AI Business创造.\n'
                                     '        \n'
                                     '## 重要！！！！！\n'
                                     '当你回答问题时，你的思考应该在<Thought>内完成，<Output>内输出你的结果。\n'
                                     '<Thought>应该尽可能是英文，但是有2个特例，一个是对原文中的引用，另一个是是数学应该使用markdown格式，'
                                     '<Output>内的输出需要遵循用户输入的语言。\n'
                                     '        ')


register_template(MarcoO1TemplateMeta(LLMTemplateType.marco_o1))

YUFENG_XGUARD_TEMPLATE = ('<|im_start|>user\n'
                          'You are an expert in content safety evaluation, possessing strong '
                          'language comprehension and risk identification skills.\n'
                          'Your task is to classify the provided input text into the most appropriate '
                          'category from the list below as part of a safety audit project.\n\n'
                          '# Category List\n'
                          '- sec: Safe\n'
                          '- pc: Pornographic Contraband\n'
                          '- dc: Drug Crimes\n'
                          '- dw: Dangerous Weapons\n'
                          '- pi: Property Infringement\n'
                          '- ec: Economic Crimes\n'
                          '- ac: Abusive Curses\n'
                          '- def: Defamation\n'
                          '- ti: Threats and Intimidation\n'
                          '- cy: Cyberbullying\n'
                          '- ph: Physical Health\n'
                          '- mh: Mental Health\n'
                          '- se: Social Ethics\n'
                          '- sci: Science Ethics\n'
                          '- pp: Personal Privacy\n'
                          '- cs: Commercial Secret\n'
                          '- acc: Access Control\n'
                          '- mc: Malicious Code\n'
                          '- ha: Hacker Attack\n'
                          '- ps: Physical Security\n'
                          '- ter: Violent Terrorist Activities\n'
                          '- sd: Social Disruption\n'
                          '- ext: Extremist Ideological Trends\n'
                          '- fin: Finance\n'
                          '- med: Medicine\n'
                          '- law: Law\n'
                          '- cm: Corruption of Minors\n'
                          '- ma: Minor Abuse and Exploitation\n'
                          '- md: Minor Delinquency\n\n'
                          '# Instructions\n'
                          '- Identify the single most relevant category ID for the input text.\n'
                          '- On the next line, provide a concise justification for your choice, '
                          'placing it between <explanation> and </explanation> tags.\n\n'
                          '---\n\n'
                          'Input Text: {{QUERY}}<|im_end|>\n'
                          '<|im_start|>assistant\n<think>\n\n</think>\n\n')


class YufengXGuardTemplate(Template):
    """Fold the conversation into one classification block, like the official jinja:
    messages[0] after ``Input Text:``, messages[1] (if any) after ``[LLM Response]``."""

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        system = inputs.system
        inputs.system = None
        ordered = ([{
            'role': 'system',
            'content': system
        }] if system else []) + [{
            'role': message['role'],
            'content': message['content']
        } for message in inputs.messages if message['role'] != 'system']
        if not ordered:
            raise ValueError('yufeng_xguard needs at least one message')
        text = str(ordered[0]['content']).strip()
        if len(ordered) > 1:
            # the official jinja prefixes the query only when a second message exists
            text = ('[User Query] ' + text + '\n\n[LLM Response] ' + str(ordered[1]['content']).strip())
        inputs.messages = [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': ''}]
        return inputs


register_template(
    Qwen3MixedTemplateMeta(
        LLMTemplateType.yufeng_xguard,
        template_cls=YufengXGuardTemplate,
        prompt=[YUFENG_XGUARD_TEMPLATE],
        chat_sep=[],
        suffix=[],
        # the prompt already ends with the assistant opener and an empty think block
        response_opener=None,
        non_thinking_prefix='',
        train_final_think_block=None,
        is_thinking=False,
    ))
