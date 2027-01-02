# Copyright (c) ModelScope Contributors. All rights reserved.
# ruff: noqa: C901
import bisect
import hashlib
import importlib
import inspect
import math
import numpy as np
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy, deepcopy
from functools import partial
from modelscope.hub.utils.utils import get_cache_dir
from peft import PeftModel
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from transformers import StoppingCriteriaList
from transformers.utils import strtobool
from twinkle.data_format import Trajectory, copy_trajectory
from twinkle.template.base import Template as TwinkleTemplate
from twinkle.template.contract import (INFER, TRAIN, DecodeContext, DecodedResponse, EncodedRow, EncodeIntent,
                                       EngineBackend, InputOrderRow, KTOSample, MaxLengthError, MediaBundle,
                                       PreferenceSample, append_and_finalize, check_backend, feature_has_media,
                                       resolve_intent)
from twinkle.template.contract.encoding import check_generation_prompt as _check_generation_prompt
from twinkle.template.contract.encoding import (engine_input_ids, normalize_token_fields, preserve_trajectory,
                                                project_engine_ids, project_sliced_messages)
from twinkle.template.contract.encoding import refresh as refresh_row
from twinkle.template.contract.encoding import render_delta as render_delta_tokens
from twinkle.template.contract.encoding import shift as shift_row
from twinkle.template.contract.encoding import truncate_rows
from twinkle.template.contract.encoding import unshift as unshift_row
from twinkle.template.contract.output import _reasoning_is_open, split_reasoning
from twinkle.utils import to_device
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, List, Literal, Optional, Tuple, Union

from .constant import TemplateCapability
from .conventions import NO_SHIFT_TASK_TYPES
from .inputs import (SampleInput, StdTemplateInputs, TemplateInputs, kto_sample_from_row, normalize_sample,
                     preference_sample_from_row)
from .media import _check_path, load_audio, load_batch, load_image, rescale_image
from .output import AgentToolParser, OutputCodec
from .processor import Processor, ProcessorMixin
from .runtime import get_env_args, get_logger, retry_decorator
from .utils import (Context, ContextType, ResponseTokens, StopWordsCriteria, fetch_one, findall, merge_query_messages,
                    split_rounds, split_str_parts_by)

logger = get_logger()
if TYPE_CHECKING:
    from .meta import TemplateMeta

# Render mode of the encode in progress; model-side hooks called outside an encode see 'train'.
_RENDER_MODE: ContextVar[str] = ContextVar('template_render_mode', default='train')
# Never pickled: the lazy meta-device model and a bound real model are process-local.
_PROCESS_LOCAL_ATTRS = ('dummy_model', 'model')


class _AnswerBoundary:
    """Marks where the prompt ends and the answer starts inside a context list.

    It is neither a string nor a token list, so it survives context simplification and keeps the two
    sides from being merged or tokenized as one run.
    """


_ANSWER_BOUNDARY = _AnswerBoundary()

#: The slots a prompt block may carry; substituted in one pass so injected payload text is never rescanned.
_PLACEHOLDER_SYSTEM, _PLACEHOLDER_QUERY = '{{SYSTEM}}', '{{QUERY}}'
_PLACEHOLDER_ROUND0, _PLACEHOLDER_ROUND1 = '{{ROUND0}}', '{{ROUND1}}'
_PLACEHOLDER_RE = re.compile('|'.join(
    re.escape(name) for name in (_PLACEHOLDER_SYSTEM, _PLACEHOLDER_QUERY, _PLACEHOLDER_ROUND0, _PLACEHOLDER_ROUND1)))


@contextmanager
def _rendering(mode: str):
    token = _RENDER_MODE.set(mode)
    try:
        yield
    finally:
        _RENDER_MODE.reset(token)


def check_generation_prompt(sample, add_generation_prompt) -> None:
    """The shared open/closed-turn check, accepting a dev ``TemplateInputs`` (its chosen turn) too."""
    if isinstance(sample, TemplateInputs):
        sample = {'messages': sample.chosen.messages}
    _check_generation_prompt(sample, add_generation_prompt)


class Template(ProcessorMixin, TwinkleTemplate):
    """Base template: converts conversations to token sequences, handles multimodal inputs,
    training modes (SFT/RLHF/KTO/embedding/...), and inference engines (Transformers/vLLM/LMDeploy/SGLang)."""

    special_tokens = ['<image>', '<video>', '<audio>', '<bbox>', '<ref-object>', '<cot-process>', '<start-image>']
    special_keys = ['images', 'videos', 'audios', 'objects']

    image_placeholder = ['<image>']
    video_placeholder = ['<video>']
    audio_placeholder = ['<audio>']
    cot_process_placeholder = ['ки']
    placeholder_tokens = []  # For clearer printing
    load_images = True
    skip_prompt = True
    use_model = False
    norm_bbox = 'norm1000'
    # Multimodal families must opt in after validating their media layout; text templates are safe by default.
    support_padding_free = None
    supported_task_types: Optional[FrozenSet[str]] = None
    unsupported_capabilities: FrozenSet[TemplateCapability] = frozenset()
    # Media kinds this family cannot serve to vLLM; enforced at the vLLM encode boundary, not
    # the shared renderer (which also renders serving-format ids for transformers-bound rows).
    vllm_unsupported_media: Tuple[str, ...] = ()
    # Families whose media collation needs the row's text ids too (see ``_prepare_media_row``).
    media_requires_text = False
    requires_mm_token_type_ids = False
    multimodal_graph_adapter = None
    jinja_enable_thinking_key = 'enable_thinking'
    model_accepts_loss_kwargs: Optional[bool] = None

    is_encoder_decoder = False

    def __init__(
        self,
        processor: Processor,
        template_meta: 'TemplateMeta',
        default_system: Optional[str] = None,
        max_length: Optional[int] = None,
        *,
        truncation_strategy: Literal['raise', 'left', 'right', 'split', 'delete'] = 'raise',
        max_pixels: Optional[int] = None,
        agent_template: Optional[str] = None,
        norm_bbox: Literal['norm1000', 'none', None] = None,
        use_chat_template: bool = True,
        remove_unused_columns: bool = True,
        padding_side: Literal['left', 'right'] = 'right',
        # only for train
        padding_free: bool = False,
        loss_scale: str = 'default',
        is_binary_loss_scale: Optional[bool] = None,
        sequence_parallel_size: int = 1,
        # infer/deploy
        template_backend: Literal['swift', 'jinja'] = 'swift',
        # thinking
        response_prefix: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        preserve_thinking: Optional[bool] = None,
        add_non_thinking_prefix: bool = True,
        media_types: FrozenSet[Literal['image', 'video', 'audio']],
        task_type: Optional[str] = None,
        model_factory: Optional[Callable[[], nn.Module]] = None,
        multimodal_graph_adapter: Any = None,
    ) -> None:
        """
        default_system: Override the default_system in the template.
        max_length: Max length of the sequence
        truncation_strategy: The truncation strategy
        max_pixels: Rescale image to reduce memory usage, default `None` means no limitation.
            e.g. 512 * 512 (H*W)
        padding_side: The padding_side when the training batch_size >= 2
        loss_scale: The loss scale function to use
        task_type: Overrides ``processor.model_info.task_type``.
        model_factory: Builds the meta-device model families read while encoding (``use_model``).
        """
        self._processor_inited = False
        self._version = 'v6'  # Avoid compatibility issues caused by load_from_cache_file caching.
        self.max_length = max_length
        self.model = None
        self.dummy_model = None
        self.model_factory = model_factory
        self.media_types = frozenset(media_types)
        self.multimodal_graph_adapter = multimodal_graph_adapter

        if not use_chat_template:
            template_meta = template_meta.to_generate_template_meta()
        else:
            template_meta = deepcopy(template_meta)
        # if default_system is None. not change self.default_system
        template_meta.check_system(default_system)
        if default_system is not None:
            template_meta.default_system = default_system
        self._explicit_enable_thinking = enable_thinking is not None
        if enable_thinking is None:
            enable_thinking = template_meta.default_enable_thinking
        self.response_prefix = response_prefix
        self.template_meta: 'TemplateMeta' = template_meta
        self.default_system = template_meta.default_system
        self.use_chat_template = use_chat_template
        self.enable_thinking = self._normalize_enable_thinking(enable_thinking)
        self.preserve_thinking = preserve_thinking
        self.add_non_thinking_prefix = add_non_thinking_prefix
        self.chat_template_kwargs = {}
        self.remove_unused_columns = remove_unused_columns
        self.template_backend = template_backend
        self.truncation_strategy = truncation_strategy
        self._loss_scale_cache = {}
        self._agent_template_cache = {}
        self._loss_scale = loss_scale
        self.is_binary_loss_scale = is_binary_loss_scale
        self.max_pixels = max_pixels
        self.padding_side = padding_side
        self.sequence_parallel_size = sequence_parallel_size
        self.padding_free = padding_free  # padding_free/packing
        self.packing = False
        agent_template = agent_template or template_meta.agent_template
        self._agent_template = agent_template
        self.output_codec = OutputCodec(AgentToolParser(self.agent_template) if agent_template else None)
        self.norm_bbox = norm_bbox or self.norm_bbox
        self.task_type: Literal['causal_lm', 'seq_cls', 'embedding', 'prm', 'reranker',
                                'generative_reranker'] = ('causal_lm')
        self.use_megatron = False

        if processor is not None:
            self.init_processor(processor)
        if task_type is not None:
            self.task_type = task_type
        self._validate_declared_capabilities()
        explicit_thinking = self._explicit_enable_thinking
        resolved_thinking = self.enable_thinking
        self._init_common(
            model_id=getattr(getattr(processor, 'model_info', None), 'model_dir', None),
            max_length=self.max_length,
            truncation_strategy=truncation_strategy,
            use_chat_template=use_chat_template,
            enable_thinking=self.enable_thinking,
            preserve_thinking=preserve_thinking,
            media_types=media_types,
            padding_side=padding_side)
        self._explicit_enable_thinking = explicit_thinking
        # _init_common coalesces None enable_thinking into twinkle's default (False); keep dev's
        # resolved value so "None leaves the official switch unspecified" still holds.
        self.enable_thinking = resolved_thinking

    def _validate_declared_capabilities(self) -> None:
        if self.supported_task_types is not None and self.task_type not in self.supported_task_types:
            raise NotImplementedError(f'{type(self).__name__} does not support task_type={self.task_type!r}; '
                                      f'supported values: {sorted(self.supported_task_types)}.')
        if self.padding_free and self.is_multimodal and self.support_padding_free is not True:
            raise NotImplementedError(
                f'{type(self).__name__} does not declare multimodal padding_free support; '
                'the family must set support_padding_free=True after validating its media layout.')

    def require_capabilities(self, *capabilities: TemplateCapability) -> None:
        blocked = [capability.value for capability in capabilities if capability in self.unsupported_capabilities]
        if blocked:
            raise NotImplementedError(
                f"{type(self).__name__} requires unsupported dev capability: {', '.join(blocked)}.")

    def _validate_message_capabilities(self, messages: List[Dict[str, Any]]) -> None:
        if len(split_rounds(messages)) > 1 and not self.template_meta.support_multi_round:
            raise NotImplementedError(
                f'{self.template_meta.template_type} does not support multi-round chat; refusing to drop history.')

    def _get_chat_template_arg(self, name, inputs=None, alias=None):
        sources = (None if inputs is None else inputs.chat_template_kwargs, self.chat_template_kwargs)
        for kwargs in sources:
            if kwargs is None:
                continue
            value = kwargs.get(name)
            if value is None and alias is not None:
                value = kwargs.get(alias)
            if value is not None:
                return value
        return None

    def _normalize_enable_thinking(self, enable_thinking):
        if self.template_meta.force_thinking:
            if enable_thinking is False:
                logger.warning_once(
                    f'{self.template_meta.template_type} only supports thinking mode; ignoring enable_thinking=False.')
            return True
        return enable_thinking

    def _get_enable_thinking(self, inputs=None):
        enable_thinking = self._get_chat_template_arg('enable_thinking', inputs, self.jinja_enable_thinking_key)
        if enable_thinking is None:
            enable_thinking = self.enable_thinking
        return self._normalize_enable_thinking(enable_thinking)

    def _resolve_thinking_default_from_jinja(self) -> None:
        """Take the thinking default from the checkpoint's own jinja where the family asks for it.

        An explicit caller ``enable_thinking`` always wins; an inconclusive probe keeps the
        registered default.
        """
        if (not self.template_meta.detect_thinking_default_from_jinja or self._explicit_enable_thinking
                or not self.use_chat_template or self.template_meta.force_thinking):
            return
        detected = self._detect_jinja_thinking_default()
        if detected is None or detected == self.enable_thinking:
            return
        logger.info(f"{self.template_meta.template_type}: the checkpoint's jinja defaults enable_thinking to "
                    f'{detected}; overriding the registered family default {self.enable_thinking}.')
        self.enable_thinking = detected
        self.template_meta.default_enable_thinking = detected

    def _detect_jinja_thinking_default(self) -> Optional[bool]:
        """Which explicit switch the checkpoint's jinja reproduces when handed none.

        Renders a minimal generation prompt with no switch / True / False; returns None when
        no jinja ships or the probe is inconclusive.
        """
        tokenizer = self.tokenizer
        if getattr(tokenizer, 'chat_template', None) is None:
            return None
        messages = [{'role': 'user', 'content': 'Hi'}]
        try:
            renders = {}
            for switch in (None, True, False):
                kwargs = {} if switch is None else {self.jinja_enable_thinking_key: switch}
                renders[switch] = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kwargs)
        except Exception as exc:  # noqa: BLE001 -- an unrenderable probe keeps the registered default
            logger.warning(f'{self.template_meta.template_type}: could not probe the checkpoint jinja for its '
                           f'thinking default ({type(exc).__name__}: {exc}); keeping '
                           f'enable_thinking={self.enable_thinking}.')
            return None
        default, on, off = renders[None], renders[True], renders[False]
        if default == on and default != off:
            return True
        if default == off and default != on:
            return False
        return None

    def _explicit_non_thinking(self, inputs=None) -> bool:
        """Whether thinking was explicitly disabled; defaults are not explicit requests."""
        enable_thinking = self._get_chat_template_arg('enable_thinking', inputs, self.jinja_enable_thinking_key)
        if enable_thinking is None:
            return self._explicit_enable_thinking and self._get_enable_thinking(inputs) is False
        return self._normalize_enable_thinking(enable_thinking) is False

    def _get_preserve_thinking(self, inputs=None):
        preserve_thinking = self._get_chat_template_arg('preserve_thinking', inputs)
        if preserve_thinking is None:
            preserve_thinking = self.preserve_thinking
        if preserve_thinking is None:
            enable_thinking = self._get_enable_thinking(inputs)
            if self.template_meta.is_thinking or enable_thinking:
                if self.is_training and self.loss_scale.base_strategy != 'last_round':
                    preserve_thinking = True
                else:
                    preserve_thinking = False
            else:
                preserve_thinking = True
        return preserve_thinking

    def _get_response_prefix(self, inputs=None):
        response_prefix = None if inputs is None else inputs.chat_template_kwargs.get('response_prefix')
        if response_prefix is None:
            response_prefix = self.response_prefix
        if response_prefix is not None:
            return response_prefix
        elif not self.use_chat_template:
            return ''
        enable_thinking = self._get_enable_thinking(inputs)
        if enable_thinking is None:
            return None
        prefix = self.template_meta.thinking_prefix if enable_thinking else self.template_meta.non_thinking_prefix
        return prefix or None

    @property
    def loss_scale(self):
        from .loss_scale import get_loss_scale

        if self._loss_scale not in self._loss_scale_cache:
            self._loss_scale_cache[self._loss_scale] = get_loss_scale(self._loss_scale)
        return self._loss_scale_cache[self._loss_scale]

    @property
    def agent_template(self):
        from .agent import agent_template_map

        if self._agent_template is None:
            raise ValueError(
                f'Failed to automatically match an agent_template for template "{self.template_meta.template_type}". '
                f'Please specify it manually via `--agent_template`. '
                f'Available options: {list(agent_template_map.keys())}.')
        if self._agent_template not in self._agent_template_cache:
            self._agent_template_cache[self._agent_template] = agent_template_map[self._agent_template]()
        return self._agent_template_cache[self._agent_template]

    def init_env_args(self):
        if self.model_meta.is_multimodal:
            self.root_image_dir = get_env_args('ROOT_IMAGE_DIR', str, None)
        else:
            self.root_image_dir = None

    def init_processor(self, processor: Processor) -> None:
        if processor is None or self._processor_inited:
            return
        self._processor_inited = True
        self.processor = processor
        self.model_info = processor.model_info
        self.config = self.model_info.config
        self.task_type = self.model_info.task_type

        self.model_meta = processor.model_meta
        if self.max_length is None:
            self.max_length = self.model_info.max_model_len
        logger.info(f'default_system: {repr(self.template_meta.default_system)}')
        logger.info(f'max_length: {self.max_length}')
        logger.info(f'response_prefix: {repr(self.response_prefix)}')
        logger.info(f'agent_template: {self._agent_template}')
        if self.model_meta.is_multimodal:
            logger.info(f'norm_bbox: {self.norm_bbox}')
        self._init_placeholder_tokens()
        self.template_meta.init(self.tokenizer)
        self.init_env_args()
        self._resolve_thinking_default_from_jinja()

    def _init_placeholder_tokens(self):
        self.placeholder_tokens = list(self.placeholder_tokens)
        for name in ('vision_start_token_id', 'vision_end_token_id'):
            value = getattr(self.config, name, None)
            if value is not None and value not in self.placeholder_tokens:
                self.placeholder_tokens.append(value)
        for mm_type in ['image', 'video', 'audio']:
            mm_token = getattr(self.processor, f'{mm_type}_token', None)
            mm_token_id = getattr(self.processor, f'{mm_type}_token_id', None)
            if mm_token_id is not None and mm_token_id not in self.placeholder_tokens:
                self.placeholder_tokens.append(mm_token_id)
            elif mm_token is not None and mm_token not in self.placeholder_tokens:
                self.placeholder_tokens.append(mm_token)
        for i, token in enumerate(self.placeholder_tokens):
            if isinstance(token, str):
                self.placeholder_tokens[i] = self.tokenizer.convert_tokens_to_ids(token)

    def _get_model(self):
        if self.model is not None:
            return self.model
        if self.dummy_model is None:
            if self.model_factory is None:
                raise RuntimeError(
                    f'{type(self).__name__} needs a model while encoding. Bind the real model or provide '
                    'a dev model_factory; template code never loads a model through the legacy registry.')
            with torch.device('meta'):
                self.dummy_model = self.model_factory()
        return self.dummy_model

    @staticmethod
    def _load_image(image, load_images: bool):
        if load_images:
            if isinstance(image, dict) and 'bytes' in image:
                image = image['bytes'] or image['path']
            image = load_image(image)
        else:
            if isinstance(image, dict):
                path = image['path']
                if path and (path.startswith('http') or os.path.exists(path)):
                    image = path
                else:
                    image = load_image(image['bytes'])
            elif not isinstance(image, str):
                image = load_image(image)
        return image

    @staticmethod
    def _get_height_width(inputs: StdTemplateInputs) -> None:
        width = []
        height = []
        for image in inputs.images:
            width.append(image.width)
            height.append(image.height)
        inputs.objects['width'] = width
        inputs.objects['height'] = height

    def normalize_bbox(self, inputs: StdTemplateInputs) -> None:
        objects = inputs.objects
        bbox_list = objects['bbox']
        width_list = objects['width']
        height_list = objects['height']
        bbox_type = objects.pop('bbox_type', None) or 'real'
        image_id_list = objects.pop('image_id', None) or []
        image_id_list += [0] * (len(bbox_list) - len(image_id_list))
        for bbox, image_id in zip(bbox_list, image_id_list):
            if bbox_type == 'norm1':
                width, height = 1, 1
            else:
                width, height = width_list[image_id], height_list[image_id]
            for i, (x, y) in enumerate(zip(bbox[::2], bbox[1::2])):
                if self.norm_bbox == 'norm1000':
                    norm_width, norm_height = 1000, 1000
                elif self.norm_bbox == 'none':
                    image = inputs.images[image_id]
                    norm_width, norm_height = image.width, image.height
                bbox[2 * i] = int(round(x / width * norm_width))
                bbox[2 * i + 1] = int(round(y / height * norm_height))

    def _preprocess_tools(self, inputs: StdTemplateInputs) -> None:
        if inputs.tools:
            agent_template = self.agent_template
            agent_template.template_meta = self.template_meta  # for hermes
            if isinstance(inputs.tools, str):
                inputs.tools = agent_template._parse_json(inputs.tools)
                if not isinstance(inputs.tools, (list, tuple)):
                    inputs.tools = [inputs.tools]
            elif isinstance(inputs.tools, (list, tuple)):
                inputs.tools = [agent_template._parse_json(tool) for tool in inputs.tools]
            else:
                raise ValueError(f'inputs.tools: {inputs.tools}')
            for i, tool in enumerate(inputs.tools):
                inputs.tools[i] = agent_template.wrap_tool(tool)

    def _preprocess_tool_call(self, inputs: StdTemplateInputs) -> None:
        i = 0
        messages = inputs.messages
        while i < len(messages):
            if messages[i]['role'] == 'tool_call':
                agent_template = self.agent_template
                agent_template.template_meta = self.template_meta  # for hermes
                i_start = i
                while i + 1 < len(messages) and messages[i + 1]['role'] == 'tool_call':
                    i += 1
                tool_call_msgs = messages[i_start:i + 1]
                tool_content = agent_template._format_tool_calls(tool_call_msgs)
                pre_message = messages[i_start - 1] if i_start > 0 else None
                tool_content = agent_template._add_tool_call_prefix(tool_content, pre_message)
                merged_message = {'role': 'assistant', 'content': tool_content}
                # Preserve loss/loss_scale fields from the first tool_call message.
                for msg in tool_call_msgs:
                    for key in ['loss', 'loss_scale']:
                        if key in msg and key not in merged_message:
                            merged_message[key] = msg[key]
                messages[i_start:i + 1] = [merged_message]
                i = i_start + 1
            else:
                i += 1

    def prepare_engine_kwargs(self) -> Dict[str, Any]:
        return {}

    def _get_max_pixels(self, inputs=None):
        max_pixels = None if inputs is None else inputs.chat_template_kwargs.get('max_pixels')
        if max_pixels is None:
            max_pixels = self.max_pixels
        return max_pixels

    def _preprocess_inputs(
        self,
        inputs: StdTemplateInputs,
    ) -> None:
        self._fold_reasoning_content(inputs)
        self._preprocess_tools(inputs)
        if self.model_meta.is_multimodal:
            self._replace_image_tags(inputs)
            self._replace_start_image_tags(inputs)

        images = inputs.images
        load_images = self.load_images or self.mode in {'vllm', 'lmdeploy'}
        load_images_origin = load_images
        max_pixels = self._get_max_pixels(inputs)
        if max_pixels is not None or inputs.objects:
            load_images = True
        if images:
            for i in range(len(images)):
                images[i] = self._load_image(images[i], load_images)
        if inputs.objects:
            self._get_height_width(inputs)
        if max_pixels is not None:
            # Scale the image proportionally without affecting the scaled objects.
            images = [rescale_image(img, max_pixels) for img in images]
        if images and not load_images_origin:  # fix pt & qwen-vl
            for i, image in enumerate(images):
                if isinstance(image, Image.Image):
                    images[i] = self._save_pil_image(image)
        inputs.images = images

        # Resolve video/audio paths with ROOT_IMAGE_DIR (images already resolved above);
        # templates delegating to HF processors need resolved absolute paths.
        if self.root_image_dir:
            for media_list in (inputs.videos, inputs.audios):
                for i, media_file in enumerate(media_list):
                    if isinstance(media_file, str) and not media_file.startswith('http'):
                        media_list[i] = _check_path(media_file) or media_file

        if self.mode == 'vllm' and inputs.audios:
            sampling_rate = get_env_args('sampling_rate', int, None)
            inputs.audios = load_batch(
                inputs.audios, load_func=partial(load_audio, sampling_rate=sampling_rate, return_sr=True))
        if inputs.is_multimodal:
            self._add_default_tags(inputs)

    @staticmethod
    def _replace_image_tags(inputs: StdTemplateInputs):
        # compat
        if inputs.images:
            return
        images = []
        pattern = r'<img>(.+?)</img>'
        for message in inputs.messages:
            content = message['content']
            if not isinstance(content, str):
                continue
            for image in re.findall(pattern, content):
                # only support local_path
                if os.path.isfile(image):
                    images.append(image)
                else:
                    logger.warning_once(f'Failed to parse image path: `{content}`.', hash_id='<img></img>')
            message['content'] = re.sub(pattern, '<image>', content)
        inputs.images = images

    @staticmethod
    def _replace_start_image_tags(inputs: StdTemplateInputs):
        # compat
        generate_mode = False
        # A system-only conversation has NO messages left (leading systems lift into
        # inputs.system); tolerate the empty list rather than assume a turn exists.
        if inputs.messages:
            message = inputs.messages[-1]
            content = message['content']
            if message['role'] == 'user' and content.endswith('<start-image>'):
                generate_mode = True
                message['content'] = message['content'][:-len('<start-image>')]  # remove the <start-image>
        inputs.generate_mode = generate_mode

    @staticmethod
    def _extend_tokens(
        input_ids: List[int],
        labels: Optional[List[int]],
        loss_scale: Optional[List[float]],
        replace_idx_list: List[int],
        get_new_tokens: Callable[[int], List[int]],
        mm_mask: Optional[List[bool]] = None,
    ):
        added_tokens_len = 0
        for i, idx in enumerate(replace_idx_list):
            try:
                new_tokens = get_new_tokens(i)
            except IndexError as e:
                logger.warning(f'IndexError occurs in the _extend_tokens function: {e}.')
                continue
            token_len = len(new_tokens)
            input_ids = input_ids[:idx + added_tokens_len] + new_tokens + input_ids[added_tokens_len + idx + 1:]
            if labels:
                labels = labels[:idx + added_tokens_len] + [-100] * token_len + labels[added_tokens_len + idx + 1:]
            if loss_scale:
                scale_idx = loss_scale[idx + added_tokens_len]
                loss_scale = (
                    loss_scale[:idx + added_tokens_len] + [scale_idx] * token_len
                    + loss_scale[added_tokens_len + idx + 1:])
            if mm_mask:
                mm_mask = mm_mask[:idx + added_tokens_len] + [True] * token_len + mm_mask[added_tokens_len + idx + 1:]
            added_tokens_len += token_len - 1
        if mm_mask is not None:
            return input_ids, labels, loss_scale, mm_mask
        return input_ids, labels, loss_scale

    def forward_context(self, model, inputs):
        # This function is only used to handle scenarios where the model needs
        # to be patched during the forward pass.
        return nullcontext()

    @staticmethod
    def get_base_model(model):
        if isinstance(model, PeftModel):
            return model.model
        else:
            return model

    def _rlhf_encode(self, inputs: TemplateInputs, check_rejected=True) -> Dict[str, Any]:
        chosen = inputs.chosen
        margin = chosen.margin
        chosen_encoded = self._encode_truncated(chosen)
        if inputs.rejected is None:
            if check_rejected:
                raise ValueError('inputs.rejected is None')
            rejected_encoded = {}
        else:
            rejected_encoded = self._encode_truncated(inputs.rejected)

        encoded = {}
        for prefix in ['chosen', 'rejected']:
            data = locals()[f'{prefix}_encoded']
            for k, v in data.items():
                encoded[f'{prefix}_{k}'] = v
        if margin is not None:
            encoded['margin'] = float(margin)
        return encoded

    def _kto_encode(self, inputs: TemplateInputs) -> Dict[str, Any]:
        encoded = self._rlhf_encode(inputs, check_rejected=False)
        encoded['label'] = bool(inputs.chosen.label)
        return encoded

    def _embedding_encode(self, inputs: TemplateInputs) -> Dict[str, Any]:
        _encoded = {}
        labels = []

        if self.is_training:
            anchor = inputs.chosen
            anchor_encoded = self._encode_truncated(anchor)
            for key in anchor_encoded:
                _encoded[f'anchor_{key}'] = anchor_encoded[key]
            positive = inputs.positive
            if isinstance(positive, list):
                if not positive:
                    raise ValueError('An embedding row has an empty `positive` list: the positive leg '
                                     'is required (labels default to 1.0 off it), so encoding cannot '
                                     'proceed. Provide at least one positive message pair.')
                positive = positive[0]
            positive_encoded = self._encode_truncated(positive)
            for key in positive_encoded:
                _encoded[f'positive_{key}'] = positive_encoded[key]
            labels.append(float(inputs.chosen.label) if inputs.chosen.label is not None else 1.0)

            _all_negative_keys = set()
            for idx, negative in enumerate(inputs.negative):
                _tmp_negative_keys = set()  # used to fill in missing keys
                negative_encoded = self._encode_truncated(negative)
                for key in negative_encoded:
                    negative_key = f'negative_{key}'
                    _all_negative_keys.add(negative_key)
                    _tmp_negative_keys.add(negative_key)
                    if negative_key not in _encoded:
                        _encoded[negative_key] = [None] * idx
                    _encoded[negative_key].append(negative_encoded[key])
                for miss_key in _all_negative_keys - _tmp_negative_keys:
                    _encoded[miss_key].append(None)
                labels.append(0.0)

            _encoded['labels'] = labels
        else:
            anchor = inputs.chosen
            _encoded = self._encode_truncated(anchor)
            _encoded.pop('labels', None)
        return _encoded

    def _reranker_encode(self, inputs: TemplateInputs) -> Dict[str, Any]:
        if self.is_training:
            chosen = inputs.chosen
            instruction = chosen.system

            _encoded = defaultdict(list)
            labels = []

            if not inputs.positive and not inputs.negative:
                # Reject at encode time where the row is identifiable; otherwise the row encodes to
                # {'labels': []} with no input_ids and fails later as 'lengths should not be empty'.
                raise ValueError('A reranker training row has neither `positive` nor `negative` legs: '
                                 'labels are 1 per positive and 0 per negative, so encoding cannot '
                                 'proceed. Provide at least one positive or negative message pair.')

            for positive in inputs.positive:
                if instruction is not None and positive.system is None:
                    positive.system = instruction
                positive.messages = chosen.messages + positive.messages
                positive.images = chosen.images + positive.images
                positive.audios = chosen.audios + positive.audios
                positive.videos = chosen.videos + positive.videos
                positive_encoded = self._encode_truncated(positive)
                labels.append(1)
                for key in positive_encoded:
                    _encoded[key].append(positive_encoded[key])

            for negative in inputs.negative:
                if instruction is not None and negative.system is None:
                    negative.system = instruction
                negative.messages = chosen.messages + negative.messages
                negative.images = chosen.images + negative.images
                negative.audios = chosen.audios + negative.audios
                negative.videos = chosen.videos + negative.videos
                negative_encoded = self._encode_truncated(negative)
                labels.append(0)
                for key in negative_encoded:
                    _encoded[key].append(negative_encoded[key])

            _encoded['labels'] = labels
        else:
            anchor = inputs.chosen
            _encoded = self._encode_truncated(anchor)
            _encoded.pop('labels', None)
        return _encoded

    def _seq_cls_encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = self._encode_truncated(inputs)
        if inputs.label is None:
            if self.is_training:
                # Reject at encode time where the row is identifiable; an unlabeled batch would
                # otherwise omit labels and fail later inside the loss with 'NoneType' has no 'to'.
                raise ValueError('seq_cls training rows need a `label` (the class index, or the index '
                                 'list for multi_label_classification); this row carries none. Label the '
                                 'row, or run it as inference.')
            return encoded
        labels = inputs.label
        problem_type = self.config.problem_type
        if problem_type == 'single_label_classification':
            labels = int(labels)
        elif problem_type == 'multi_label_classification' and isinstance(labels, (list, tuple)):
            # The generic batcher stacks per-sample values verbatim, so the multi-label
            # ONE-HOT must exist at encode time (raw index lists would stack wrong).
            one_hot = [0.0] * self.config.num_labels
            for index in labels:
                one_hot[int(index)] = 1.0
            labels = one_hot
        encoded['labels'] = labels
        return encoded

    def _decision_encode(self, inputs: TemplateInputs) -> Dict[str, Any]:
        """Encode one decision row: the family ``_encode`` output plus its training targets.

        Per-question gold distributions stay in ``target_probs`` until collate flattens them
        into the ``[total_q, max_opt]`` ``labels`` tensor the ScoringHead losses consume.
        """
        chosen = inputs.chosen
        encoded = self._encode_truncated(chosen)
        if self.is_training:
            target_probs = chosen.extra_kwargs.get('target_probs')
            if target_probs is None:
                # Reject at encode time where the row is identifiable; an all-unlabeled batch
                # would otherwise omit labels and fail later at loss construction.
                raise ValueError('decision training rows need `target_probs` (the per-question gold '
                                 'distributions); this row carries none. Label the row, or run it as inference.')
            encoded['target_probs'] = target_probs
        return encoded

    def encode(
        self,
        sample=None,
        add_generation_prompt=None,
        *,
        intent=None,
        engine='vllm',
        return_length=False,
        **kwargs,
    ):
        """Encode one sample.

        ``intent`` selects the rendering objective (TRAIN / INFER / ENGINE / SCORE). Only
        ``PreferenceSample`` and ``KTOSample`` select preference encoding; a raw row carrying
        ``rejected_*`` columns still encodes its chosen conversation only.

        ``add_generation_prompt`` is a shorthand: True -> INFER, None/False -> TRAIN. A legacy
        ``set_mode('rlhf' | 'kto')`` turns a raw paired row into the corresponding sample type.
        """
        sample = self._encode_argument(sample, kwargs)
        if isinstance(sample, dict) and self._get_trajectory_keys(sample, False):
            return super().encode(
                sample, add_generation_prompt, intent=intent, engine=engine, return_length=return_length, **kwargs)
        check_backend(engine)
        if engine == 'vllm' and self.vllm_unsupported_media:
            bundle = MediaBundle.from_sources(sample)
            for kind in self.vllm_unsupported_media:
                if getattr(bundle, kind, ()):
                    raise ValueError(f'{kind[:-1].capitalize()} is not supported in vLLM '
                                     f'for {type(self).__name__}')
        if kwargs:
            raise TypeError(f'encode accepts no extra keyword arguments, got {sorted(kwargs)}')
        sample = normalize_sample(sample)
        legacy_preference = False
        if getattr(self, '_legacy_mode', None) in ('rlhf', 'kto') and intent is None and isinstance(sample, dict):
            legacy_mode = self._legacy_mode
            # A dict carrying ``label`` under kto mode is a KTO row too, so plain KTO rows
            # encode to the KTO schema instead of falling through to TRAIN and dropping the label.
            if ('rejected_response' in sample or 'rejected_messages' in sample
                    or (legacy_mode == 'kto' and 'label' in sample)):
                if 'rejected_response' in sample:
                    # Do NOT run the rejected_response compat here first: _split_inputs captures
                    # has_rejected_messages before it, which lets rejected inherit chosen's media.
                    sample = copy_trajectory(sample)
                sample = preference_sample_from_row(sample) if legacy_mode == 'rlhf' else kto_sample_from_row(sample)
                legacy_preference = True
        elif getattr(self, '_legacy_mode', None) in ('infer', 'transformers') and intent is None:
            intent = INFER
        sample = normalize_sample(sample)
        source = (
            copy_trajectory(sample) if isinstance(sample, dict) else
            self._public_conversation(sample.chosen) if isinstance(sample, TemplateInputs) else None)
        if isinstance(sample, dict):
            sample = copy_trajectory(source)
        elif isinstance(sample, TemplateInputs):
            sample = copy(sample)
            sample.chosen = copy(sample.chosen)
            sample.chosen.extra_kwargs = dict(sample.chosen.extra_kwargs)
        explicit_intent = intent is not None or add_generation_prompt is not None
        intent = resolve_intent(intent, add_generation_prompt)
        preference_mode = None
        if isinstance(sample, PreferenceSample):
            chosen = copy_trajectory(sample.chosen)
            if sample.margin is not None:
                chosen['margin'] = sample.margin
            rejected = copy_trajectory(sample.rejected)
            public = {'chosen': self._public_conversation(chosen), 'rejected': self._public_conversation(rejected)}
            sample = TemplateInputs(chosen=chosen, rejected=rejected)
            preference_mode = 'rlhf'
        elif isinstance(sample, KTOSample):
            conversation = copy_trajectory(sample.conversation)
            conversation['label'] = sample.label
            public = {'chosen': self._public_conversation(conversation)}
            if sample.rejected is not None:
                public['rejected'] = self._public_conversation(sample.rejected)
            rejected = copy_trajectory(sample.rejected) if sample.rejected is not None else None
            sample = TemplateInputs(chosen=conversation, rejected=rejected)
            preference_mode = 'kto'
        if preference_mode is not None:
            if not intent.with_labels:
                raise ValueError(f'A preference sample encodes only under a labelled intent, got {intent}.')
            result = self._encode_preference(sample, mode=preference_mode, return_length=return_length, public=public)
            if legacy_preference:
                # Legacy callers (dataset preprocessors, the preference encoder) read flat chosen_*/rejected_* keys.
                flat = {}
                for side in ('chosen', 'rejected'):
                    if result.get(side):
                        flat.update({f'{side}_{key}': value for key, value in result[side].items()})
                flat.update({key: value for key, value in result.items() if key not in ('chosen', 'rejected')})
                return flat
            return result
        if not intent.add_generation_prompt and not intent.expand_media:
            if isinstance(sample, dict):
                sample = {**sample, 'add_eos': True}
            else:
                sample = deepcopy(sample)
                sample.chosen.extra_kwargs = {**sample.chosen.extra_kwargs, 'add_eos': True}
        if explicit_intent:
            if isinstance(sample, dict):
                sample['add_generation_prompt'] = intent.add_generation_prompt
            else:
                sample.chosen.extra_kwargs['add_generation_prompt'] = intent.add_generation_prompt
            if (self.use_chat_template and self.task_type not in NO_SHIFT_TASK_TYPES
                    and (intent.with_labels or intent.add_generation_prompt)):
                check_generation_prompt(sample, intent.add_generation_prompt)
        if intent.add_generation_prompt:
            self._load_images_in_place(sample)
        with _rendering(intent.render_mode(engine)):
            encoded = self._encode_sample(sample, return_length=return_length)
        result = self._finalize(encoded, intent)
        rows = result if isinstance(result, list) else [result]
        engine_encoded = None
        if (self.is_multimodal and feature_has_media(source) and not intent.with_labels and intent.expand_media
                and self.task_type == 'causal_lm' and len(rows) == 1):
            engine_encoded = self._encode_engine(source, engine, intent.add_generation_prompt)
        span_cache = {}
        outputs = []
        for row in rows:
            trajectory = preserve_trajectory(source, row)
            original_ids = trajectory.pop('_original_input_ids', None)
            kept = trajectory.pop('_kept_token_indices', None)
            if original_ids is not None and kept is not None:

                def render_prefix(messages):
                    prefix = copy_trajectory(source)
                    prefix['messages'] = messages
                    prefix['add_generation_prompt'] = False
                    renderer = self.replace(max_length=None)
                    with _rendering(intent.render_mode(engine)):
                        return renderer._encode_sample(prefix)['input_ids']

                trajectory['messages'] = project_sliced_messages(
                    self._rendered_messages(source),
                    original_ids,
                    kept,
                    render_prefix=render_prefix,
                    span_cache=span_cache,
                    decode=lambda values: self.tokenizer.decode(values, skip_special_tokens=True))
            ids = row.get('input_ids')
            if ids is not None and (len(ids) == 0 or not isinstance(ids[0], (list, tuple, np.ndarray))):
                if engine_encoded is not None or (not intent.expand_media and feature_has_media(trajectory)):
                    engine_ids = list(engine_encoded['input_ids'] if engine_encoded is not None else ids)
                    if engine_encoded is not None and original_ids is not None and kept is not None:
                        engine_ids = project_engine_ids(original_ids, engine_ids, kept)
                    trajectory['engine_input_ids'] = engine_ids
                else:
                    trajectory.pop('engine_input_ids', None)
                if not intent.with_labels:
                    trajectory['reasoning_started'] = self._reasoning_started(ids)
            if engine_encoded is not None:
                # Serving engines consume the media the engine encoding loaded (resized images, decoded
                # waveforms); the raw paths/URLs in the sample are not accepted by them, so they win.
                if engine != 'transformers':
                    for key in ('images', 'videos', 'audios'):
                        if engine_encoded.get(key) is not None:
                            trajectory[key] = engine_encoded[key]
                if engine_encoded.get('mm_processor_kwargs'):
                    trajectory['mm_processor_kwargs'] = engine_encoded['mm_processor_kwargs']
            if not intent.with_labels:
                for key in ('labels', 'loss_scale', 'completion_mask'):
                    trajectory.pop(key, None)
            outputs.append(normalize_token_fields(trajectory))
        return outputs if isinstance(result, list) else outputs[0]

    def _encode_engine(self, source: Trajectory, backend: EngineBackend, add_generation_prompt: bool) -> Dict[str, Any]:
        """Render the serving processor's sequence independently from the model's expanded IDs."""
        sample = copy_trajectory(source)
        sample['add_generation_prompt'] = add_generation_prompt
        if not add_generation_prompt:
            sample['add_eos'] = True
        intent = EncodeIntent(add_generation_prompt=add_generation_prompt, with_labels=False, expand_media=False)
        backend = 'vllm' if backend == 'transformers' else backend
        with _rendering(intent.render_mode(backend)):
            encoded = self.replace(max_length=None)._encode_sample(sample, return_length=False)
        if not isinstance(encoded, dict):
            raise ValueError('multimodal engine encoding requires one unsplit trajectory')
        return encoded

    def encode_prompt(self,
                      sample: SampleInput,
                      *,
                      backend: EngineBackend = 'vllm',
                      add_generation_prompt: bool = True) -> Trajectory:
        sample = normalize_sample(sample)
        intent = EncodeIntent(add_generation_prompt=add_generation_prompt, with_labels=False, expand_media=True)
        feature = self.encode(sample, intent=intent, engine=backend)
        if not isinstance(feature, dict):
            raise ValueError('encode_prompt requires one unsplit prompt feature')
        media = MediaBundle.from_sources(feature)
        # Only serving engines re-expand media placeholders, so only they need the
        # one-placeholder-per-image prompt; transformers consumes the expanded feature ids.
        if backend != 'transformers' and feature_has_media(feature):
            self._check_engine_placeholders(
                engine_input_ids(feature), media, mm_processor_kwargs=feature.get('mm_processor_kwargs'))
        if backend == 'vllm' and media.videos and feature.get('mm_processor_kwargs'):
            # The rollout hands vLLM the original videos to process itself: drop the processor
            # flags describing the template's own pre-processing of them.
            processor_kwargs = dict(feature['mm_processor_kwargs'])
            if processor_kwargs.get('do_resize') is False:
                processor_kwargs.pop('do_resize')
                if feature.get('images'):
                    image_kwargs = dict(processor_kwargs.get('images_kwargs') or {})
                    image_kwargs.setdefault('do_resize', False)
                    processor_kwargs['images_kwargs'] = image_kwargs
            if processor_kwargs.get('do_sample_frames') is False:
                processor_kwargs.pop('do_sample_frames')
            processor_kwargs.pop('video_metadata', None)
            feature['mm_processor_kwargs'] = processor_kwargs
        return feature

    def _decode_message(self, token_ids: List[int], context: DecodeContext, structured_calls) -> DecodedResponse:
        return self.output_codec.decode(self, token_ids, context, structured_calls=structured_calls)

    def render_delta(
        self,
        messages_before: List[Dict[str, Any]],
        appended: List[Dict[str, Any]],
        *,
        gen_prompt_before: bool,
        gen_prompt_after: bool,
        tools: Optional[List[Dict[str, Any]]] = None,
        engine: bool = False,
        backend: EngineBackend = 'vllm',
    ) -> List[int]:
        if messages_before and any(message.get('role') == 'system' for message in appended):
            # Same rule as twinkle's Template: the collapse moves an appended system message into
            # the head, so the history re-renders from its first token. Refuse with the reason.
            raise ValueError('render_delta cannot append a system message after the first turn: '
                             'the conversation would re-render from its head. Put the instruction '
                             'in a user message, or start a new conversation.')
        renderer = self.replace(max_length=None)
        intent = EncodeIntent(add_generation_prompt=True, with_labels=False, expand_media=not engine)

        def sample(messages: List[Dict[str, Any]], gen_prompt: bool) -> Dict[str, Any]:
            messages = [dict(message) for message in messages]
            row = {'messages': messages, 'tools': tools} if tools else {'messages': messages}
            # The two renders must differ ONLY in add_generation_prompt: a shared no-labels intent
            # keeps render mode constant, and preserve_thinking is pinned to keep banked ids verbatim.
            row['chat_template_kwargs'] = {'preserve_thinking': True}
            # Pin add_generation_prompt per sample: the jinja path derives it from the last
            # message's role, wrong here where ``before`` is a prefix, not a full conversation.
            row['add_generation_prompt'] = gen_prompt
            # The no-labels intent is not TRAIN, so the implicit eos check never fires: pin
            # add_eos here or the appended assistant turn loses its closing token.
            if not gen_prompt:
                row['add_eos'] = True
            return row

        def render(messages: List[Dict[str, Any]], gen_prompt: bool) -> List[int]:
            with _rendering(intent.render_mode(backend)):
                encoded = renderer._encode_sample(sample(messages, gen_prompt))
            return list(renderer._finalize(encoded, intent)['input_ids'])

        def render_text(messages: List[Dict[str, Any]], gen_prompt: bool) -> Optional[str]:
            # The seam re-tokenization of the contract needs the rendered TEXT; None means this
            # render is already partly tokens (a template piece the encoder adds as ids).
            with _rendering(intent.render_mode(backend)):
                inputs = TemplateInputs.from_dict(sample(messages, gen_prompt)).chosen
                renderer._preprocess_inputs(inputs)
                return renderer._render_text(inputs)

        def encode(text: str) -> List[int]:
            return list(renderer._encode_context_list([text])[0])

        return render_delta_tokens(
            messages_before,
            appended,
            gen_prompt_before=gen_prompt_before,
            gen_prompt_after=gen_prompt_after,
            render=render,
            render_text=render_text,
            encode=encode,
        )

    def finalize_appended_features(self, input_features: List[InputOrderRow]) -> List[EncodedRow]:
        strategy = getattr(self, '_append_truncation_strategy', self.truncation_strategy)
        result = []
        for feature in input_features:
            row = dict(feature)
            length = len(row.get('input_ids') or ())
            if self.max_length is not None and length > self.max_length:
                if strategy in {'left', 'right'}:
                    # An appended completion is never truncated: banked ids align to labels/logps
                    # position by position; raise MaxLengthError (rollout treats it as "unfit").
                    raise MaxLengthError(
                        f'Current length of row({length}) is larger than the max_length({self.max_length}).')
                elif strategy == 'raise':
                    raise MaxLengthError(
                        f'Current length of row({length}) is larger than the max_length({self.max_length}).')
                elif strategy == 'delete':
                    continue
                else:
                    raise ValueError(f'append does not support truncation_strategy={strategy!r}.')
            result.append(self._add_attention_fields(refresh_row(row))[0])
        return result

    def parse_tool_call(self, decoded: str) -> List[Dict[str, Any]]:
        return self.output_codec.parse_tool_call(decoded)

    def clean_tool_call(self, decoded: str) -> str:
        return self.output_codec.clean_tool_call(decoded)

    def tool_call_errors(self, decoded: str) -> List[str]:
        return self.output_codec.tool_call_errors(decoded)

    @staticmethod
    def _public_conversation(chosen) -> Trajectory:
        """Save raw inputs before renderer-owned message and media normalization."""
        if isinstance(chosen, dict):
            return copy_trajectory(chosen)
        result = copy_trajectory(chosen.extra_kwargs)
        result['messages'] = copy_trajectory({'messages': chosen.messages})['messages']
        result['tools'] = copy_trajectory({'tools': chosen.tools or []})['tools']
        if chosen.system is not None:
            result['messages'] = [{'role': 'system', 'content': chosen.system}] + result['messages']
        for key in ('images', 'videos', 'audios', 'objects', 'chat_template_kwargs', 'mm_processor_kwargs', 'channel'):
            value = getattr(chosen, key, None)
            if value is not None:
                result[key] = copy_trajectory({key: value})[key]
        return result

    def _rendered_messages(self, source: Trajectory) -> List[Dict[str, Any]]:
        """The messages the encoder renders for ``source``: raw normalization applied and every
        leading system block folded into one head message.

        Spans must be recovered against this list, not the raw one, or the turn after the folded
        system blocks mis-places.
        """
        chosen = source.chosen if isinstance(source, TemplateInputs) else TemplateInputs.from_dict(dict(source)).chosen
        return self._public_conversation(chosen)['messages']

    def _encode_preference(
        self,
        sample: Union[Dict[str, Any], TemplateInputs],
        *,
        mode: Literal['rlhf', 'kto'] = 'rlhf',
        return_length: bool = False,
        public: Optional[Dict[str, Trajectory]] = None,
    ) -> Dict[str, Any]:
        if self.truncation_strategy == 'split':
            raise ValueError('preference encoding does not support truncation_strategy="split".')
        if public is None:
            public = {
                name: self._public_conversation(getattr(sample, name))
                for name in ('chosen', 'rejected') if getattr(sample, name, None) is not None
            }
        with _rendering(mode):
            encoded = self._encode_sample(sample, return_length=return_length)
        result: Dict[str, Any] = {}
        for prefix in ('chosen', 'rejected'):
            side = {k[len(prefix) + 1:]: v for k, v in encoded.items() if k.startswith(prefix + '_')}
            if side.get('input_ids') is None:
                result[prefix] = None
                continue
            source = public[prefix]
            finalized = self._finalize(side, TRAIN)
            if return_length:
                finalized['lengths'] = [finalized['length']]
            result[prefix] = preserve_trajectory(source, finalized)
            original_ids = result[prefix].pop('_original_input_ids', None)
            kept = result[prefix].pop('_kept_token_indices', None)
            if original_ids is not None:

                def render_prefix(messages):
                    row = copy_trajectory(source)
                    row['messages'] = messages
                    with _rendering('train'):
                        return self.replace(max_length=None)._encode_sample(row)['input_ids']

                result[prefix]['messages'] = project_sliced_messages(
                    source.get('messages') or [],
                    original_ids,
                    kept,
                    render_prefix=render_prefix,
                    decode=lambda values: self.tokenizer.decode(values, skip_special_tokens=True))
            result[prefix].pop('engine_input_ids', None)
            result[prefix].pop('reasoning_started', None)
        if result['chosen'] is None:
            raise ValueError('preference row did not encode a chosen sequence.')
        result.update({k: v for k, v in encoded.items() if not k.startswith(('chosen_', 'rejected_'))})
        return result

    def _media_token_ids(self) -> Dict[str, int]:
        ids = {}
        for media in ('image', 'video', 'audio'):
            for owner in (self, self.processor):
                value = getattr(owner, f'{media}_token_id', None)
                if isinstance(value, int):
                    ids[media] = value
                    break
        return ids

    def _expected_engine_audio_placeholders(self,
                                            media: MediaBundle,
                                            mm_processor_kwargs: Optional[Dict[str, Any]] = None) -> int:
        del mm_processor_kwargs
        return len(media.audios)

    def _check_engine_placeholders(self,
                                   engine_ids: List[int],
                                   media: MediaBundle,
                                   *,
                                   mm_processor_kwargs: Optional[Dict[str, Any]] = None) -> None:
        """Verify the ENGINE encoding left one placeholder per media item the engine expands; videos may
        legitimately split."""
        ids = self._media_token_ids()
        if not media.videos:
            token = ids.get('image')
            if token is not None:
                found = engine_ids.count(token)
                if found != len(media.images):
                    raise ValueError(
                        f'{type(self).__name__}: engine prompt holds {found} image placeholder(s) for '
                        f'{len(media.images)} image(s); the expanded media cannot be collapsed faithfully.')
        token = ids.get('audio')
        if token is not None and media.audios:
            expected = self._expected_engine_audio_placeholders(media, mm_processor_kwargs)
            if expected < 0:
                raise ValueError(f'{type(self).__name__}: negative audio placeholder expectation ({expected}) '
                                 f'for {len(media.audios)} audio(s) and {len(media.videos)} video(s).')
            found = engine_ids.count(token)
            if found != expected:
                raise ValueError(f'{type(self).__name__}: engine prompt holds {found} audio placeholder(s) for '
                                 f'{expected} audio(s); the expanded media cannot be collapsed faithfully.')

    def preprocess_image(self, image):
        image = self._load_image(image, True)
        return rescale_image(image, self.max_pixels) if self.max_pixels is not None else image

    def set_mm_position_ids(self, input_feature):
        return self.prepare_row(dict(input_feature))['position_ids']

    def prepare_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Derive sequence fields for one final row; twinkle handles their batching afterwards."""
        input_ids = row.get('input_ids')
        if input_ids is None:
            return row
        if self.requires_mm_token_type_ids and row.get('mm_token_type_ids') is None:
            row['mm_token_type_ids'] = torch.zeros(len(input_ids), dtype=torch.long)
        if row.get('position_ids') is not None:
            return row
        inputs = dict(row)
        inputs['input_ids'] = torch.as_tensor(input_ids, dtype=torch.long).reshape(1, -1)
        # attention_mask must be a per-row tensor: get_rope_index indexes it per batch row,
        # so a flat list would hand that expression an int. Local to position-id derivation.
        for key in ('attention_mask', 'mm_token_type_ids', 'token_type_ids'):
            if inputs.get(key) is not None:
                inputs[key] = torch.as_tensor(inputs[key], dtype=torch.long).reshape(1, -1)
        for key, value in list(inputs.items()):
            if value is not None and key.endswith('_grid_thw'):
                inputs[key] = torch.as_tensor(value)
        position_ids = self._get_position_ids(inputs).get('position_ids')
        if position_ids is None:
            row['position_ids'] = list(range(len(input_ids)))
        else:
            if position_ids.dim() == 2:  # [axes, length] -> retain the single-row batch axis
                position_ids = position_ids.unsqueeze(1)
            row['position_ids'] = position_ids.to(torch.long)
        return row

    def pop_media(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Remove and return one row's model-specific payload before twinkle collates its text fields."""
        media = {key: row.pop(key) for key in self.media_keys(row)}
        self._prepare_media_row(row, media)
        return media

    def collate_media(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Batch model-specific payload through the family's single media hook."""
        present = {key for row in rows for key, value in row.items() if value is not None}
        if not present:
            return {}
        work = [dict(row) for row in rows]
        result = dict(self._data_collator_mm_data(work))
        remaining = {key for row in work for key, value in row.items() if value is not None}
        unhandled = remaining - set(result)
        if unhandled:
            raise NotImplementedError(
                f'{type(self).__name__} encodes model payload {sorted(unhandled)}, but its '
                '_data_collator_mm_data neither batches nor explicitly consumes it. Dev does not maintain a second '
                'collator registry.')
        return result

    def finalize_batch(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Apply an exceptional model-level batch transform after text and media collation."""
        return self._post_collate(inputs)

    @property
    def spec(self):
        return getattr(self, '_spec', None)

    @classmethod
    def from_spec(cls, spec, processor=None):
        if isinstance(spec, dict):
            from swift.dev.template.spec import TemplateSpec
            spec = TemplateSpec.from_dict(spec)
        module = importlib.import_module('swift.dev.builder.template')
        return module.build_template_from_spec(spec, processor)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(dict.fromkeys(_PROCESS_LOCAL_ATTRS))
        return state

    def _load_images_in_place(self, sample: SampleInput) -> None:
        """Replace the prompt's image refs (path / URL / ``{'bytes', 'path'}``) with PIL images, in
        place: samplers read ``multi_modal_data`` off the same trajectory list they hand to ``encode``.
        """
        images = sample.get('images') if isinstance(sample, dict) else None
        if not images or not self.is_multimodal:
            return
        # Hub datasets may hand a single PIL image (not a list); normalise to a list and write
        # it back so samplers reading multi_modal_data off the same row see the loaded PIL list.
        if not isinstance(images, list):
            images = list(images) if isinstance(images, tuple) else [images]
            sample['images'] = images
        for index, image in enumerate(images):
            images[index] = self._load_image(image, True)

    def _finalize(self, encoded: Union[Dict[str, Any], List[Dict[str, Any]]],
                  intent: EncodeIntent) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        if isinstance(encoded, list):
            return [self._finalize(row, intent) for row in encoded]
        if not intent.with_labels:
            for key in ('labels', 'loss_scale', 'completion_mask'):
                encoded.pop(key, None)
        elif self.task_type not in NO_SHIFT_TASK_TYPES:
            encoded.update(shift_row(encoded))
        if intent.expand_media and self.task_type == 'causal_lm':
            self._validate_model_payload(encoded)
        ids = encoded.get('input_ids')
        if ids is not None and (not len(ids) or not isinstance(ids[0], (list, tuple, np.ndarray))):
            encoded['attention_mask'] = [1] * len(ids)
            encoded['length'] = len(ids)
            if intent.expand_media:
                with _rendering(intent.render_mode()):
                    self.prepare_row(encoded)
            else:
                encoded['position_ids'] = list(range(len(ids)))
        return normalize_token_fields(encoded)

    def _validate_model_payload(self, encoded: Dict[str, Any]) -> None:
        media = {key: encoded[key] for key in self.media_keys(encoded)}
        if not media:
            return
        if self.padding_free and self.support_padding_free is False:
            raise NotImplementedError(
                f'{type(self).__name__} declares support_padding_free=False; its media layout cannot be '
                'concatenated safely.')
        # Families that build inputs from text ids and media jointly check later (``media_requires_text``).
        if not self.media_requires_text:
            self.collate_media([media])

    @torch.inference_mode()
    @retry_decorator(3)
    def _encode_sample(self, inputs: Union[TemplateInputs, Dict[str, Any]], return_length: bool = False):
        """Legacy ``encode``: dispatch on ``task_type`` x the render mode of the enclosing call.

        Returns:
            return {'input_ids': List[int], 'labels': Optional[List[int]], ...}
        """
        assert self._processor_inited, ('Please initialize the processor before calling the template.encode method: '
                                        'template.init_processor(processor).')
        if isinstance(inputs, dict):
            inputs = TemplateInputs.from_dict(inputs)
        elif isinstance(inputs, TemplateInputs):
            inputs = deepcopy(inputs)
        assert isinstance(inputs, TemplateInputs)

        chosen = inputs.chosen
        if self.task_type == 'causal_lm':
            if self.mode in {'train', 'transformers', 'vllm', 'lmdeploy', 'sglang'}:
                encoded = self._encode_truncated(chosen)
            elif self.mode == 'rlhf':
                encoded = self._rlhf_encode(inputs)
            elif self.mode == 'kto':
                encoded = self._kto_encode(inputs)
        elif self.task_type == 'seq_cls':
            if self.mode == 'rlhf':
                encoded = self._rlhf_encode(inputs)
                for prefix in ['chosen', 'rejected']:  # rm
                    encoded.pop(f'{prefix}_labels', None)
                    encoded.pop(f'{prefix}_loss_scale', None)
            else:
                encoded = self._seq_cls_encode(chosen)
        elif self.task_type == 'prm':
            encoded = self._encode_truncated(chosen)
        elif self.task_type == 'embedding':
            encoded = self._embedding_encode(inputs)
        elif self.task_type in {'reranker', 'generative_reranker'}:
            encoded = self._reranker_encode(inputs)
        elif self.task_type == 'decision':
            encoded = self._decision_encode(inputs)
        else:
            raise ValueError(f'task_type: {self.task_type} is not supported.')

        # compatible with `--truncation_strategy split`
        batched = encoded
        if not isinstance(batched, (list, tuple)):
            batched = [batched]
        for encoded in batched:
            if chosen.channel is not None:
                encoded['channel'] = chosen.channel

            lengths = []
            for key in list(encoded.keys()):
                if encoded[key] is None:
                    encoded.pop(key)
                elif key.endswith('length'):
                    value = encoded[key]
                    if isinstance(value, int):
                        lengths.append(value)
                    elif isinstance(value, (tuple, list)):
                        lengths += value
            if return_length:
                if not lengths:
                    raise ValueError(f'lengths should not be empty. batched: {batched}')
                encoded['lengths'] = lengths
            else:
                encoded.pop('length', None)
            if not self.remove_unused_columns:
                encoded['_extra_kwargs'] = chosen.extra_kwargs
        return batched[0] if len(batched) == 1 else batched

    def packing_row(self, row: List[Dict[str, Any]]) -> Dict[str, Any]:
        packed = {}
        keys = set()
        length = []
        is_3d_position_ids = False
        for r in row:
            if isinstance(r.get('position_ids'), torch.Tensor) and r['position_ids'].dim() == 3:
                is_3d_position_ids = True
            keys.update(r.keys())
            length.append(r['length'])
        for key in keys:
            if key == 'position_ids' and is_3d_position_ids:
                packed[key] = torch.cat([x[key] for x in row], dim=-1)
            elif key == 'mm_token_type_ids':
                tensors = []
                for x, size in zip(row, length):
                    value = x.get(key)
                    types = torch.as_tensor(value, dtype=torch.long).reshape(-1) if value is not None else None
                    if types is None or not types.numel():
                        types = torch.zeros(size, dtype=torch.long)
                    elif types.numel() != size:
                        raise ValueError(f'Expected {size} mm_token_type_ids, got {types.numel()}.')
                    tensors.append(types)
                packed[key] = torch.cat(tensors, dim=-1)
            elif key in {'input_ids', 'labels', 'loss_scale', 'position_ids', 'token_type_ids'}:
                packed[key] = sum((x.get(key) or [] for x in row), start=[])
            elif key == 'channel':
                packed[key] = [x.get(key) for x in row]
        if 'position_ids' not in packed:
            packed['position_ids'] = sum((list(range(x)) for x in length), start=[])

        packed.update(self._data_collator_mm_data(row))
        return packed

    def _post_encode(self, model: nn.Module, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return inputs

    def _get_position_ids(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Model-specific ``position_ids`` (e.g. mRoPE) for one tensorized row; empty means ``range``."""
        return {}

    @staticmethod
    def _prepare_media_row(row: Dict[str, Any], media: Dict[str, Any]) -> None:
        """Copy what ``_data_collator_mm_data`` needs from the text row into its popped payload."""

    def _post_collate(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return inputs

    @staticmethod
    def _get_seq_cls_logprobs(pred: int, logprobs: torch.Tensor, top_logprobs: int):
        idxs = logprobs.argsort(descending=True, dim=-1)[:top_logprobs].tolist()
        logprobs = logprobs.tolist()
        return {
            'content': [{
                'index': pred,
                'logprobs': [logprobs[p] for p in pred] if isinstance(pred, (list, tuple)) else logprobs[pred],
                'top_logprobs': [{
                    'index': idx,
                    'logprob': logprobs[idx]
                } for idx in idxs],
            }]
        }

    def decode_seq_cls(self, logits: torch.Tensor, top_logprobs: int):
        assert isinstance(logits, torch.Tensor)
        problem_type = self.config.problem_type
        if problem_type == 'regression':
            preds = logits.squeeze(dim=-1).tolist()
            logprobs = [None] * len(preds)
        else:
            if problem_type == 'single_label_classification':
                preds = torch.argmax(logits, dim=-1).tolist()
                logprobs = torch.log_softmax(logits, -1)
            else:
                preds = [(logprob >= 0.5).nonzero(as_tuple=True)[0].tolist() for logprob in torch.sigmoid(logits)]
                logprobs = F.logsigmoid(logits)
            logprobs = [self._get_seq_cls_logprobs(pred, logprobs[i], top_logprobs) for i, pred in enumerate(preds)]
        return preds, logprobs

    def decode_decision(self, output, top_logprobs: int):
        """Turn a decision forward's ``ScoringOutput`` into per-record predictions: each record
        becomes its questions' ``[{'index': argmax option, 'probs': masked softmax}]``.

        Option sets are small (<=16), so the whole distribution is returned; ``logprobs`` stays
        ``None`` (a scored distribution has no token-level decoding).
        """
        # Lazy import: a module-level import would create a template -> model load cycle.
        from swift.dev.model.decision_head import masked_argmax, masked_softmax

        logits = output.get('logits')
        if logits is None:
            raise ValueError('decision decode requires outputs with logits ([total_q, max_opt]); a missing '
                             'logits means the scoring head forward is broken.')
        option_mask = output.get('option_mask')
        if option_mask is None:
            option_mask = torch.ones_like(logits, dtype=torch.bool)
        probs = masked_softmax(logits, option_mask)  # [total_q, max_opt]
        preds_idx = masked_argmax(logits, option_mask)  # [total_q]
        counts = output.get('counts')
        if counts is None:
            counts = [logits.shape[0]]
        elif isinstance(counts, torch.Tensor):
            counts = counts.tolist()

        preds = []
        start = 0
        for count in counts:
            record = []
            for j in range(start, start + int(count)):
                mask_j = option_mask[j]
                record.append({'index': int(preds_idx[j]), 'probs': probs[j][mask_j].tolist()})
            preds.append(record)
            start += int(count)
        logprobs = [None] * len(preds)
        return preds, logprobs

    def decision_reward(self, record: List[Dict[str, Any]]) -> Optional[float]:
        """One decision record's option distribution -> one reward score (the reward-model path only).

        ``record`` is one row of :meth:`decode_decision`'s ``preds``: a single question's
        ``[{'index': argmax option, 'probs': masked softmax}]``. ``decode_decision`` keeps its
        ``(preds, logprobs)`` contract for run_infer's metric path; folding a distribution into a
        reward is a SEPARATE, model-specific convention -- which option's probability to read, or an
        expectation over the option values -- so it lives here rather than changing that contract.

        A decision reward model's template must override this AND build the question record from the
        scored row (override ``_preprocess_inputs`` to fill ``kinds`` / ``questions`` / ``options``;
        the decision templates read those, not the conversation). Return ``None`` when the record
        carries no score: it is recorded as ``nan`` and skipped by the nan-aware reward fold, rather
        than ranked as a genuinely bad candidate.
        """
        raise NotImplementedError(
            f'{type(self).__name__} does not define a decision reward readout. A decision reward model needs a '
            'custom template that (1) builds the question record from the scored row -- override '
            '`_preprocess_inputs` to fill `kinds` / `questions` / `options`, which the decision templates read '
            'instead of the conversation -- and (2) overrides `decision_reward(record)` to fold one question\'s '
            'option probabilities into a score on the scale this head was trained on. Register it with '
            '`register_template` and select it with --orm_template / --prm_template.')

    def _decode_takes_spaces_kwarg(self) -> bool:
        """Whether this tokenizer's ``decode`` accepts HF's ``spaces_between_special_tokens``.

        The tekken backend (MistralCommonBackend) raises on any extra kwarg despite exposing
        ``**kwargs``, so the signature cannot tell the two apart.
        """
        cached = getattr(self, '_decode_spaces_kwarg', None)
        if cached is None:
            try:
                from transformers.tokenization_mistral_common import MistralCommonBackend
            except ImportError:
                cached = True
            else:
                cached = not isinstance(self.tokenizer, MistralCommonBackend)
            self._decode_spaces_kwarg = cached
        return cached

    def decode_generate_ids(self,
                            generate_ids: List[int],
                            *,
                            is_finished: bool = True,
                            first_token=True,
                            template_inputs=None,
                            **kwargs) -> Any:
        if kwargs.get('spaces_between_special_tokens') is None and self._decode_takes_spaces_kwarg():
            kwargs['spaces_between_special_tokens'] = False
        generate_ids, eos_stripped, suffix_stripped, single_stop_id = self._skip_stop_tokens(generate_ids, is_finished)
        response = self.tokenizer.decode(generate_ids, **kwargs)
        if not suffix_stripped:
            response = self._strip_stop_suffix_text(
                response,
                generate_ids,
                is_finished=is_finished,
                eos_stripped=eos_stripped,
                has_single_stop_id=single_stop_id is not None,
                decode_kwargs=kwargs)
        response_prefix = self._get_response_prefix(template_inputs)
        if first_token and response_prefix:
            response = response_prefix + response
        return response

    def decode_prm(self, input_ids: torch.Tensor, logits: torch.Tensor) -> Any:
        raise NotImplementedError

    def generate(self, model, *args, **kwargs):
        base_model = self.get_base_model(model)
        signature = inspect.signature(base_model.generate)
        if 'use_model_defaults' in signature.parameters and 'use_model_defaults' not in kwargs:
            kwargs['use_model_defaults'] = False
        return model.generate(*args, **kwargs)

    def compute_sft_loss(self, model, inputs: Dict[str, Any], num_items_in_batch: Optional[int] = None, trainer=None):
        # Default SFT Loss Calculation Method
        outputs = model(**inputs)
        if 'labels' in inputs:
            labels = inputs['labels']
            outputs.loss = outputs.loss.to(labels.device)
            # fix https://github.com/huggingface/transformers/issues/34263
            if num_items_in_batch is not None:
                outputs.loss = outputs.loss * ((labels[:, 1:] != -100).sum() / num_items_in_batch)
        return outputs

    def _single_stop_token_id(self, template_suffix: str) -> Optional[int]:
        # Prefer exact vocab lookup so SentencePiece's dummy space prefix (e.g. Mini-InternVL-Chat-4B-V1-5)
        # still resolves single special tokens, while multi-token strings fall back to text stripping.
        tokenizer = self.tokenizer
        convert = getattr(tokenizer, 'convert_tokens_to_ids', None)
        if callable(convert):
            token_id = convert(template_suffix)
            unk_token_id = getattr(tokenizer, 'unk_token_id', None)
            if isinstance(token_id, int) and token_id >= 0 and (token_id != unk_token_id or template_suffix == getattr(
                    tokenizer, 'unk_token', None)):
                return token_id
        encoded = tokenizer.encode(template_suffix, add_special_tokens=False)
        if len(encoded) == 1:
            return encoded[0]
        return None

    def _skip_stop_tokens(self,
                          generate_ids: List[int],
                          is_finished: bool = True) -> Tuple[List[int], bool, bool, Optional[int]]:
        # Do not print template_meta.suffix_stop and eos_token.
        # However, other stop_words will be printed.
        tokenizer = self.tokenizer

        eos_stripped = False
        if len(generate_ids) > 0 and generate_ids[-1] == tokenizer.eos_token_id:
            generate_ids = generate_ids[:-1]
            eos_stripped = True
        # skip suffix and eos_token
        raw_suffix_stop = self.template_meta.suffix_stop
        template_suffix = raw_suffix_stop
        single_stop_id = None
        if isinstance(template_suffix, str):
            single_stop_id = self._single_stop_token_id(template_suffix)
            template_suffix = [single_stop_id] if single_stop_id is not None else []
        elif isinstance(template_suffix, int):
            template_suffix = [template_suffix]

        # Strip unmerged multi-token string suffix_stop directly when finished; the decode guard
        # prevents SentencePiece's dummy space prefix from eating a real trailing space.
        if (is_finished and not template_suffix and isinstance(raw_suffix_stop, str) and raw_suffix_stop
                and len(generate_ids) > 0):
            encoded = tokenizer.encode(raw_suffix_stop, add_special_tokens=False)
            len_enc = len(encoded)
            decode_kwargs = {'spaces_between_special_tokens': False} if self._decode_takes_spaces_kwarg() else {}
            if (len_enc > 1 and list(generate_ids[-len_enc:]) == encoded
                    and (tokenizer.decode(generate_ids[:-len_enc], **decode_kwargs) + raw_suffix_stop
                         == tokenizer.decode(generate_ids, **decode_kwargs))):
                return generate_ids[:-len_enc], eos_stripped, True, single_stop_id

        # meta.py sets suffix_stop=None when the template has no suffix, so there is nothing to skip.
        if not template_suffix:
            return generate_ids, eos_stripped, False, single_stop_id

        len_tokens = len(template_suffix)
        suffix_stripped = False
        if is_finished and list(generate_ids[-len_tokens:]) == template_suffix:
            generate_ids = generate_ids[:-len_tokens]
            suffix_stripped = True
        elif not is_finished:
            for i in range(len_tokens, 0, -1):
                if list(generate_ids[-i:]) == template_suffix[:i]:
                    generate_ids = generate_ids[:-i]
                    suffix_stripped = True
                    break
        return generate_ids, eos_stripped, suffix_stripped, single_stop_id

    def _strip_stop_suffix_text(self, response: str, generate_ids: List[int], *, is_finished: bool, eos_stripped: bool,
                                has_single_stop_id: bool, decode_kwargs: Dict[str, Any]) -> str:
        template_suffix = self.template_meta.suffix_stop
        if not isinstance(template_suffix, str) or not template_suffix or not response:
            return response
        eos_token = getattr(self.tokenizer, 'eos_token', None)
        if eos_stripped and isinstance(eos_token, str) and eos_token and template_suffix.endswith(eos_token):
            template_suffix = template_suffix[:-len(eos_token)]
            if not template_suffix:
                return response

        if is_finished:
            raw_suffix = self.template_meta.suffix[-1] if self.template_meta.suffix else None
            if isinstance(raw_suffix, str):
                raw_suffix = raw_suffix.lstrip()
                if (raw_suffix != template_suffix and raw_suffix.startswith(template_suffix)
                        and response.endswith(raw_suffix)):
                    return response[:-len(raw_suffix)]
            if response.endswith(template_suffix):
                return response[:-len(template_suffix)]
            idx = response.rfind(template_suffix)
            if idx >= 0 and len(generate_ids) > 0:
                # Handle a final token that merges the stop tail with trailing text (e.g. '|>\n').
                prev_response = self.tokenizer.decode(generate_ids[:-1], **decode_kwargs)
                if idx + len(template_suffix) > len(prev_response):
                    return response[:idx]
            return response

        if has_single_stop_id:
            return response
        max_overlap = min(len(response), len(template_suffix))
        for i in range(max_overlap, 0, -1):
            if response.endswith(template_suffix[:i]):
                return response[:-i]
        # Hold back incomplete multi-byte UTF-8 sequences (U+FFFD) at a non-ASCII stop boundary.
        if response.endswith('\ufffd') and not template_suffix.endswith('\ufffd'):
            trimmed = response.rstrip('\ufffd')
            max_trimmed = min(len(trimmed), len(template_suffix) - 1)
            for i in range(max_trimmed, 0, -1):
                if ord(template_suffix[i]) >= 0x80 and trimmed.endswith(template_suffix[:i]):
                    return trimmed[:-i]
            if ord(template_suffix[0]) >= 0x80:
                return trimmed
        return response

    def _has_held_back_stop(self, generate_ids: List[int], *, template_inputs=None, **kwargs) -> bool:
        if not generate_ids:
            return False
        if kwargs.get('spaces_between_special_tokens') is None and self._decode_takes_spaces_kwarg():
            kwargs['spaces_between_special_tokens'] = False
        trimmed_ids, eos_stripped, suffix_stripped, single_stop_id = self._skip_stop_tokens(
            generate_ids, is_finished=False)
        if eos_stripped or suffix_stripped:
            return True
        raw_response = self.tokenizer.decode(trimmed_ids, **kwargs)
        stripped = self._strip_stop_suffix_text(
            raw_response,
            trimmed_ids,
            is_finished=False,
            eos_stripped=False,
            has_single_stop_id=single_stop_id is not None,
            decode_kwargs=kwargs)
        return len(stripped) < len(raw_response)

    def skip_stop_tokens(self, generate_ids: List[int], is_finished: bool = True) -> List[int]:
        generate_ids, _, _, _ = self._skip_stop_tokens(generate_ids, is_finished)
        return generate_ids

    def prepare_generate_kwargs(self, generate_kwargs: Dict[str, Any], *, model=None) -> Dict[str, Any]:
        generation_config = generate_kwargs['generation_config']
        stop_words = getattr(generation_config, 'stop_words', None) or self.template_meta.stop_words
        generate_kwargs['stopping_criteria'] = StoppingCriteriaList([StopWordsCriteria(self.tokenizer, stop_words)])
        return generate_kwargs

    @staticmethod
    def _save_pil_image(image: Image.Image) -> str:
        # Include mode/shape in the cache key: Image.tobytes() is only the pixel stream, so
        # images sharing pixel bytes but differing in mode/size must not collide.
        img_bytes = image.tobytes()
        meta = f'{image.mode}-{image.width}x{image.height}-'.encode()
        img_hash = hashlib.sha256(meta + img_bytes).hexdigest()
        tmp_dir = os.path.join(get_cache_dir(), 'tmp', 'images')
        logger.info_once(f'create tmp_dir: {tmp_dir}')
        os.makedirs(tmp_dir, exist_ok=True)
        img_path = os.path.join(tmp_dir, f'{img_hash}.png')
        if not os.path.exists(img_path):
            image.save(img_path)
        return img_path

    def _wire_tokens(self) -> Dict[str, int]:
        """``template_meta.wire_tokens`` this tokenizer's text path splits -> their token ids.

        A control token the text path already encodes as one id is absent: there is nothing to
        repair. Resolved once per tokenizer.
        """
        wired = getattr(self, '_wired_tokens', None)
        if wired is None:
            wired = {}
            for token in self.template_meta.wire_tokens:
                token_id = self.tokenizer.convert_tokens_to_ids(token)
                if isinstance(token_id, int) and token_id >= 0:
                    if list(self.tokenizer(token, add_special_tokens=False)['input_ids']) != [token_id]:
                        wired[token] = token_id
            self._wired_tokens = wired
        return wired

    def _wire(self, context_list: List[Context]) -> List[Context]:
        """Template pieces with each wire token replaced by its token id."""
        wired = self._wire_tokens() if self.template_meta.wire_tokens else {}
        return [[wired[context]] if isinstance(context, str) and context in wired else context
                for context in context_list]

    def _remove_response_separator_overlap(self, response, separator: List[Context]) -> List[Context]:
        """Complete a partially sampled turn separator without repeating the sampled prefix."""
        ids = ResponseTokens.trailing_ids(response)
        if not ids or not separator:
            return separator
        # Whitespace-only separators are layout, even if the sampled text ends with a newline.
        if all(isinstance(piece, str) and not piece.strip() for piece in separator):
            return separator
        # Match the stop even when the model omitted leading layout (e.g. DeepSeek Coder).
        text = separator[0].lstrip() if len(separator) == 1 and isinstance(separator[0], str) else None
        sep_ids = self._encode_context_list([text] if text else separator)[0]
        for size in range(min(len(ids), len(sep_ids)), 0, -1):
            if ids[-size:] == sep_ids[:size]:
                if size == len(sep_ids):
                    return []
                # Keep trailing text in the same BPE run as the next query.
                if text:
                    prefix = self.tokenizer.decode(sep_ids[:size])
                    if prefix and text.startswith(prefix):
                        return [text[len(prefix):]]
                return [sep_ids[size:]]
        return separator

    def _encode_content_text(self, text: str) -> Optional[List[int]]:
        """Content text encoded as ordinary BPE, or None to tokenize as usual.

        Matches the official renderers that pass `allow_special=False`: the whole text is encoded once
        with special tokens disallowed, so markers merge with the surrounding text instead of
        becoming control ids.
        """
        markers = getattr(self.template_meta, 'content_text_markers', None) or []
        if not markers or not any(marker in text for marker in markers):
            return None
        bpe = getattr(self.tokenizer, 'model', None)
        if bpe is not None and hasattr(bpe, 'encode'):
            try:
                return list(bpe.encode(text, disallowed_special=()))
            except TypeError:
                pass
        return self._tokenize(text, split_special_tokens=True)

    def _concat_context_list(
        self,
        context_list: List[Context],
        res_context_list: List[Context],  # inplace
        res_context_type: List[ContextType],  # inplace
        system: Optional[str] = None,
        query: Optional[str] = None,
        response: Optional[str] = None,
        round0: Optional[int] = None,
    ) -> None:
        """Concat context list and replace placeholder"""
        # Only a WHOLE template piece can be a control token; payload pieces are their own,
        # so text that merely contains one is never rewritten.
        wired = self._wire_tokens() if self.template_meta.wire_tokens else {}
        round1 = None
        if round0 is not None:
            round1 = str(round0 + 1)
            round0 = str(round0)
        # One pass so payload text containing a placeholder survives verbatim; substituting
        # one at a time would rescan injected text and rewrite a user's literal '{{RESPONSE}}'.
        replacements = {
            name: value
            for name, value in (
                (_PLACEHOLDER_SYSTEM, system),
                (_PLACEHOLDER_QUERY, query),
                (_PLACEHOLDER_ROUND0, round0),
                (_PLACEHOLDER_ROUND1, round1),
            ) if value is not None
        }
        for context in context_list:
            if isinstance(context, str) and context in wired:
                res_context_list.append([wired[context]])
                res_context_type.append(ContextType.OTHER)
                continue
            elif isinstance(context, str):
                if '{{RESPONSE}}' == context:
                    assert response is not None
                    res_context_list.append(response)
                    res_context_type.append(ContextType.RESPONSE)
                    continue
                # only the query is pre-tokenized as content text; a system value keeps its
                # family-specific structure and goes through the normal encode
                if isinstance(query, str) and _PLACEHOLDER_QUERY in context:
                    tokens = self._encode_content_text(query)
                    if tokens is not None:
                        head, _, tail = context.partition(_PLACEHOLDER_QUERY)
                        if not any(placeholder in head + tail
                                   for placeholder in (_PLACEHOLDER_SYSTEM, _PLACEHOLDER_QUERY, _PLACEHOLDER_ROUND0,
                                                       _PLACEHOLDER_ROUND1)):
                            pieces = [piece for piece in (head, tokens, tail) if piece != '']
                            res_context_list += pieces
                            res_context_type += [ContextType.OTHER] * len(pieces)
                            continue
                if replacements and '{{' in context:
                    context = _PLACEHOLDER_RE.sub(lambda match: replacements.get(match.group(0), match.group(0)),
                                                  context)
            if len(context) == 0:
                continue
            res_context_list.append(context)
            res_context_type.append(ContextType.OTHER)

    def _simplify_context_list(self, context_list: List[Context], loss_scale_list: List[float],
                               inputs: StdTemplateInputs) -> Tuple[List[Context], List[float]]:
        """Merge anything in the context to simplify the inputs"""
        context_list, loss_scale_list = self._split_special_tokens(context_list, loss_scale_list)
        context_list, loss_scale_list = self._pre_tokenize(context_list, loss_scale_list, inputs)

        res: List[Context] = []  # result of context_list
        res_loss_scale: List[float] = []  # result of loss_scale_list
        temp: List[str] = []
        temp_loss_scale = 0.0
        for _i, (context, loss_scale) in enumerate(zip(context_list, loss_scale_list)):
            if isinstance(context, str) and (loss_scale == temp_loss_scale):
                temp.append(context)
            else:
                if len(temp) > 0:
                    res.append(''.join(temp))
                    res_loss_scale.append(temp_loss_scale)
                    temp.clear()
                if isinstance(context, str):  # loss_scale diff
                    temp.append(context)
                else:
                    res.append(context)
                    res_loss_scale.append(loss_scale)
                temp_loss_scale = loss_scale
        if len(temp) > 0:
            res.append(''.join(temp))
            res_loss_scale.append(temp_loss_scale)

        return res, res_loss_scale

    @staticmethod
    def _split_special_tokens(context_list: List[Context],
                              loss_scale_list: List[float]) -> Tuple[List[Context], List[float]]:
        """Split special tokens, for example `<image>`, `<video>`, this will help the replace_tag operation"""
        res: List[Context] = []
        loss_scale_res: List[float] = []
        for context, loss_scale in zip(context_list, loss_scale_list):
            contexts = []
            if isinstance(fetch_one(context), str):
                for d in split_str_parts_by(context, Template.special_tokens):
                    contexts.extend([d['key'], d['content']])
                contexts = [c for c in contexts if c]
                res.extend(contexts)
                loss_scale_res.extend([loss_scale] * len(contexts))
            else:
                res.append(context)
                loss_scale_res.append(loss_scale)
        return res, loss_scale_res

    def _tokenize(self, context, **kwargs):
        return self.tokenizer(context, return_attention_mask=False, add_special_tokens=False, **kwargs)['input_ids']

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        """Replace standard tags like `<image>` with the tokens the model needs; override per family.

        ``index`` is the media index (0 = first element); returns the content or input_ids after replacement.
        """
        if media_type == 'image':
            if self.mode == 'lmdeploy':
                return [[-100]]
            return self.image_placeholder
        elif media_type == 'video':
            if self.mode == 'vllm':
                from .media import load_vllm_video

                num_frames = get_env_args('vllm_num_frames', int, 16)
                video_data, video_metadatas = load_vllm_video(inputs.videos[index], num_frames)
                inputs.videos[index] = [(video_data, video_metadatas)]
                return self.video_placeholder
            else:
                return self.video_placeholder
        elif media_type == 'audio':
            return self.audio_placeholder

    def replace_ref(self, ref: str, index: int, inputs: StdTemplateInputs) -> List[Context]:
        """Replace a bbox-referenced object with content/input_ids (grounding); override per family."""
        return [ref]

    def replace_cot_process(self, inputs: StdTemplateInputs) -> List[Context]:
        """Replace the cot-process label for PRM training/inference; override per family."""
        return [self.cot_process_placeholder]

    @staticmethod
    def _get_bbox_str(bbox: List[int]) -> str:
        point = []
        for x, y in zip(bbox[::2], bbox[1::2]):
            point.append(f'({x},{y})')
        return ','.join(point)

    def replace_bbox(self, bbox: List[int], index: int, inputs: StdTemplateInputs) -> List[Context]:
        """Replace a bbox with content/input_ids (grounding); ``bbox`` is [x, y] or [x1, y1, x2, y2]."""
        return [f'[{self._get_bbox_str(bbox)}]']

    def _pre_tokenize_images(self, context_list: List[Context], loss_scale_list: List[float],
                             inputs: StdTemplateInputs) -> Tuple[List[Context], List[float]]:
        # https://github.com/modelscope/ms-swift/issues/3407
        # Fix the bounding box position offset issue in the Qwen2.5-VL grounding task.
        res: List[Context] = []
        res_loss_scale: List[float] = []
        inputs.image_idx = 0

        for context, loss_scale in zip(context_list, loss_scale_list):
            if context == '<image>' and inputs.is_multimodal and inputs.image_idx < len(inputs.images):
                c_list = self.replace_tag('image', inputs.image_idx, inputs)
                inputs.image_idx += 1
                loss_scale = 0.0 if self.template_backend == 'swift' else loss_scale
            else:
                c_list = [context]
            res += c_list
            res_loss_scale += [loss_scale] * len(c_list)
        return res, res_loss_scale

    def _pre_tokenize(self, context_list: List[Context], loss_scale_list: List[float],
                      inputs: StdTemplateInputs) -> Tuple[List[Context], List[float]]:
        """Before tokenization, replace standard tags with the content/input_ids the model needs."""
        context_list, loss_scale_list = self._pre_tokenize_images(context_list, loss_scale_list, inputs)
        if inputs.images and inputs.objects:
            self.normalize_bbox(inputs)
        # replace tag/object/box
        res: List[Context] = []  # result of context_list
        res_loss_scale: List[float] = []  # result of loss_scale_list

        # reset
        for k in ['video', 'audio', 'object', 'box']:
            setattr(inputs, f'{k}_idx', 0)

        for context, loss_scale in zip(context_list, loss_scale_list):
            for k in ['video', 'audio']:
                if (context == f'<{k}>' and inputs.is_multimodal
                        and getattr(inputs, f'{k}_idx') < len(getattr(inputs, f'{k}s'))):
                    c_list = self.replace_tag(k, getattr(inputs, f'{k}_idx'), inputs)
                    setattr(inputs, f'{k}_idx', getattr(inputs, f'{k}_idx') + 1)
                    loss_scale = 0.0
                    break
            else:
                ref = inputs.objects.get('ref') or []
                bbox = inputs.objects.get('bbox') or []
                if context == '<ref-object>' and inputs.ref_idx < len(ref):
                    idx = inputs.ref_idx
                    c_list = self.replace_ref(ref[idx], idx, inputs)
                    inputs.ref_idx += 1
                elif context == '<bbox>' and inputs.bbox_idx < len(bbox):
                    idx = inputs.bbox_idx
                    c_list = self.replace_bbox(bbox[idx], idx, inputs)
                    inputs.bbox_idx += 1
                elif context == '<cot-process>' and self.task_type == 'prm':
                    c_list = self.replace_cot_process(inputs)
                else:
                    c_list = [context]
            res += c_list
            res_loss_scale += [loss_scale] * len(c_list)
        return res, res_loss_scale

    @staticmethod
    def _add_default_tags(inputs: StdTemplateInputs):
        total_content = []
        for message in inputs.messages:
            content = message['content'] or ''
            if not isinstance(content, str):
                if message['role'] == 'user':
                    # Give up adding the default tag
                    return
                elif message['role'] == 'assistant':
                    continue
            total_content.append(content)
        total_content = '\n'.join(total_content)
        if inputs.system:
            total_content = f'{inputs.system}\n{total_content}'
        for media_type in ['image', 'audio', 'video']:
            media_key, media_tag = f'{media_type}s', f'<{media_type}>'
            medias = getattr(inputs, media_key)
            if not isinstance(medias, list):
                medias = [medias]
            if medias:
                num_media_tags = len(re.findall(media_tag, total_content))
                num_media = len(medias)
                num_new_tags = num_media - num_media_tags
                if num_new_tags > 0:
                    inputs.messages[0]['content'] = media_tag * num_new_tags + inputs.messages[0]['content']
                elif num_new_tags < 0:
                    logger.warning(
                        f'num_media: {num_media}, num_media_tags: {num_media_tags}, total_content: {total_content}. '
                        'We will only replace the frontmost media_tags while keeping the subsequent media_tags.')

    def _tokenize_run(self, pieces: List[str], piece_weights: List[float]) -> Tuple[List[int], List[int]]:
        """Tokenize adjacent string contexts as one string and map tokens back to their piece.

        Per-piece tokenization inserts word-start strides at boundaries (sentencepiece dummy
        prefix) the official jinja does not have; running pieces together keeps the jinja's ids
        while aligning labels/loss per piece. Returns ``(token_ids, piece_index_per_token)``;
        -1 masks ambiguous boundary tokens. A piece overriding ``_tokenize`` keeps the per-piece path.
        """
        merged = ''.join(pieces)
        token_ids = offsets = None
        if type(self)._tokenize is Template._tokenize:
            try:
                encoded = self.tokenizer(
                    merged, add_special_tokens=False, return_attention_mask=False, return_offsets_mapping=True)
                token_ids = encoded['input_ids']
                offsets = encoded['offset_mapping']
            except Exception:  # noqa: BLE001 -- slow tokenizers expose no offsets
                token_ids = offsets = None
        if token_ids is None or offsets is None or len(offsets) != len(token_ids):
            return self._tokenize_run_by_prefix(merged, pieces)
        starts = []
        position = 0
        for piece in pieces:
            starts.append(position)
            position += len(piece)
        owners = []
        for start, end in offsets:
            index = min(max(bisect.bisect_right(starts, start) - 1, 0), len(pieces) - 1)
            last = min(max(bisect.bisect_right(starts, end - 1) - 1, index), len(pieces) - 1)
            if end <= start or last > index and any(weight <= 0 for weight in piece_weights[index:last + 1]):
                index = -1
            owners.append(index)
        return token_ids, owners

    def _tokenize_run_by_prefix(self, merged: str, pieces: List[str]) -> Tuple[List[int], List[int]]:
        """``_tokenize_run`` for a tokenizer exposing no offsets (slow sentencepiece).

        Encode the merged string once and locate each piece boundary by encoding the prefix there;
        trust a boundary only when the ids match exactly, else encode each piece on its own.
        """
        token_ids = list(self._tokenize(merged))
        bounds, position = [], 0
        for piece in pieces[:-1]:
            position += len(piece)
            prefix = list(self._tokenize(merged[:position]))
            if prefix != token_ids[:len(prefix)] or (bounds and len(prefix) < bounds[-1]):
                token_ids, owners = [], []
                for index, single in enumerate(pieces):
                    ids = self._tokenize(single)
                    token_ids += ids
                    owners += [index] * len(ids)
                return token_ids, owners
            bounds.append(len(prefix))
        owners = []
        for index, bound in enumerate(bounds + [len(token_ids)]):
            previous = bounds[index - 1] if index else 0
            owners += [index] * (bound - previous)
        return token_ids, owners

    def _tokenize_run_continuation(self, head_run: Tuple[List[str], List[float], List[int]], pieces: List[str],
                                   piece_weights: List[float]) -> Tuple[List[int], List[int]]:
        """Tokenize the answer run that follows the prompt run ending at the answer boundary.

        The prompt keeps the ids it encodes to on its own, which is what the inference path feeds the
        model. The answer takes the ids it has as that prompt's continuation, and falls back to its own
        encoding when a token would straddle the boundary: such a token carries prompt characters into
        the answer and leaves the answer's first token unsupervised.
        """
        head_pieces, head_weights, head_ids = head_run
        joint_ids, joint_owners = self._tokenize_run(head_pieces + pieces, head_weights + piece_weights)
        if joint_ids[:len(head_ids)] == head_ids:
            owners = [
                owner - len(head_pieces) if owner >= len(head_pieces) else -1 for owner in joint_owners[len(head_ids):]
            ]
            return joint_ids[len(head_ids):], owners
        return self._tokenize_run(pieces, piece_weights)

    def _encode_context_list(
            self,
            context_list: List[Context],
            loss_scale_list: Optional[List[float]] = None,
            protected_boundaries: Optional[set[int]] = None) -> Tuple[List[int], List[int], List[float]]:
        is_binary_loss_scale = self.is_binary_loss_scale
        if is_binary_loss_scale is None:
            is_binary_loss_scale = self.loss_scale.is_binary_loss_scale
        input_ids: List[int] = []
        labels: List[int] = []
        loss_scale: List[float] = []
        if loss_scale_list is None:
            loss_scale_list = [0.0] * len(context_list)
        index = 0
        last_run = None
        head_run = None
        while index < len(context_list):
            context = context_list[index]
            if context is _ANSWER_BOUNDARY:
                # The prompt ends here; the answer that follows keeps the ids it has as its continuation.
                head_run = last_run
                index += 1
                continue
            if not isinstance(context, str):
                token_list = list(context)
                weights = [loss_scale_list[index]] * len(token_list)
                index += 1
                last_run = head_run = None
            else:
                # A run of adjacent strings is tokenized as one string, boundary strides and all.
                end = index
                while end < len(context_list) and isinstance(context_list[end], str):
                    end += 1
                pieces = context_list[index:end]
                piece_weights = loss_scale_list[index:end]
                if head_run is not None:
                    token_list, owners = self._tokenize_run_continuation(head_run, pieces, piece_weights)
                    head_run = None
                else:
                    token_list, owners = self._tokenize_run(pieces, piece_weights)
                weights = [piece_weights[owner] if owner >= 0 else 0.0 for owner in owners]
                index = end
                last_run = (pieces, piece_weights, token_list)
            input_ids += token_list
            if protected_boundaries is not None and isinstance(context, ResponseTokens) and token_list:
                # A masked response can start immediately after a supervised prompt (loss_scale=all).
                if weights[-1] <= 0 and labels and labels[-1] >= 0:
                    protected_boundaries.add(len(labels))
                elif weights[-1] > 0 and (index == len(loss_scale_list) or loss_scale_list[index] <= 0):
                    protected_boundaries.add(len(input_ids))
            for token, weight in zip(token_list, weights):
                labels.append(token if weight > 0.0 else -100)
            if not is_binary_loss_scale:
                loss_scale.extend(weights)
        if is_binary_loss_scale:
            loss_scale = None
        return input_ids, labels, loss_scale

    @staticmethod
    def _add_dynamic_eos(input_ids: List[int],
                         labels: List[int],
                         loss_scale: Optional[List[int]],
                         suffix_tokens_id: List[int],
                         protected_boundaries: Optional[set[int]] = None) -> None:
        suffix_len = len(suffix_tokens_id)
        start = 0
        for i in range(1, len(labels) + 1):
            if labels[i - 1] >= 0 and i < len(labels) and labels[i] == -100:
                # Only restore text SFT separators, never a masked or unsampled rollout token.
                start = 0 if protected_boundaries and i in protected_boundaries else i
            elif start > 0 and labels[i - 1] == -100 and (i == len(labels) or labels[i] >= 0):
                # [0, 1, 2, -100(start), -100, 3(i), 4]
                length = i - start
                if length >= suffix_len and input_ids[start:start + suffix_len] == suffix_tokens_id:
                    labels[start:start + suffix_len] = suffix_tokens_id
                    if loss_scale and loss_scale[start:start + suffix_len] == [0] * suffix_len:
                        loss_scale[start:start + suffix_len] = [1] * suffix_len

    @staticmethod
    def _get_std_messages(messages):
        if messages and messages[0]['role'] == 'assistant':
            messages.insert(0, {'role': 'user', 'content': ''})  # pretrain
        # no even-length padding: `_swift_encode` renders a trailing query segment as the
        # inference generation prompt (add_generation_prompt=True), like the official jinja.

    def _jinja_encode(self, inputs: StdTemplateInputs):
        messages = list(inputs.messages)
        if inputs.system is None:
            # Fix default_system passed from command line being ignored.
            inputs.system = self.template_meta.default_system
        if inputs.system is not None:
            messages.insert(0, {'role': 'system', 'content': inputs.system})
        if messages[-1]['content'] is None:
            messages.pop()
        # The role-derived default suits a dataset sample; a caller rendering this list as a PREFIX
        # of a longer one overrides add_generation_prompt per sample (else render_delta cannot append).
        requested = inputs.extra_kwargs.get('add_generation_prompt')
        add_generation_prompt = messages[-1]['role'] != 'assistant' if requested is None else bool(requested)
        kwargs = {}
        if inputs.tools:
            kwargs['tools'] = inputs.tools
        kwargs.update(self.chat_template_kwargs)
        kwargs.update(inputs.chat_template_kwargs)
        enable_thinking = self._get_enable_thinking(inputs)
        if enable_thinking is not None and (self.template_meta.is_thinking or enable_thinking):
            kwargs[self.jinja_enable_thinking_key] = enable_thinking
        explicit_preserve = 'preserve_thinking' in inputs.chat_template_kwargs
        if self.template_meta.is_thinking and (enable_thinking is not None or explicit_preserve
                                               or self.preserve_thinking is not None):
            kwargs['preserve_thinking'] = self._get_preserve_thinking(inputs)
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs)
        if self.is_training and self.task_type == 'causal_lm':
            # Training weighs the assistant turns (minus message-level ``loss`` masks) like the swift
            # backend; a template the range pass cannot read falls back to the whole render at weight 1.
            from jinja2 import TemplateError
            from twinkle.template.utils import jinja_assistant_ranges

            selected = {
                index
                for index, message in enumerate(messages)
                if message.get('role') == 'assistant' and message.get('loss', 1) != 0
            }
            try:
                spans = jinja_assistant_ranges(
                    self.tokenizer, messages, selected, text, add_generation_prompt=add_generation_prompt, **kwargs)
            except (TemplateError, TypeError, ValueError):
                spans = None
            if spans is not None:
                contexts, weights, cursor = [], [], 0
                for start, end in spans:
                    start, end = max(cursor, min(start, len(text))), min(end, len(text))
                    if start > cursor:
                        contexts.append(text[cursor:start])
                        weights.append(0.0)
                    if end > start:
                        contexts.append(text[start:end])
                        weights.append(1.0)
                    cursor = max(start, end)
                if cursor < len(text):
                    contexts.append(text[cursor:])
                    weights.append(0.0)
                return contexts or [text], weights or [0.0], len(contexts) or 1
        answer_len = 1 if self.is_training else 0
        return [text], [1.0], answer_len

    def _get_system(self, inputs: StdTemplateInputs) -> Optional[str]:
        template_meta = self.template_meta
        system = inputs.system
        tools = inputs.tools
        template_meta.check_system(system)
        if system is None:
            system = template_meta.default_system

        if tools and not template_meta.tools_after_system:
            # A split-projection prefix can be the folded system head alone: pass None, not an empty
            # index. _format_tools must tolerate user_message=None and return a system-only prefix.
            first_message = inputs.messages[0] if inputs.messages else None
            system = self.agent_template._format_tools(tools, system, first_message)
        return system

    def _non_thinking_prefix_start(self, messages) -> int:
        last_assistant = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]['role'] == 'assistant'), -1)
        return max(self._get_last_user_index(messages), last_assistant)

    def _is_add_non_thinking_round(self, messages, i, start_idx):
        return i >= start_idx and messages[i]['role'] == 'assistant'

    def _add_non_thinking_prefix(self,
                                 inputs,
                                 thinking_prefix='<think>',
                                 non_thinking_prefix: Optional[str] = None) -> None:
        messages = inputs.messages
        if non_thinking_prefix is None:
            non_thinking_prefix = self.template_meta.train_final_think_block
        if not non_thinking_prefix:
            return
        start_idx = self._non_thinking_prefix_start(messages)
        for i, message in enumerate(messages):
            if not self._is_add_non_thinking_round(messages, i, start_idx):
                continue
            content = message['content']
            parts = content if isinstance(content, list) else [content]
            if parts and isinstance(parts[0], str) and not parts[0].startswith((thinking_prefix, non_thinking_prefix)):
                parts[0] = non_thinking_prefix + parts[0]
                message['content'] = parts if isinstance(content, list) else parts[0]

    def _remove_thinking_content(self, content: str, thinking_suffix='</think>') -> str:
        content = content.split(thinking_suffix)[-1].strip()
        return self.template_meta.history_thinking_prefix + content

    @staticmethod
    def _get_last_user_index(messages) -> int:
        for i in range(len(messages) - 1, -1, -1):
            message = messages[i]
            if message['role'] == 'user' or (message['role'] == 'tool' and message.get('_tool_user_followup')):
                return i
        return -1

    def _get_current_round_start(self, messages) -> int:
        return self._get_last_user_index(messages)

    def _remove_history_thinking(self, inputs, keep_tool_call_history: bool = False) -> None:
        messages = inputs.messages
        current_round_start = self._get_current_round_start(messages)
        for i, message in enumerate(messages):
            if message['role'] == 'assistant' and i < current_round_start:
                if keep_tool_call_history and i + 1 < len(messages) and messages[i + 1]['role'] == 'tool':
                    continue
                content = message['content']
                # After merge, content may be a list; only process the first element.
                if isinstance(content, list) and content and isinstance(content[0], str):
                    content[0] = self._remove_thinking_content(content[0])
                elif isinstance(content, str):
                    message['content'] = self._remove_thinking_content(content)

    def _fold_reasoning_content(self, inputs) -> None:
        """Fold each assistant turn's ``reasoning_content`` into ``content`` in this family's form."""
        for message in inputs.messages:
            if message['role'] != 'assistant':
                continue
            reasoning = message.pop('reasoning_content', None)
            if not reasoning:
                continue
            content = message.get('content') or ''
            if not isinstance(content, str):
                raise ValueError(
                    f'an assistant turn with reasoning_content must have text content, got {type(content)}.')
            message['content'] = self._thinking_turn_text(reasoning.strip('\n'), content.lstrip('\n'))

    def _thinking_turn_text(self, reasoning: str, content: str) -> str:
        """The reasoned-turn form ``open + reasoning + close + content`` of this family."""
        if '<think>' in content:
            raise ValueError('an assistant turn carries both reasoning_content and inline <think> content; keep the '
                             'reasoning in one of the two.')
        open_marker, close = self._thinking_marks()
        return f'{open_marker}{reasoning}{close}{content}'

    def _thinking_marks(self) -> Tuple[str, str]:
        """``(open, close)`` around a reasoning block, derived from the family's declared thinking marks.

        ``non_thinking_prefix`` is the empty thinking block, so the text after its open marker is
        exactly close + separator; a close-only prefix keeps the declared open. Families whose
        marks cannot express their wire form (Gemma's channels) override this.
        """
        empty, open_marker = self.template_meta.non_thinking_prefix, self.template_meta.thinking_prefix
        if empty.startswith('</'):
            close = empty
        elif open_marker and empty.startswith(open_marker):
            close = empty[len(open_marker):]
        elif '</' in empty:
            open_marker, sep, tail = empty.partition('</')
            close = sep + tail
            if open_marker.endswith('\n\n'):  # pad like '<think>\n' + '\n</think>', the Qwen3 convention
                open_marker, close = open_marker[:-1], '\n' + close
        else:
            close = '\n</think>\n\n'
        if not open_marker:
            open_marker = '<think>\n' if close.startswith('\n') else '<think>'
        return open_marker, close

    @property
    def reasoning_open_marker(self):
        return self._thinking_marks()[0]

    @property
    def reasoning_close_marker(self):
        return self._thinking_marks()[1]

    def _reasoning_started(self, input_ids) -> bool:
        open_marker, close_marker = self._thinking_marks()
        return _reasoning_is_open(input_ids, self.tokenizer, open_marker, close_marker)

    def _split_reasoning(self, text: str, *, reasoning_started: bool = False) -> Tuple[Optional[str], str]:
        meta = self.template_meta
        if not (meta.is_thinking or meta.thinking_prefix or meta.non_thinking_prefix):
            return None, text
        open_marker, close_marker = (mark.strip() for mark in self._thinking_marks())
        return split_reasoning(
            text, open_marker=open_marker, close_marker=close_marker, reasoning_started=reasoning_started)

    def _swift_prepare_inputs(self, inputs: StdTemplateInputs):
        """Merge/format consecutive messages by role, in place.

        Consecutive assistant messages merge into one response (consecutive user messages do NOT --
        the jinja renders each as its own turn); tool messages after an assistant are combined via
        ``agent_template._format_tool_responses``.
        """
        self._preprocess_tool_call(inputs)
        messages = inputs.messages
        if len(messages) < 2:
            return
        i = 1
        while i < len(messages):
            pre_message, message = messages[i - 1], messages[i]
            pre_role, pre_content = pre_message['role'], pre_message['content']
            role, content = message['role'], message['content']
            if pre_role == 'assistant' and role == 'tool' and self.template_backend == 'swift':
                i_start = i
                while i + 1 < len(messages) and messages[i + 1]['role'] == 'tool':
                    i += 1
                agent = self.agent_template
                agent.template_meta = self.template_meta
                pre_message['content'], tool_content = agent._format_tool_responses(pre_content,
                                                                                    messages[i_start:i + 1])
                query_message = {'role': 'tool', 'content': tool_content}
                user_end = i + 1
                while (user_end < len(messages) and messages[user_end]['role'] == 'user'
                       and isinstance(messages[user_end]['content'], str)):
                    user_end += 1
                is_react = agent.keyword.action in pre_content and agent.keyword.action_input in pre_content
                if user_end > i + 1 and self.use_chat_template:
                    if is_react and agent.uses_react_tool_responses:
                        merged = agent._format_react_tool_user_followup(tool_content, messages[i + 1:user_end])
                    else:
                        merged = agent._format_tool_user_followup(messages[i_start:i + 1], messages[i + 1:user_end])
                    if merged is not None:
                        query_message = {
                            **messages[user_end - 1],
                            'role': 'tool',
                            'content': merged,
                            '_tool_user_followup': True,
                        }
                        i = user_end - 1
                messages[i_start:i + 1] = [query_message]
                i = i_start + 1
            elif pre_role == 'tool' and role == 'user' and not self.use_chat_template:
                raise ValueError('A user turn after a tool result requires use_chat_template=True: the non-chat '
                                 'encoder keeps only the last round and would silently drop the tool context. '
                                 'Enable use_chat_template or use a single-round sample.')
            elif pre_role == 'assistant' and role == 'assistant':
                # Consecutive assistant messages belong to one response; merge them into one turn.
                if self.template_backend == 'swift' and pre_role == 'assistant':
                    for key in ['content', 'loss', 'loss_scale']:
                        pre_val = pre_message.get(key)
                        cur_val = message.get(key)
                        pre_message[key] = (pre_val if isinstance(pre_val, list) else [pre_val]) + (
                            cur_val if isinstance(cur_val, list) else [cur_val])
                else:
                    pre_message['content'] = pre_content + content
                messages.pop(i)
            else:
                i += 1

    def _on_messages_ready(self, inputs: StdTemplateInputs) -> None:
        """Hook after the thinking policy and message pairing, before the contexts are built.

        A family that rewrites message content into its own encoding form does it here, so later
        passes see the final shape instead of relying on where this call happens to sit.
        """
        return

    def _get_response_suffix(self, response_message: Optional[Dict[str, Any]] = None) -> List[Context]:
        """Return the final answer suffix, or the boundary to supervise between turns if no message is given."""
        return self.template_meta.suffix

    def _swift_encode(self, inputs: StdTemplateInputs):
        template_meta = self.template_meta
        if self.use_chat_template:
            if self.add_non_thinking_prefix and self.template_meta.train_final_think_block is not None:
                self._add_non_thinking_prefix(inputs)
            preserve_thinking = self._get_preserve_thinking(inputs)
            if not preserve_thinking:
                self._remove_history_thinking(inputs)
            system = self._get_system(inputs)
        else:
            system = None
        self._get_std_messages(inputs.messages)
        # The next rollout prompt normally omits add_eos. Replay its history as in training.
        eos_policy = inputs.extra_kwargs.get('add_eos')
        exact_ids = eos_policy is False or (eos_policy is None and not self.is_training
                                            and self.task_type == 'causal_lm')
        if exact_ids:
            ResponseTokens.mark_responses(inputs.messages)
        self._on_messages_ready(inputs)
        self._validate_message_capabilities(inputs.messages)

        res_context_list: List[Context] = []
        res_context_types: List[ContextType] = []
        sep_token = None
        if template_meta.auto_add_bos:
            all_tokens = self.tokenizer.encode('a')
            single_token = self.tokenizer.encode('a', add_special_tokens=False)
            assert len(single_token) == 1
            idx = all_tokens.index(single_token[0])
            bos_token = all_tokens[:idx]
            sep_token = all_tokens[idx + 1:]
            if bos_token:
                res_context_list.append(bos_token)
                res_context_types.append(ContextType.OTHER)

        if self.template_meta.is_post_system or not system:
            prefix = template_meta.prefix
        else:
            prefix = template_meta.system_prefix
        self._concat_context_list(prefix, res_context_list, res_context_types, system=system)
        if system and inputs.tools and template_meta.tools_after_system:
            # the jinja prints the tools block between the system block and the first turn (Mistral
            # 2512: '[AVAILABLE_TOOLS]' follows '[/SYSTEM_PROMPT]')
            first_message = inputs.messages[0] if inputs.messages else None
            res_context_list.append(self.agent_template._format_tools(inputs.tools, '', first_message))
            res_context_types.append(ContextType.OTHER)

        # A conversation can render with ZERO turns: a system-only prefix reaches here with an
        # empty message list; the system block is already rendered above, with no response to weigh.
        assert len(inputs.messages) > 0 or system, f'inputs.messages: {inputs.messages}'
        # A round is a maximal run of user/tool queries followed by one assistant response, the
        # shape the jinja renders; a trailing query run with no response is the generation prompt.
        rounds = split_rounds(inputs.messages)

        # A trailing query run normally renders as the generation prompt (opener + response prefix);
        # a caller rendering this list as a PREFIX suppresses both per sample.
        requested_prompt = inputs.extra_kwargs.get('add_generation_prompt')
        wants_generation_prompt = True if requested_prompt is None else bool(requested_prompt)

        response_prefix = self._get_response_prefix(inputs) if wants_generation_prompt else None
        # Zero-round render (system-only): neither a response nor a suffix is produced, so the
        # answer length below must read defined values rather than the loop's last iteration.
        response = None
        extra_context_list: List[Context] = []
        for round_idx, (query_messages, response_message) in enumerate(rounds):
            last_round = round_idx == len(rounds) - 1
            # Each query message renders its own block; the opener is emitted once per round right
            # before the response, so a round may hold several query messages like the jinja.
            for query_message in query_messages:
                query_role, query = query_message['role'], query_message['content']
                if query_role == 'tool':
                    # The agent pre-rendered this block: it is payload, so no slot substitution runs
                    # over it (a literal '{{QUERY}}' inside a tool result must survive).
                    context_list = query.copy() if isinstance(query, list) else [query]
                    block_slots = {'system': None, 'query': None, 'round0': None}
                elif template_meta.is_post_system and system is not None and last_round and response_message is None:
                    # post-system families render the system block on the trailing generation prompt
                    # only, never on the rounds that carry a response (Mistral-Nemo)
                    context_list = template_meta.system_prompt.copy()
                    block_slots = {'system': system, 'query': query, 'round0': round_idx}
                else:
                    context_list = template_meta.prompt.copy()
                    block_slots = {'system': system, 'query': query, 'round0': round_idx}
                self._concat_context_list(
                    context_list,
                    res_context_list,
                    res_context_types,
                    **block_slots,
                )
            # An assistant turn continuing after tool outputs opens with the tool block's own closing
            # markers in some families (DeepSeek V3.1): no turn opener there (unless trailing user content).
            opener_suppressed = (
                template_meta.suppress_opener_after_tool and query_messages
                and all(query_message['role'] == 'tool' and not query_message.get('_tool_user_followup')
                        for query_message in query_messages))
            if template_meta.response_opener and not opener_suppressed:
                opener = template_meta.response_opener.copy()
                if response_message is None and not wants_generation_prompt:
                    # The caller asked for no generation prompt, so the trailing queries render
                    # bare: no opener, matching the response_prefix suppressed above.
                    opener = []
                elif response_message is None and template_meta.generation_opener is not None:
                    # the jinja ends the prompt with a different opener than the one it puts
                    # before a response
                    opener = template_meta.generation_opener.copy()
                elif response_message is None and not template_meta.opener_on_generation_prompt:
                    opener = []
                elif response_message is None and template_meta.strip_opener_whitespace:
                    # generation prompt: drop the single trailing whitespace the opener keeps before
                    # a response (only one; the rest belongs to the prompt).
                    opener = [item[:-1] if isinstance(item, str) and item[-1:].isspace() else item for item in opener]
                self._concat_context_list(opener, res_context_list, res_context_types)
            response = None if response_message is None else response_message['content']
            context_list = []
            extra_context_list = []
            extra_context_type = None
            if response is not None and not last_round:
                # Not the last round: separate this response from the next turn.
                context_list = ['{{RESPONSE}}']
                extra_context_list = template_meta.chat_sep
                extra_context_type = ContextType.OTHER
            elif response is not None:
                # It is the final round, and the response exists (during training).
                context_list = ['{{RESPONSE}}']
                # The GLM-4.5 assistant part (tool call) may end with <|observation|>,
                # and here we avoid adding <|user|>.
                response_content = response
                if not isinstance(response_content, str):
                    if (isinstance(response_content, list) and response_content
                            and isinstance(response_content[-1], str)):
                        response_content = response_content[-1]
                    else:
                        token_ids = (
                            response_content if isinstance(response_content, list) else response_content['token_ids'])
                        response_content = self.tokenizer.decode(token_ids[-20:])
                endswith_stop_words = any(
                    response_content.endswith(stop_word) for stop_word in template_meta.stop_words
                    if isinstance(stop_word, str))
                # self.is_training needed because we may want to continue generation from
                # the current response
                add_eos = inputs.extra_kwargs.get('add_eos')
                if add_eos is None:
                    add_eos = ((self.is_training or self.task_type != 'causal_lm') and not sep_token
                               and not endswith_stop_words)
                if add_eos:
                    extra_context_list = self._get_response_suffix(response_message)
                    extra_context_type = ContextType.SUFFIX
            elif response_prefix:
                # final round and during inference.
                context_list = [response_prefix]

            if context_list:
                self._concat_context_list(
                    context_list,
                    res_context_list,
                    res_context_types,
                    response=response,
                    system=system,
                    round0=round_idx,
                )
            # the separator / suffix are template pieces too: a control token among them is
            # emitted as its id like in _concat_context_list
            extra_context_list = self._wire(extra_context_list)
            if not last_round:
                extra_context_list = self._remove_response_separator_overlap(response, extra_context_list)
            res_context_list += extra_context_list
            res_context_types += [extra_context_type] * len(extra_context_list)
        if template_meta.auto_add_bos and sep_token:
            res_context_list.append(sep_token)
            res_context_types.append(ContextType.SUFFIX)
        # Loss-scale strategies index strict query/response pairs; rebuild that pairing from rounds
        # so a round with several query messages still maps to one response.
        paired_messages = []
        for query_messages, response_message in rounds:
            paired_messages.append(merge_query_messages(query_messages))
            paired_messages.append(response_message if response_message is not None else {
                'role': 'assistant',
                'content': None
            })
        res_context_list, loss_scale_list = self.loss_scale(res_context_list, res_context_types, paired_messages,
                                                            **inputs.extra_kwargs)
        if self.is_training:
            answer_len = len(extra_context_list) + bool(response is not None)
        else:
            answer_len = 0
        return res_context_list, loss_scale_list, answer_len

    def _truncate(self, input_ids: List[int], labels: Optional[List[int]], encoded,
                  truncation_strategy: Literal['left', 'right']):
        row = {**encoded, 'input_ids': input_ids}
        if labels is not None:
            row['labels'] = labels
        result = truncate_rows(
            row,
            self.max_length,
            truncation_strategy,
            placeholder_tokens=self.placeholder_tokens,
            multimodal=self.is_multimodal,
            supervised=self.task_type not in NO_SHIFT_TASK_TYPES)[0]
        encoded.clear()
        encoded.update(result)
        return result['input_ids'], result.get('labels')

    @staticmethod
    def _get_length(input_ids, labels):
        # input_ids might be a tensor.
        lengths = [0]
        if input_ids is not None:
            lengths.append(len(input_ids))
        if labels is not None:
            lengths.append(len(labels))
        length = max(lengths)
        return length

    def _encode_for_mode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        """Mode dispatch for `_encode_truncated`. A template whose renderer also owns the
        engine-mode prompt overrides this hook: the engine branch calls `Template._encode`
        directly, so a subclass `_encode` override alone would be bypassed there."""
        if self.mode in {'vllm', 'lmdeploy', 'sglang'}:
            # For multi-modal models, images do not need to be pre processed here
            # vllm/lmdeploy/sglang will handle the logic
            encoded = Template._encode(self, inputs)
            keys = ['images', 'audios', 'videos']
            if self.mode == 'vllm':
                keys.append('mm_processor_kwargs')
            for key in keys:
                value = getattr(inputs, key)
                if value:
                    encoded[key] = value
        else:
            encoded = self._encode(inputs)
        return encoded

    def _encode_truncated(self, inputs: StdTemplateInputs):
        self._preprocess_inputs(inputs)
        encoded = self._encode_for_mode(inputs)
        input_ids = encoded.get('input_ids')
        labels = encoded.get('labels')
        length = self._get_length(input_ids, labels)
        if self.max_length is not None and length > self.max_length:
            if self.truncation_strategy in {'right', 'left'}:
                input_ids, labels = self._truncate(
                    input_ids, labels, encoded, truncation_strategy=self.truncation_strategy)
                length = self._get_length(input_ids, labels)
            elif self.truncation_strategy in {'raise', 'delete'}:
                raise MaxLengthError(
                    f'Current length of row({length}) is larger than the max_length({self.max_length}).')
            elif self.truncation_strategy == 'split':
                return truncate_rows(
                    encoded,
                    self.max_length,
                    'split',
                    multimodal=self.is_multimodal,
                    supervised=self.task_type not in NO_SHIFT_TASK_TYPES)
            else:
                raise ValueError(f'Invalid truncation_strategy: {self.truncation_strategy}')
        encoded['length'] = length
        encoded['input_ids'] = input_ids
        if self.task_type in {'seq_cls', 'embedding', 'reranker', 'generative_reranker', 'decision'}:
            encoded.pop('labels', None)
            encoded.pop('loss_scale', None)
        else:
            encoded['labels'] = labels
        return encoded

    def _answer_boundary_index(self, context_list: List[Context], answer_len: Optional[int]) -> Optional[int]:
        """Index of the context the final answer starts at, or None when there is no answer to split.

        The prompt keeps the ids it encodes to on its own only when the run that spans the boundary
        is cut there. A backend that reports no usable answer length leaves the run whole: guessing
        the boundary from the loss weights can cut inside the answer, where the split does not hold.
        """
        if not self.is_training:
            return None
        total = len(context_list)
        return total - answer_len if answer_len and 0 < answer_len < total else None

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        inputs.messages = deepcopy(inputs.messages)
        self._swift_prepare_inputs(inputs)
        res_context_list, loss_scale_list, answer_len = self._render_contexts(inputs)
        encoded = {}
        protected_boundaries = set()
        if self.is_encoder_decoder:
            total_len = len(res_context_list)
            for key, _slice in zip(['prompt', 'answer'],
                                   [slice(0, total_len - answer_len),
                                    slice(total_len - answer_len, total_len)]):
                context_list, loss_scale = self._simplify_context_list(res_context_list[_slice],
                                                                       loss_scale_list[_slice], inputs)
                ends = set()
                input_ids, labels, loss_scale = self._encode_context_list(context_list, loss_scale, ends)
                offset = len(encoded.get('prompt_input_ids', []))
                protected_boundaries.update(offset + end for end in ends)
                encoded[f'{key}_input_ids'] = input_ids
                encoded[f'{key}_labels'] = labels
                encoded[f'{key}_loss_scale'] = loss_scale
            input_ids = encoded['prompt_input_ids'] + encoded['answer_input_ids']
            labels = encoded['prompt_labels'] + encoded['answer_labels']
            loss_scale = None
            if isinstance(encoded['prompt_loss_scale'], list):
                loss_scale = encoded['prompt_loss_scale'] + encoded['answer_loss_scale']
        else:
            boundary = self._answer_boundary_index(res_context_list, answer_len)
            if boundary is not None:
                res_context_list.insert(boundary, _ANSWER_BOUNDARY)
                loss_scale_list.insert(boundary, 0.0)
            res_context_list, loss_scale_list = self._simplify_context_list(res_context_list, loss_scale_list, inputs)
            input_ids, labels, loss_scale = self._encode_context_list(res_context_list, loss_scale_list,
                                                                      protected_boundaries)
        suffix = self._encode_context_list(self._get_response_suffix())[0]
        self._add_dynamic_eos(input_ids, labels, loss_scale, suffix, protected_boundaries)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        if encoded.get('labels') is not None:
            encoded['labels'][0] = -100
        if encoded.get('loss_scale') is not None:
            encoded['loss_scale'][0] = 0
        if not self.is_training:
            for k in list(encoded.keys()):
                if k.endswith('labels') or k.endswith('loss_scale'):
                    encoded[k] = None
        return encoded

    def _render_contexts(self, inputs: StdTemplateInputs) -> Tuple[List[Context], List[float], int]:
        """The conversation as the template backend in effect renders it: contexts, weights, answer length."""
        backend = self.template_backend
        if (self.template_meta.template_type == 'dummy' and self.use_chat_template and not self.is_training
                and self.task_type == 'causal_lm'):
            backend = 'jinja'
            logger.info_once(f'Setting template_backend: {backend}')
        if backend == 'swift':
            return self._swift_encode(inputs)
        return self._jinja_encode(inputs)

    def _render_text(self, inputs: StdTemplateInputs) -> Optional[str]:
        """The rendered conversation as one text, or None when a context is already token ids.

        The text is what ``_encode_context_list`` tokenizes as one string, so re-tokenizing a
        slice of it (``render_delta``'s seam) yields the ids a decoder continuing the prefix
        produces.
        """
        contexts, _, _ = self._render_contexts(inputs)
        if not all(isinstance(context, str) for context in contexts):
            return None
        return ''.join(contexts)

    def _get_megatron_cp_length(self, length) -> int:
        cp_size = self.sequence_parallel_size
        if not self.use_megatron or cp_size == 1:
            return length
        return math.ceil(length / (cp_size * 2)) * (cp_size * 2)

    def _handle_megatron_cp(self, batch: List[Dict[str, Any]]) -> None:
        cp_size = self.sequence_parallel_size
        if not self.use_megatron or cp_size == 1:
            return
        for encoded in batch:
            input_ids = encoded['input_ids']
            padding_len = math.ceil(len(input_ids) / (cp_size * 2)) * (cp_size * 2) - len(input_ids)
            input_ids += [self.tokenizer.pad_token_id] * padding_len
            if encoded.get('labels') is not None:
                encoded['labels'] += [-100] * padding_len
            if encoded.get('loss_scale') is not None:
                encoded['loss_scale'] += [0] * padding_len
            if encoded.get('length') is not None:
                encoded['length'] += padding_len
            if encoded.get('mm_token_type_ids') is not None:
                encoded['mm_token_type_ids'] = F.pad(encoded['mm_token_type_ids'], (0, padding_len), value=0)

    def debug_logger(self, inputs):
        if not strtobool(os.getenv('SWIFT_DEBUG', 'false')):
            return
        if 'input_ids' in inputs:
            k = 'input_ids'
            val = inputs['input_ids']
        elif 'generate_ids' in inputs:
            k = 'generate_ids'
            val = inputs['generate_ids']
        for v in val:
            self.print_inputs({k: v.tolist()})

    @staticmethod
    def _split_list(inputs: List[int], x: int) -> List[List[int]]:
        idxs = findall(inputs, x)
        idxs.append(len(inputs))
        res = []
        lo = 0
        for idx in idxs:
            res.append(inputs[lo:idx])
            lo = idx + 1
        return res

    def replace_video2image(self, load_video_func, inputs, replace_tag: Callable) -> List[Context]:
        context_list = []
        if self.mode in {'vllm', 'lmdeploy'}:
            video = inputs.videos.pop(inputs.video_idx)
            inputs.video_idx -= 1
        else:
            video = inputs.videos[inputs.video_idx]
        images = inputs.images
        new_images = load_video_func(video)
        inputs.images = images[:inputs.image_idx] + new_images + images[inputs.image_idx:]
        for i in range(len(new_images)):
            context_list += replace_tag(i)
        inputs.image_idx += len(new_images)
        return context_list

    def get_generate_ids(self, generate_ids: Union[torch.Tensor, List[int]],
                         num_prompt_tokens: int) -> Union[torch.Tensor, List[int]]:
        if self.skip_prompt:
            generate_ids = generate_ids[..., num_prompt_tokens:]
        return generate_ids

    def post_process_generate_response(self, response: str, inputs: StdTemplateInputs) -> str:
        return response

    def pre_forward_hook(self, model: nn.Module, args, kwargs):
        old_kwargs = to_device(kwargs, model.device)
        hook_kwargs = old_kwargs
        shifts_labels = self.task_type not in NO_SHIFT_TASK_TYPES and old_kwargs.get('labels') is not None
        if shifts_labels:
            hook_kwargs = unshift_row(old_kwargs)
        kwargs = self._post_encode(model, hook_kwargs)
        if shifts_labels and kwargs.get('labels') is not None:
            kwargs = shift_row(kwargs)
        kwargs = to_device(kwargs, model.device)
        for k, v in old_kwargs.items():
            if (k in {
                    'input_ids',
                    'attention_mask',
                    'labels',
                    'position_ids',
                    'output_hidden_states',
                    'logits_to_keep',
                    'max_length_q',
                    'max_length_k',
                    'cu_seq_lens_q',
                    'cu_seq_lens_k',
                    'mm_token_type_ids',
                    'use_cache',
            } and k not in kwargs):
                kwargs[k] = v
        if kwargs.get('inputs_embeds') is not None:
            kwargs.pop('input_ids', None)

        base_model = self.get_base_model(model)
        parameters = inspect.signature(base_model.forward).parameters
        if 'position_ids' not in parameters:
            kwargs.pop('position_ids', None)
        return args, kwargs

    @property
    def mode(self) -> Literal['transformers', 'vllm', 'lmdeploy', 'sglang', 'train', 'rlhf', 'kto']:
        """Render mode of the enclosing ``encode`` call (``EncodeIntent.render_mode``); read-only."""
        return _RENDER_MODE.get()

    def set_mode(self, mode: str) -> None:
        """Legacy sticky mode for callers that encode without a per-call ``intent``."""
        self._legacy_mode = mode

    @property
    def is_training(self):
        return self.mode not in {'transformers', 'vllm', 'lmdeploy', 'sglang'}

    @property
    def is_multimodal(self) -> bool:
        return bool(self.media_types)

    def data_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
        """Legacy HF collator, only for export tools driving a raw HF model; training batches through
        the InputProcessor."""
        if self.packing and isinstance(batch[0], list):
            batch = sum(batch, start=[])
        if self.task_type == 'causal_lm':
            if self.mode in {'transformers', 'train'}:
                res = self._data_collator(batch, padding_to=padding_to)
            elif self.mode == 'rlhf':
                res = self._rlhf_data_collator(batch, padding_to=padding_to)
            elif self.mode == 'kto':
                res = self._kto_data_collator(batch, padding_to=padding_to)
        elif self.task_type == 'prm':
            res = self._data_collator(batch, padding_to=padding_to)
        elif self.task_type == 'seq_cls':
            if self.mode == 'rlhf':
                res = self._rlhf_data_collator(batch, padding_to=padding_to)
            else:
                res = self._seq_cls_data_collator(batch, padding_to=padding_to)
        elif self.task_type == 'embedding':
            res = self._embedding_data_collator(batch, padding_to=padding_to)
        elif self.task_type in {'reranker', 'generative_reranker'}:
            res = self._reranker_data_collator(batch, padding_to=padding_to)
        elif self.task_type == 'decision':
            res = self._decision_data_collator(batch, padding_to=padding_to)
        else:
            raise ValueError(f'task_type: {self.task_type} is not supported.')
        if not self.remove_unused_columns:
            extra_kwargs = [b['_extra_kwargs'] for b in batch if b.get('_extra_kwargs') is not None]
            extra_kwargs = self._rows_to_batched(extra_kwargs)
            res.update({k: v for k, v in extra_kwargs.items() if k not in res})
        return res

    @staticmethod
    def _fetch_inputs_startswith(batch: List[Dict[str, Any]], prefix: str) -> List[Dict[str, Any]]:
        new_batch = []
        for inputs in batch:
            new_inputs = {}
            for k, v in inputs.items():
                if k.startswith(prefix):
                    new_inputs[k[len(prefix):]] = v
            new_batch.append(new_inputs)
        return new_batch

    @staticmethod
    def _rows_to_batched(rows: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
        keys = {key for row in rows for key in row}
        return {key: [row.get(key) for row in rows] for key in keys}

    @classmethod
    def fetch_inputs(cls, batch: List[Dict[str, Any]], keys: Optional[List[str]] = None) -> Dict[str, Any]:
        keys = keys or []
        rows = cls._rows_to_batched(batch)
        return {k: rows[k] for k in keys if any(value is not None for value in rows.get(k, []))}

    @staticmethod
    def gather_list(batch: List[Dict[str, Any]], attr_name: str) -> Optional[List[Any]]:
        # List[Tensor] ->  List[Tensor]
        res = []
        for b in batch:
            if b.get(attr_name) is not None:
                res += b.pop(attr_name)
        return res

    @staticmethod
    def concat_tensor(batch: List[Dict[str, Any]], attr_name: str, dim: int) -> Optional[torch.Tensor]:
        res = []
        for b in batch:
            if b.get(attr_name) is not None:
                res.append(torch.as_tensor(b.pop(attr_name)))
        return torch.concat(res, dim=dim) if res else None

    def _rlhf_data_collator(
        self,
        batch: List[Dict[str, Any]],
        *,
        chosen_prefix: str = 'chosen_',
        rejected_prefix: str = 'rejected_',
        padding_to: Optional[int] = None,
    ) -> Dict[str, Any]:
        new_batch = []
        for prefix in [chosen_prefix, rejected_prefix]:
            new_batch += self._fetch_inputs_startswith(batch, prefix)
        res = self._data_collator(new_batch, padding_to=padding_to)

        # reward modeling
        margin = [b['margin'] for b in batch if b.get('margin') is not None]
        if margin:
            res['margin'] = torch.tensor(margin, dtype=torch.float)

        return res

    def _kto_data_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
        new_batch = self._fetch_inputs_startswith(batch, 'chosen_')
        kl_batch = self._fetch_inputs_startswith(batch, 'rejected_')

        res = self._data_collator(new_batch, padding_to=padding_to)
        if any(kl_batch):
            kl_res = self._data_collator(kl_batch, padding_to=padding_to)
        else:
            kl_res = {}
        res = {
            **{
                f'completion_{k}': v
                for k, v in res.items()
            },
            **{
                f'KL_completion_{k}': v
                for k, v in kl_res.items()
            },
        }
        label = [b['label'] for b in batch if b.get('label') is not None]
        if label:
            res['label'] = label
        return res

    def _embedding_data_collator(self,
                                 batch: List[Dict[str, Any]],
                                 *,
                                 padding_to: Optional[int] = None) -> Dict[str, Any]:
        labels = []
        new_batch = []
        for b in batch:
            if 'input_ids' in b:
                new_batch += [b]
            else:
                keys = [key for key in b.keys() if 'negative' in key]
                max_neg = None  # number of negative samples
                for key in keys:
                    value_list = b[key]
                    suffix = key[len('negative_'):]
                    max_neg = len(value_list)
                    for i, value in enumerate(value_list):
                        b[f'negative{i}_{suffix}'] = value
                    b.pop(key)

                indexes = ['anchor_', 'positive_']
                if max_neg is not None:
                    for i in range(0, max_neg):
                        indexes.append(f'negative{i}_')
                for prefix in indexes:
                    new_batch += self._fetch_inputs_startswith([b], prefix)
            labels.extend(b.get('labels', []))
        res = self._data_collator(new_batch, padding_to=padding_to)
        if labels:
            res['labels'] = torch.tensor(labels, dtype=torch.float32)
        return res

    def _reranker_data_collator(self,
                                batch: List[Dict[str, Any]],
                                *,
                                padding_to: Optional[int] = None) -> Dict[str, Any]:
        if self.is_training:
            if not hasattr(self, 'random_state'):
                # TODO: Move to `__init__`; kept here to avoid cache invalidation caused by template hash changes.
                self.random_state = np.random.RandomState(42)
            max_positive_samples = int(os.environ.get('MAX_POSITIVE_SAMPLES', 1))
            max_negative_samples = int(os.environ.get('MAX_NEGATIVE_SAMPLES', 7))
            labels_list = []
            new_batch = []
            for b in batch:
                labels = b.pop('labels', None)
                positive_num = sum(labels)
                negative_num = len(labels) - positive_num
                max_positive = min(positive_num, max_positive_samples)
                max_negative = min(negative_num, max_negative_samples)
                for i in self.random_state.choice(positive_num, max_positive, replace=False):
                    new_batch.append(
                        {key: b[key][i]
                         for key in b.keys() if isinstance(b[key], list) and b[key][i] is not None})
                    labels_list.append(1)
                    for j in self.random_state.choice(negative_num, max_negative, replace=False):
                        new_batch.append({
                            key: b[key][j + positive_num]
                            for key in b.keys() if isinstance(b[key], list) and b[key][j + positive_num] is not None
                        })
                        labels_list.append(0)
            res = self._data_collator(new_batch, padding_to=padding_to)
            if labels_list:
                res['labels'] = torch.tensor(labels_list, dtype=torch.long)
        else:
            res = self._data_collator(batch, padding_to=padding_to)
        return res

    def _seq_cls_data_collator(self,
                               batch: List[Dict[str, Any]],
                               *,
                               padding_to: Optional[int] = None) -> Dict[str, Any]:
        labels = [b.pop('labels') for b in batch if b.get('labels') is not None]
        res = self._data_collator(batch, padding_to=padding_to)
        if labels:
            problem_type = self.config.problem_type
            if problem_type == 'regression':
                labels = torch.tensor(labels, dtype=torch.float32)
            elif problem_type == 'multi_label_classification':
                one_hot_labels = torch.zeros((len(labels), self.config.num_labels), dtype=torch.float32)
                for i, label in enumerate(labels):
                    one_hot_labels[i, label] = 1
                labels = one_hot_labels
            else:
                labels = torch.tensor(labels, dtype=torch.long)
            res['labels'] = labels
        return res

    def _assemble_decision_batch(
        self,
        metas: List[Optional[Dict[str, Any]]],
        targets: Optional[List[Any]],
        *,
        seq_lens: Optional[List[int]],
        left_padding: bool,
        packed_lengths: Optional[List[int]] = None,
        input_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, Any], Optional[torch.Tensor]]:
        """Build the shared ``decision_meta`` dict and ``[total_q, max_opt]`` labels tensor."""
        flat: Dict[str, Any] = {
            'record_index': [],
            'n_options': [],
            'kinds': [],
            'question_spans': [],
            'option_spans': [],
            'counts': [],
        }
        max_opt = 0
        for rec_i, meta in enumerate(metas):
            self._extract_extra_decision_meta(meta, rec_i, flat)
            if meta is None:
                continue
            n_options = [int(n) for n in (meta.get('n_options') or [])]
            nq = len(n_options)
            flat['counts'].append(nq)
            flat['record_index'].extend([rec_i] * nq)
            flat['n_options'].extend(n_options)
            flat['kinds'].extend(meta.get('kinds') or [])
            flat['question_spans'].extend(meta.get('question_spans') or [])
            flat['option_spans'].extend(meta.get('option_spans') or [])
            if nq:
                max_opt = max(max_opt, max(n_options))
        flat['max_opt'] = max_opt

        if packed_lengths is not None:
            lengths = [int(s) for s in packed_lengths]
            if len(lengths) != len(metas) or any(s <= 0 for s in lengths):
                raise ValueError(
                    f'Decision packed_lengths must contain {len(metas)} positive lengths, got {lengths!r}.')
            flat['packed_lengths'] = lengths
            flat['seq_lens'] = list(lengths)
            flat['left_padding'] = False
        else:
            flat['left_padding'] = bool(left_padding)
            flat['seq_lens'] = [int(s) for s in seq_lens] if seq_lens else None
        if self.decision_meta_needs_input_ids:
            # The head indexes option token ids into the PADDED row and applies pad_offset, so it
            # needs the collated batch ids, not the per-record pre-padding ones.
            flat['input_ids'] = input_ids

        labels = None
        if not all(t is None for t in (targets or [])) and max_opt > 0:
            rows: List[List[float]] = []
            for meta, target in zip(metas, targets):
                if meta is None:
                    continue
                # Unlabeled records keep their questions in decision_meta: emit all-zero rows
                # to hold the [total_q, max_opt] labels aligned.
                for q in target if target is not None else [None] * len(meta.get('n_options') or []):
                    row = [0.0] * max_opt
                    if q is not None:
                        n = min(len(q), max_opt)
                        row[:n] = [float(x) for x in q[:n]]
                    rows.append(row)
            if rows:
                labels = torch.tensor(rows, dtype=torch.float32)
        return flat, labels

    def _decision_data_collator(self,
                                batch: List[Dict[str, Any]],
                                *,
                                padding_to: Optional[int] = None) -> Dict[str, Any]:
        """Legacy HF-side collator for the decision task type (export tools / raw HF batches).

        The dev training path batches the same flattening through the family's media hooks;
        this keeps the pre-dev contract for callers handing plain rows to ``data_collator``.
        """
        record_metas = [b.pop('decision_meta', None) for b in batch]
        record_targets = [b.pop('target_probs', None) for b in batch]
        packed_lengths = None
        if self.padding_free:
            if self.support_padding_free is False:
                raise NotImplementedError(
                    f'{type(self).__name__} does not support packing / padding_free (support_padding_free=False).')
            if not batch:
                raise ValueError('Decision packing / padding_free requires a non-empty batch.')
            for b in batch:
                for key in ('input_ids', 'labels', 'loss_scale', 'position_ids', 'token_type_ids'):
                    value = b.get(key)
                    if torch.is_tensor(value) and value.ndim == 2 and value.shape[0] == 1:
                        b[key] = value[0]
                normalize_token_fields(b)
            packed_lengths = [len(b['input_ids']) for b in batch]
            padding_side = self.padding_side if self.is_training else 'left'
            if padding_to is not None and padding_to > sum(packed_lengths) and padding_side != 'right':
                raise ValueError(f'Decision padding_free with padding_to={padding_to} requires right padding, got '
                                 f'padding_side={padding_side!r}.')
            for b, seq_len in zip(batch, packed_lengths):
                b.setdefault('length', seq_len)
        res = self._data_collator(batch, padding_to=padding_to)

        if self.padding_free:
            input_ids = res.get('input_ids')
            if isinstance(input_ids, torch.Tensor) and sum(packed_lengths) > int(input_ids.shape[-1]):
                raise ValueError(f'Decision sum(packed_lengths)={sum(packed_lengths)} exceeds collated input_ids '
                                 f'length {int(input_ids.shape[-1])}.')
            flat, labels = self._assemble_decision_batch(
                record_metas,
                record_targets,
                seq_lens=packed_lengths,
                left_padding=False,
                packed_lengths=packed_lengths,
            )
        else:
            padding_side = self.padding_side if self.is_training else 'left'
            attention_mask = res.get('attention_mask')
            seq_lens = attention_mask.sum(dim=-1).tolist() if isinstance(attention_mask, torch.Tensor) else None
            flat, labels = self._assemble_decision_batch(
                record_metas,
                record_targets,
                seq_lens=seq_lens,
                left_padding=(padding_side == 'left'),
            )
        res['decision_meta'] = flat
        if labels is not None:
            res['labels'] = labels

        return res

    #: Families whose head reads option token ids declare this so the collator supplies the
    #: padded batch input_ids in decision_meta.
    decision_meta_needs_input_ids: bool = False

    def _extract_extra_decision_meta(self, meta: Optional[Dict[str, Any]], rec_i: int, flat: Dict[str, Any]) -> None:
        """Hook for template-specific decision meta fields; base is a no-op, subclasses flatten
        model-specific fields (e.g. ``option_markers``) into ``flat``."""
        return

    def _data_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
        """Pad a batch; ``padding_to`` fixes the length, else pad to the longest."""
        assert self.tokenizer.pad_token_id is not None
        padding_side = self.padding_side if self.is_training else 'left'
        padding_right = padding_side == 'right'
        real_seq_lens = [len(b['input_ids']) for b in batch] if self.use_megatron else None
        self._handle_megatron_cp(batch)
        if self.padding_free:
            batch[:] = [self.packing_row(batch)]
            assert 'position_ids' in batch[0], f'batch[0]: {batch[0]}'
        elif self.use_megatron or self.sequence_parallel_size > 1:
            assert padding_side == 'right', (
                f'padding_side must be "right" when use_megatron or sequence_parallel_size > 1, got {padding_side!r}.')
            for encoded in batch:
                val = encoded['input_ids'] if encoded.get('labels') is None else encoded['labels']
                encoded['position_ids'] = list(range(len(val)))

        res = {}
        gather_keys = ['labels', 'loss_scale', 'position_ids', 'token_type_ids', 'mm_token_type_ids']
        if self.padding_free:
            assert len(batch) == 1, f'batch: {batch}'
            for k in ['input_ids', 'channel'] + gather_keys:
                v = batch[0].get(k)
                if v is not None:
                    res[k] = v if k == 'channel' else [v]
        else:
            inputs_embeds = [b['inputs_embeds'] for b in batch if b.get('inputs_embeds') is not None]
            input_ids = [b['input_ids'] for b in batch if b.get('input_ids') is not None]
            channel = [b.get('channel') for b in batch]

            if inputs_embeds:
                res['inputs_embeds'] = inputs_embeds
            if input_ids:
                res['input_ids'] = input_ids
            if any(channel):
                res['channel'] = channel

            for key in gather_keys:
                val = [b[key] for b in batch if b.get(key) is not None]
                if val:
                    res[key] = val

        pad_keys = [
            'input_ids',
            'inputs_embeds',
            'attention_mask',
            'attention_mask_2d',
        ] + gather_keys
        pad_values = [self.tokenizer.pad_token_id, 0.0, 0, 0] + [-100, 0.0, 0, 0, 0]
        # Convert to tensor and remove unnecessary dimensions.
        seq_lens = None
        for key in pad_keys:
            if key not in res:
                continue
            for i, val in enumerate(res[key]):
                if isinstance(val, (list, tuple)):
                    val = torch.tensor(val)
                elif key == 'inputs_embeds' and val.ndim == 3 or key != 'inputs_embeds' and val.ndim == 2:
                    val = val[0]
                res[key][i] = val
            if not seq_lens:
                seq_lens = [seq.shape[0] for seq in res[key]]
        if not self.padding_free and seq_lens and ('input_ids' in res or 'inputs_embeds' in res):
            attention_mask_key = 'attention_mask_2d' if self.use_megatron else 'attention_mask'
            res[attention_mask_key] = [torch.ones(seq_len, dtype=torch.int64) for seq_len in seq_lens]
            if self.is_training and self.padding_side == 'left':
                res['position_ids'] = [torch.arange(seq_len, dtype=torch.int64) for seq_len in seq_lens]

        if self.use_megatron:
            if padding_to is not None:
                padding_to = math.ceil(max(seq_lens) / padding_to) * padding_to
            if self.padding_free:
                cp_size = self.sequence_parallel_size
                if cp_size > 1:
                    padding_len = padding_to - seq_lens[0]
                    position_ids = res['position_ids'][0]
                    extended_position_ids = torch.arange(cp_size * 2).repeat(padding_len // (cp_size * 2))
                    if position_ids.ndim == 3:  # compat mrope
                        extended_position_ids = extended_position_ids[None,
                                                                      None, :].expand(position_ids.shape[0], 1, -1)
                    res['position_ids'] = [torch.concat([position_ids, extended_position_ids], dim=-1)]
            else:
                seq_len = max(seq_lens) if padding_to is None else padding_to
                res['attention_mask'] = torch.tril(torch.ones(
                    (len(seq_lens), seq_len, seq_len), dtype=torch.bool)).view(len(seq_lens), 1, seq_len, seq_len)
                assert res['attention_mask'].dtype is torch.bool, f"attention_mask.dtype: {res['attention_mask'].dtype}"
                for i, seq_len in enumerate(real_seq_lens):
                    res['attention_mask'][i, :, :, seq_len:] = 0
                res['attention_mask'] = ~res['attention_mask']

        for key, pad_value in zip(pad_keys, pad_values):
            if key not in res:
                continue
            if self.use_megatron and not self.padding_free and key == 'attention_mask':
                continue
            if padding_to is not None and not (self.padding_free and key == 'position_ids'
                                               and self.sequence_parallel_size > 1):
                padding_len = padding_to - seq_lens[0]
                if padding_len > 0:
                    res[key][0] = F.pad(res[key][0], (0, padding_len) if padding_right else (padding_len, 0),
                                        'constant', pad_value)
            if key == 'position_ids' and res[key][0].ndim == 3:
                res[key] = self._pad_3d_position_ids(res[key], pad_value)
            else:
                res[key] = self._pad_sequence(res[key], pad_value)

        # multimodal
        res.update(self._data_collator_mm_data(batch))
        if self.use_megatron:
            res['seq_lens'] = real_seq_lens  # CP locates the last token.
        return res

    def _pad_3d_position_ids(self,
                             position_ids: List[torch.Tensor],
                             padding_value: float = 0.0,
                             batch_dim: int = 1) -> torch.Tensor:
        padding_side = self.padding_side if self.is_training else 'left'
        padding_right = padding_side == 'right'
        # position_ids padding: batch_dim 0 stacks [1, 4, L] -> [B, 4, max_L];
        # batch_dim 1 stacks [axes, 1, L] -> [axes, B, max_L].
        max_len = max(pos.shape[-1] for pos in position_ids)

        padded_position_ids = []
        for pos in position_ids:
            current_len = pos.shape[-1]
            pad_len = max_len - current_len

            if pad_len > 0:
                pad_shape = (pos.shape[0], pos.shape[1], pad_len)
                padding = pos.new_full(pad_shape, padding_value)

                if padding_right:
                    padded_pos = torch.cat([pos, padding], dim=-1)
                else:
                    padded_pos = torch.cat([padding, pos], dim=-1)
            else:
                padded_pos = pos

            padded_position_ids.append(padded_pos)

        result = torch.cat(padded_position_ids, dim=batch_dim)

        return result

    def create_mm_token_type_ids(self, input_ids: List[int], mm_mask: Optional[List[bool]] = None) -> torch.Tensor:
        processor = self.processor
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids)
        if mm_mask is None:
            mm_mask = True
        elif not isinstance(mm_mask, torch.Tensor):
            mm_mask = torch.tensor(mm_mask, dtype=torch.bool)
        mm_token_type_ids = torch.zeros_like(input_ids)
        for key, mm_token_id in zip(['image', 'video', 'audio'], [1, 2, 3]):
            media_token_id = getattr(processor, f'{key}_token_id', None)
            if media_token_id is None:
                continue
            mm_token_type_ids[(input_ids == media_token_id) & mm_mask] = mm_token_id
        return mm_token_type_ids

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Encoded media from HTTP arrives as nested lists.
        res = {}
        for key in ('pixel_values', 'image_sizes', 'pixel_values_videos'):
            if key == 'image_sizes' and 'pixel_values' not in res:
                continue
            values = [torch.as_tensor(row[key]) for row in batch if row.get(key) is not None]
            if values:
                res[key] = torch.concat(values)

        for media_type in ['image', 'video']:
            grid_thw = self.concat_tensor(batch, f'{media_type}_grid_thw', 0)
            if grid_thw is not None:
                res[f'{media_type}_grid_thw'] = grid_thw
        return res

    def print_inputs(self, inputs: Dict[str, Any]) -> None:
        # Base keys to check
        tokenizer_kwargs = inputs.pop('tokenizer_kwargs', None) or {}
        base_keys = [
            'input',
            'labels',
            'generate',
            'chosen_input',
            'chosen_labels',
            'rejected_input',
            'rejected_labels',
        ]

        # For reranker/embedding modes, also check prefixed keys
        if self.task_type in {'reranker', 'generative_reranker', 'embedding'}:
            prefixes = []
            if self.task_type in {'reranker', 'generative_reranker'}:
                prefixes = ['positive_', 'negative_']
            elif self.task_type == 'embedding':
                prefixes = ['anchor_', 'positive_', 'negative_']

            # Add prefixed keys for reranker/embedding modes
            extended_keys = base_keys.copy()
            for prefix in prefixes:
                for base_key in ['input', 'labels']:
                    extended_keys.append(f'{prefix}{base_key}')

            # Also check for numbered negative keys (negative0_, negative1_, etc.)
            input_keys = list(inputs.keys())
            for key in input_keys:
                if any(key.startswith(f'{prefix}') for prefix in prefixes):
                    # Extract the base key after removing prefix
                    for prefix in prefixes:
                        if key.startswith(prefix):
                            base_key = key[len(prefix):]
                            if base_key in ['input_ids', 'labels'] or base_key.rstrip('0123456789_') in [
                                    'input',
                                    'labels',
                            ]:
                                extended_keys.append(key.replace('_ids', ''))
                            break

            keys_to_check = list(set(extended_keys))
        else:
            keys_to_check = base_keys

        for key in keys_to_check:
            # Skip labels completely for certain modes
            if key.endswith('labels') and self.task_type in {'reranker', 'generative_reranker'}:
                continue

            val = inputs.get(key)  # fix val is a tensor
            if val is None:
                val = inputs.get(f'{key}_ids')
            if val is not None:
                key_upper = key.upper()
                logger.info(f'[{key_upper}_IDS] {val}')
                if key.endswith('labels') and self.task_type in {'seq_cls', 'embedding'}:
                    continue
                if isinstance(val, (list, tuple, torch.Tensor)):
                    # Handle nested lists (e.g., for reranker negative samples)
                    if isinstance(val, (list, tuple)) and len(val) > 0 and isinstance(val[0], (list, tuple)):
                        val_str = [self.safe_decode(sub_val, **tokenizer_kwargs) for sub_val in val]
                    else:
                        val_str = self.safe_decode(val, **tokenizer_kwargs)
                    logger.info(f'[{key_upper}] {val_str}')
        if inputs.get('loss_scale') is not None:
            val = inputs['loss_scale']
            logger.info(f'[LOSS_SCALE] {val}')

    async def prepare_lmdeploy_pytorch_inputs(self, inputs) -> None:
        images = inputs.pop('images', None) or []
        if len(images) == 0:
            return
        input_ids = inputs['input_ids']
        idx_list = findall(input_ids, -100)
        assert len(idx_list) == len(images), f'len(idx_list): {len(idx_list)}, len(images): {len(images)}'
        idx_list.insert(0, -1)
        new_input_ids = []
        for i in range(len(idx_list) - 1):
            new_input_ids += input_ids[idx_list[i] + 1:idx_list[i + 1]]
            images[i]['offset'] = len(new_input_ids)
            new_input_ids += [images[i]['image_token_id']] * images[i]['image_tokens']
        new_input_ids += input_ids[idx_list[-1] + 1:]
        inputs['input_ids'] = new_input_ids
        inputs['multimodal'] = images

    async def prepare_lmdeploy_turbomind_inputs(self, inputs: Dict[str, Any]) -> None:
        images = inputs.pop('images', None) or []
        if len(images) == 0:
            return
        from lmdeploy.vl.constants import IMAGE_DUMMY_TOKEN_INDEX

        input_ids = inputs['input_ids']
        idx_list = findall(input_ids, -100)
        assert len(idx_list) == len(images), f'len(idx_list): {len(idx_list)}, len(images): {len(images)}'
        idx_list.insert(0, -1)
        new_input_ids = []
        ranges = []
        for i in range(len(idx_list) - 1):
            _range = []
            new_input_ids += input_ids[idx_list[i] + 1:idx_list[i + 1]]
            _range.append(len(new_input_ids))
            new_input_ids += [IMAGE_DUMMY_TOKEN_INDEX] * images[i].shape[0]
            _range.append(len(new_input_ids))
            ranges.append(_range)
        new_input_ids += input_ids[idx_list[-1] + 1:]
        inputs['input_embeddings'] = [image.to('cpu') for image in images]
        inputs['input_embedding_ranges'] = ranges
        inputs['input_ids'] = new_input_ids

    def _pad_sequence(self, sequences: List[torch.Tensor], padding_value: float = 0.0) -> torch.Tensor:
        """Pad sequences on the configured side to the longest (or return stacked tensors)."""
        padding_side = self.padding_side if self.is_training else 'left'
        padding_right = padding_side == 'right'
        if padding_right:
            return pad_sequence(sequences, batch_first=True, padding_value=padding_value)

        max_len = max([s.shape[0] for s in sequences])

        padded_sequences = []
        for seq in sequences:
            pad_length = max_len - seq.shape[0]
            pad_tuple = [0] * ((seq.dim() - 1) * 2) + [pad_length, 0]
            padded_seq = F.pad(seq, tuple(pad_tuple), 'constant', padding_value)
            padded_sequences.append(padded_seq)

        return torch.stack(padded_sequences)

    def safe_decode(self, input_ids: List[int], **kwargs) -> str:
        if isinstance(self, Template):
            tokenizer = self.tokenizer
            placeholder_tokens = self.placeholder_tokens
        else:
            tokenizer = self
            placeholder_tokens = []

        def _is_special(token: int) -> bool:
            if isinstance(token, float) or token < 0:
                return True
            return token in placeholder_tokens

        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        if len(input_ids) == 0:
            return ''
        result_str = ''
        for i in range(len(input_ids)):
            if i == 0:
                if _is_special(input_ids[i]):
                    s = 0
                else:
                    e = 0
                continue
            if _is_special(input_ids[i]) and not _is_special(input_ids[i - 1]):
                s = i
                result_str += tokenizer.decode(input_ids[e:s], **kwargs)
            if not _is_special(input_ids[i]) and _is_special(input_ids[i - 1]):
                e = i
                result_str += f'[{input_ids[i - 1]} * {e - s}]'
        if _is_special(input_ids[i]):
            result_str += f'[{input_ids[i]} * {len(input_ids) - s}]'
        else:
            result_str += tokenizer.decode(input_ids[e:], **kwargs)
        return result_str

    @staticmethod
    @contextmanager
    def _patch_flash_attention_forward(modeling_module, position_ids, use_new_func: bool = False):
        _origin_flash_attention_forward = modeling_module._flash_attention_forward

        def _flash_attention_forward(*args, **kwargs):
            if use_new_func:
                from transformers.modeling_flash_attention_utils import \
                    _flash_attention_forward as flash_attention_forward

                if args and isinstance(args[0], nn.Module):
                    args = args[1:]
                if 'is_causal' not in kwargs:
                    kwargs['is_causal'] = True
            else:
                flash_attention_forward = _origin_flash_attention_forward
            kwargs['position_ids'] = position_ids
            if args and isinstance(args[0], torch.Tensor):
                kwargs['position_ids'] = kwargs['position_ids'].to(args[0].device)
            return flash_attention_forward(*args, **kwargs)

        modeling_module._flash_attention_forward = _flash_attention_forward
        try:
            yield
        finally:
            modeling_module._flash_attention_forward = _origin_flash_attention_forward

    @staticmethod
    def _get_inputs_embeds_hf(inputs_embeds, inputs, visual, processor, config):
        input_ids = inputs['input_ids']
        pixel_values = inputs.get('pixel_values')
        pixel_values_videos = inputs.get('pixel_values_videos')
        image_grid_thw = inputs.get('image_grid_thw')
        video_grid_thw = inputs.get('video_grid_thw')
        dtype = visual.dtype
        if pixel_values is None and pixel_values_videos is None:  # plain-text
            images = [Image.new('RGB', (32, 32), (0, 0, 0))]
            media_inputs = processor.image_processor(images=images, return_tensors='pt')
            media_inputs = to_device(media_inputs, input_ids.device)
            pixel_values = media_inputs['pixel_values'].type(dtype)
            image_embeds = visual(pixel_values, grid_thw=media_inputs['image_grid_thw'])
            if hasattr(image_embeds, 'pooler_output'):
                image_embeds = image_embeds.pooler_output
            inputs_embeds = inputs_embeds + image_embeds.mean().to(device=inputs_embeds.device) * 0.0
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
            mixed_embeds = visual(pixel_values_mixed, grid_thw=grid_thw)
            if hasattr(mixed_embeds, 'pooler_output'):
                mixed_embeds = mixed_embeds.pooler_output

            # Scan token IDs only. Text and visual rows occupy disjoint slots.
            input_ids = input_ids.expand(inputs_embeds.shape[:-1]).reshape(-1).to(inputs_embeds.device)
            hidden_size = inputs_embeds.shape[-1]
            mixed_embeds = mixed_embeds.reshape(-1, hidden_size).to(inputs_embeds)
            num_tokens = input_ids.numel()
            num_slots = num_tokens + mixed_embeds.shape[0]
            positions = torch.arange(num_tokens, device=input_ids.device)
            slots = positions.clone()
            image_rows = video_rows = torch.arange(num_tokens, num_slots, device=input_ids.device)
            if pixel_values is not None and pixel_values_videos is not None:
                merge_length = processor.image_processor.merge_size**2
                image_tokens = (image_grid_thw.prod(dim=-1) // merge_length).sum().to(input_ids.device)
                # Keep the split on device and prevent excess image placeholders from consuming video rows.
                video_rows = image_rows + image_tokens
                image_rows = image_rows.masked_fill(image_rows >= num_tokens + image_tokens, num_slots)
            if pixel_values is not None:
                slots.masked_scatter_(input_ids == config.image_token_id, image_rows)
            if pixel_values_videos is not None:
                slots.masked_scatter_(input_ids == config.video_token_id, video_rows)

            # Invert the map. Unused features after truncation target a discarded row with zero gradient.
            destinations = positions.new_full((num_slots, ), num_tokens)
            destinations.scatter_(0, slots, positions)
            output = torch.cat((inputs_embeds.reshape(-1, hidden_size), inputs_embeds.new_empty((1, hidden_size))))
            output.index_copy_(0, destinations[num_tokens:], mixed_embeds)
            inputs_embeds = output[:-1].view_as(inputs_embeds)
        return inputs_embeds

    @staticmethod
    def _concat_text_position_ids(position_ids):
        seq_len = position_ids.shape[-1]
        text_position_ids = torch.arange(seq_len, device=position_ids.device).expand(1, *position_ids.shape[1:])
        return torch.concat([text_position_ids, position_ids], dim=0)
