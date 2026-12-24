# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import math
import numpy as np
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from PIL import Image, ImageOps
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from twinkle.template.contract import unshift_values
from typing import Any, Dict, List, Literal, Optional

from ..base import Template
from ..constant import LLMTemplateType, MLLMTemplateType, TemplateCapability
from ..inputs import StdTemplateInputs
from ..register import TemplateMeta, register_template
from ..runtime import get_env_args, get_logger
from ..utils import V41_SENTINEL_BY_TOKEN, V41_TOKEN_SENTINELS, Context, Prompt, ResponseTokens, findall

logger = get_logger()


@dataclass
class DeepseekTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: [['bos_token_id']])
    prompt: Prompt = field(default_factory=lambda: ['User: {{QUERY}}\n\n'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['Assistant:'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: [['eos_token_id']])
    suffix: Prompt = field(default_factory=lambda: [['eos_token_id']])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: [['bos_token_id'], '{{SYSTEM}}\n\n'])


register_template(DeepseekTemplateMeta(LLMTemplateType.deepseek, ))

register_template(
    TemplateMeta(
        LLMTemplateType.deepseek_coder,
        prefix=['{{SYSTEM}}'],
        prompt=['### Instruction:\n{{QUERY}}\n### Response:\n'],
        chat_sep=['\n<|EOT|>\n'],
        suffix=['\n<|EOT|>'],
        stop_words=['<|EOT|>'],
        default_system=('You are an AI programming assistant, utilizing the Deepseek Coder model, '
                        'developed by Deepseek Company, and you only answer questions related to computer science. '
                        'For politically sensitive questions, security and privacy issues, '
                        'and other non-computer science questions, you will refuse to answer\n'),
    ))


class DeepseekVLTemplate(Template):
    image_placeholder = ['<image_placeholder>']
    skip_prompt = False
    use_model = True
    placeholder_tokens = ['<image_placeholder>']

    image_token_num_per_image: int = 576

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        is_janus = getattr(self, 'is_janus', False)

        encoded = super()._encode(inputs)
        images = inputs.images
        processor = self.processor
        input_ids, labels = encoded['input_ids'], encoded['labels']

        if not inputs.generate_mode:  # understanding task
            idx_list = findall(input_ids, processor.image_id)  # '<image_placeholder>'
            new_input_ids, new_labels = [], []
            lo = 0
            for hi in idx_list:
                new_input_ids += input_ids[lo:hi]
                if labels is not None:
                    new_labels += labels[lo:hi]
                image_tokens = [processor.image_id] * processor.num_image_tokens
                if is_janus:
                    image_tokens = [processor.image_start_id] + image_tokens + [processor.image_end_id]
                new_input_ids += image_tokens
                new_labels += [-100] * len(image_tokens)
                lo = hi + 1
            new_input_ids += input_ids[lo:]
            if labels is not None:
                new_labels += labels[lo:]
            else:
                new_labels = None
            if is_janus:
                from janus.models.processing_vlm import VLChatProcessorOutput
            else:
                from deepseek_vl.models.processing_vlm import VLChatProcessorOutput

            images_outputs = processor.image_processor(images, return_tensors='pt')
            output = VLChatProcessorOutput(
                sft_format=None,
                input_ids=torch.tensor(new_input_ids),
                pixel_values=images_outputs.pixel_values,
                num_image_tokens=torch.tensor([processor.num_image_tokens] * len(idx_list)),
            )
            encoded = {'output': output, 'input_ids': new_input_ids, 'labels': new_labels}
            return encoded

        else:  # image generation task
            if self.is_training:
                raise NotImplementedError('Only support the inference of generation of Janus series models.')
            sft_format = self.tokenizer.decode(input_ids)
            prompt = sft_format + processor.image_start_tag
            input_ids = processor.tokenizer.encode(prompt)
            input_ids = torch.LongTensor(input_ids)

            encoded = {'input_ids': input_ids, 'labels': labels, 'generate_mode': inputs.generate_mode}
            return encoded

    def _post_encode(self, model: nn.Module, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not inputs.get('generate_mode'):
            inputs['pixel_values'] = inputs['pixel_values'].to(dtype=self.model_info.torch_dtype)
            inputs_embeds = model.prepare_inputs_embeds(**inputs)
            return {'inputs_embeds': inputs_embeds}
        else:
            return inputs

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        modes = [bool(row.pop('generate_mode', False)) for row in batch]
        if any(modes) and not all(modes):
            raise NotImplementedError('Do not support understanding and image generation tasks in one batch.')
        if all(modes):
            res['generate_mode'] = True
            return res
        output = [row.pop('output') for row in batch if row.get('output') is not None]
        if output:
            res.update(dict(self.processor.batchify(output)))
        return res

    def generate(self, model, *args, **kwargs):
        self.require_capabilities(TemplateCapability.HF_GENERATE)

    def decode_generate_ids(self, generate_ids: List[int], **kwargs) -> Any:
        if 'template_inputs' not in kwargs or not kwargs['template_inputs'].generate_mode:
            return super().decode_generate_ids(generate_ids, **kwargs)
        else:
            img_size = get_env_args('img_size', int, 384)
            patch_size = 16

            num_to_decode = 1  # for now, generate_ids is a 1D list

            generate_ids = torch.tensor(generate_ids).unsqueeze(0)  # [num_to_decode=1, self.image_token_num_per_image]

            dec = self.model.gen_vision_model.decode_code(
                generate_ids.to(dtype=torch.int),
                shape=[num_to_decode, 8, img_size // patch_size, img_size // patch_size],
            )
            dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)  # [num_to_decode, H, W, ch=3]

            dec = np.clip((dec + 1) / 2 * 255, 0, 255)

            visual_img = np.zeros((num_to_decode, img_size, img_size, 3), dtype=np.uint8)
            visual_img[:, :, :] = dec

            img_list = []
            for i in range(num_to_decode):
                cur_img = Image.fromarray(visual_img[i])
                img_list.append({'type': 'image', 'image': cur_img})
            return img_list


@dataclass
class DeepseekVLTemplateMeta(DeepseekTemplateMeta):
    default_system: Optional[str] = ('You are a helpful language and vision assistant. '
                                     'You are able to understand the visual content that the user provides, '
                                     'and assist the user with a variety of tasks using natural language.')


register_template(DeepseekVLTemplateMeta(
    MLLMTemplateType.deepseek_vl,
    template_cls=DeepseekVLTemplate,
))


class DeepseekJanus(DeepseekVLTemplate):
    is_janus = True
    unsupported_capabilities = frozenset({TemplateCapability.HF_GENERATE})
    image_placeholder = ['<image_placeholder>\n']


register_template(DeepseekVLTemplateMeta(MLLMTemplateType.deepseek_janus, template_cls=DeepseekJanus))


class DeepseekOCR(Template):
    version = 'v1'
    image_placeholder = ['<image>\n']
    support_padding_free = False

    def init_env_args(self):
        # Load dynamic modules lazily in _preprocess_image to avoid transformers version
        # compatibility issues for the vllm backend.
        super().init_env_args()
        self._BasicImageTransform = None
        self._dynamic_preprocess = None
        self.crop_mode = get_env_args('crop_mode', bool, True)
        self.base_size = get_env_args('base_size', int, 1024)
        # image_size will be set after detecting version (v1: 640, v2: 768)
        self._image_size_override = get_env_args('image_size', int, None)

    @property
    def image_size(self):
        if self._image_size_override is not None:
            return self._image_size_override
        return 768 if self.version == 'v2' else 640

    @property
    def crop_threshold(self):
        # v1: 640, v2: 768
        return 768 if self.version == 'v2' else 640

    def _load_dynamic_modules(self):
        """Lazily load dynamic modules from model repository."""
        if self._BasicImageTransform is None:
            model_dir = self.model_info.model_dir
            model_type_name = 'deepseekocr2' if self.version == 'v2' else 'deepseekocr'
            self._BasicImageTransform = get_class_from_dynamic_module(f'modeling_{model_type_name}.BasicImageTransform',
                                                                      model_dir)
            self._dynamic_preprocess = get_class_from_dynamic_module(f'modeling_{model_type_name}.dynamic_preprocess',
                                                                     model_dir)

    @property
    def BasicImageTransform(self):
        self._load_dynamic_modules()
        return self._BasicImageTransform

    @property
    def dynamic_preprocess(self):
        self._load_dynamic_modules()
        return self._dynamic_preprocess

    def _preprocess_image(self, images, image_token_id):  # noqa: C901
        # Borrowed from the DeepSeek-OCR / DeepSeek-OCR-2 model repos'
        # modeling_deepseekocr.py / modeling_deepseekocr2.py on ModelScope.
        crop_mode = self.crop_mode
        patch_size = 16
        downsample_ratio = 4
        valid_img_tokens = 0
        w, h = images[0].size
        ratio = 1 - ((max(w, h) - min(w, h)) / (max(w, h)))
        crop_threshold = self.crop_threshold
        image_size = self.image_size

        image_transform = self.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
        images_list, images_crop_list = [], []
        tokenized_str = []
        images_spatial_crop = []
        for image in images:
            if crop_mode:
                if image.size[0] <= crop_threshold and image.size[1] <= crop_threshold:
                    crop_ratio = [1, 1]
                else:
                    if crop_mode:
                        images_crop_raw, crop_ratio = self.dynamic_preprocess(image)
                    else:
                        crop_ratio = [1, 1]
                """process the global view"""
                global_view = ImageOps.pad(
                    image, (self.base_size, self.base_size), color=tuple(int(x * 255) for x in image_transform.mean))

                if self.base_size == 1024:
                    valid_img_tokens += int(256 * ratio)
                elif self.base_size == 1280:
                    valid_img_tokens += int(400 * ratio)

                images_list.append(image_transform(global_view).to(torch.bfloat16))
                width_crop_num, height_crop_num = crop_ratio

                images_spatial_crop.append([width_crop_num, height_crop_num])

                if width_crop_num > 1 or height_crop_num > 1:
                    """process the local views"""
                    for i in range(len(images_crop_raw)):
                        images_crop_list.append(image_transform(images_crop_raw[i]).to(torch.bfloat16))

                if image_size == 640:
                    valid_img_tokens += len(images_crop_list) * 100
                elif image_size == 768:
                    valid_img_tokens += len(images_crop_list) * 144

                num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
                num_queries_base = math.ceil((self.base_size // patch_size) / downsample_ratio)
                """add image tokens"""
                # v1: adds newline token after each row, v2: no newline tokens in rows
                if self.version == 'v2':
                    tokenized_image = ([image_token_id] * num_queries_base) * num_queries_base
                    tokenized_image += [image_token_id]
                    if width_crop_num > 1 or height_crop_num > 1:
                        tokenized_image += ([image_token_id] * (num_queries * width_crop_num)) * (
                            num_queries * height_crop_num)
                else:
                    tokenized_image = ([image_token_id] * num_queries_base + [image_token_id]) * num_queries_base
                    tokenized_image += [image_token_id]
                    if width_crop_num > 1 or height_crop_num > 1:
                        tokenized_image += ([image_token_id] * (num_queries * width_crop_num) + [image_token_id]) * (
                            num_queries * height_crop_num)
                tokenized_str.append(tokenized_image)
            else:
                """process the global view"""
                if image_size <= crop_threshold:
                    image = image.resize((image_size, image_size))
                global_view = ImageOps.pad(
                    image, (image_size, image_size), color=tuple(int(x * 255) for x in image_transform.mean))
                images_list.append(image_transform(global_view).to(torch.bfloat16))

                if self.base_size == 1024:
                    valid_img_tokens += int(256 * ratio)
                elif self.base_size == 1280:
                    valid_img_tokens += int(400 * ratio)
                elif self.base_size == 640:
                    valid_img_tokens += int(100 * 1)
                elif self.base_size == 512:
                    valid_img_tokens += int(64 * 1)
                elif self.base_size == 768:
                    valid_img_tokens += int(144 * 1)

                width_crop_num, height_crop_num = 1, 1

                images_spatial_crop.append([width_crop_num, height_crop_num])
                """add image tokens"""
                num_queries = math.ceil((image_size // patch_size) / downsample_ratio)

                # v1: adds newline token after each row, v2: no newline tokens in rows
                if self.version == 'v2':
                    tokenized_image = ([image_token_id] * num_queries) * num_queries
                    tokenized_image += [image_token_id]
                else:
                    tokenized_image = ([image_token_id] * num_queries + [image_token_id]) * num_queries
                    tokenized_image += [image_token_id]
                tokenized_str.append(tokenized_image)
        if len(images_list) == 0:
            images_ori = torch.zeros((1, 3, self.image_size, self.image_size))
            images_spatial_crop = torch.zeros((1, 2), dtype=torch.long)
            images_crop = torch.zeros((1, 3, self.base_size, self.base_size))

        else:
            images_ori = torch.stack(images_list, dim=0)
            images_spatial_crop = torch.tensor(images_spatial_crop, dtype=torch.long)
            if images_crop_list:
                images_crop = torch.stack(images_crop_list, dim=0)
            else:
                images_crop = torch.zeros((1, 3, self.base_size, self.base_size))
        return tokenized_str, images_ori, images_crop, images_spatial_crop

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        image_token = self._tokenize('<image>')
        idx_list = findall(input_ids, image_token)
        if idx_list:
            tokenized_str, images_ori, images_crop, images_spatial_crop = self._preprocess_image(
                inputs.images, image_token[0])
            input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                lambda i: tokenized_str[i])
            encoded['input_ids'] = input_ids
            encoded['labels'] = labels
            encoded['loss_scale'] = loss_scale
            encoded['pixel_values'] = [(images_crop, images_ori)]
            encoded['images_seq_mask'] = (torch.tensor(input_ids) == image_token[0])[None]
            encoded['images_spatial_crop'] = images_spatial_crop
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = self.gather_list(batch, 'pixel_values')
        res = super()._data_collator_mm_data(batch)
        if images:
            # ``images`` is a raw-media Trajectory field that twinkle's processor strips as metadata, so carry the
            # OCR payload under a non-reserved key; _post_encode maps it back to the model's ``images`` argument.
            res['ocr_images'] = images
        images_seq_mask = [x['images_seq_mask'] for x in batch if x.get('images_seq_mask') is not None]
        images_spatial_crop = self.concat_tensor(batch, 'images_spatial_crop', 0)
        padding_side = self.padding_side if self.is_training else 'left'
        if images_seq_mask:
            max_len = max([x.shape[1] for x in images_seq_mask])
            res['images_seq_mask'] = torch.concat([
                F.pad(x, (0, max_len - x.shape[1]) if padding_side == 'right' else (max_len - x.shape[1], 0))
                for x in images_seq_mask
            ])
        if images_spatial_crop is not None:
            res['images_spatial_crop'] = images_spatial_crop
        return res

    def _post_encode(self, model: nn.Module, inputs: Dict[str, Any]) -> Dict[str, Any]:
        ocr_images = inputs.pop('ocr_images', None)
        if ocr_images is not None:
            device = model.device
            inputs['images'] = [[t.to(device) for t in pair] for pair in ocr_images]
        return inputs


register_template(
    TemplateMeta(
        MLLMTemplateType.deepseek_ocr,
        prefix=['<｜begin▁of▁sentence｜>'],
        prompt=['{{QUERY}}'],
        chat_sep=None,
        template_cls=DeepseekOCR,
    ))


class DeepseekOCR2(DeepseekOCR):
    version = 'v2'


register_template(
    TemplateMeta(
        MLLMTemplateType.deepseek_ocr2,
        prefix=['<｜begin▁of▁sentence｜>'],
        prompt=['{{QUERY}}'],
        chat_sep=None,
        template_cls=DeepseekOCR2,
    ))


class UnlimitedOCR(DeepseekOCR):
    image_placeholder = ['<image>']
    unsupported_capabilities = frozenset({TemplateCapability.HF_GENERATE, TemplateCapability.OUTPUT_POSTPROCESS})

    def init_env_args(self):
        super().init_env_args()
        self._rswa_window = self.config.sliding_window_size

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        # Official infer_multi uses a single <image> for all images.
        # Expand to N placeholders so DeepseekOCR._encode's 1:1 mapping works.
        n_images = len(inputs.images or [])
        if n_images > 1:
            for msg in inputs.messages:
                content = msg.get('content')
                if isinstance(content, str) and content.count('<image>') == 1:
                    msg['content'] = content.replace('<image>', '<image>' * n_images, 1)
        return super()._encode(inputs)

    # ==================== R-SWA Training Mask (only train) ====================
    @staticmethod
    def _build_rswa_attention_mask(labels, attention_mask_1d, window_size, dtype):
        """Construct an R-SWA mask: Prefix fully visible + Answer sliding window. ⚠️ For training purposes only."""
        batch_size, seq_len = labels.shape
        device = labels.device
        prefix_lens = []
        for i in range(batch_size):
            non_ignored = (labels[i] != -100).nonzero(as_tuple=True)[0]
            prefix_lens.append(non_ignored[0].item() if len(non_ignored) > 0 else seq_len)

        row = torch.arange(seq_len, device=device).view(seq_len, 1)
        col = torch.arange(seq_len, device=device).view(1, seq_len)
        causal = col <= row
        can_attend = torch.zeros(batch_size, seq_len, seq_len, dtype=torch.bool, device=device)

        for i in range(batch_size):
            p = prefix_lens[i]
            can_attend[i, :p, :] = causal[:p, :]
            can_attend[i, p:, :p] = True
            if p < seq_len:
                answer_len = seq_len - p
                a_row = torch.arange(answer_len, device=device).view(-1, 1)
                a_col = torch.arange(answer_len, device=device).view(1, -1)
                can_attend[i, p:, p:] = causal[p:, p:] & ((a_row - a_col) < window_size)

        valid = attention_mask_1d.bool()
        for i in range(batch_size):
            can_attend[i, :, ~valid[i]] = False
            can_attend[i, ~valid[i], :] = False

        min_val = torch.finfo(dtype).min
        mask = torch.where(can_attend, torch.tensor(0, dtype=dtype, device=device), min_val).to(dtype)
        return mask.unsqueeze(1)

    def _post_collate(self, res: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training or not self._rswa_window or self._rswa_window <= 0:
            return res
        if 'labels' not in res or 'attention_mask' not in res:
            return res

        labels, attn_1d = res['labels'], res['attention_mask']
        if not isinstance(labels, torch.Tensor) or not isinstance(attn_1d, torch.Tensor):
            return res

        input_order_labels = unshift_values(labels, -100)
        res['attention_mask'] = self._build_rswa_attention_mask(input_order_labels, attn_1d, self._rswa_window,
                                                                self.model_info.torch_dtype)
        logger.info_once('[UnlimitedOCR] R-SWA windowed mask applied in data_collator')
        return res

    # ==================== Generation Control ====================
    def generate(self, model, *args, **kwargs):
        self.require_capabilities(TemplateCapability.HF_GENERATE)

    # ==================== Post-processing Hooks ====================
    def decode_generate_ids(self, generate_ids: List[int], **kwargs) -> str:
        self.require_capabilities(TemplateCapability.OUTPUT_POSTPROCESS)
        response = super().decode_generate_ids(generate_ids, **kwargs)
        template_inputs = kwargs.get('template_inputs')
        is_finished = kwargs.get('is_finished', True)

        if is_finished and not self.is_training and template_inputs is not None:
            re_match = get_class_from_dynamic_module('modeling_unlimitedocr.re_match', self.model_info.model_dir)
            if re_match is not None:
                try:
                    matches_ref, matches_images, matches_other = re_match(response)
                    template_inputs._ocr_parsed_refs = {
                        'all': matches_ref,
                        'images': matches_images,
                        'others': matches_other,
                    }
                except Exception as e:
                    logger.warning(f'[UnlimitedOCR] Official re_match failed: {e}')
        return response

    def post_process_generate_response(self, response: str, inputs: StdTemplateInputs) -> str:
        if self.is_training:
            return response

        output_dir = (inputs.chat_template_kwargs or {}).get('ocr_output_dir', './ocr_output')
        parsed_refs = getattr(inputs, '_ocr_parsed_refs', None)

        if parsed_refs and inputs.images:
            try:
                import os

                image = inputs.images[0] if isinstance(inputs.images[0], Image.Image) else None
                if image is not None:
                    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)

                    draw_fn = get_class_from_dynamic_module('modeling_unlimitedocr.process_image_with_refs',
                                                            self.model_info.model_dir)
                    if draw_fn is not None:
                        result_img = draw_fn(image, parsed_refs['all'], output_dir)
                        result_img.save(os.path.join(output_dir, 'result_with_boxes.jpg'))

                    img_idx = 0
                    for match in parsed_refs['images']:
                        response = response.replace(match, f'![](images/{img_idx}.jpg)\n', 1)
                        img_idx += 1
                    for match in parsed_refs['others']:
                        response = response.replace(match, '')
                    response = response.replace('\\coloneqq', ':=').replace('\\eqqcolon', '=:')
            except Exception as e:
                logger.warning(f'[UnlimitedOCR] Post-process failed: {e}')

        return response.strip()

    def _load_dynamic_modules(self):
        if self._BasicImageTransform is None:
            model_dir = self.model_info.model_dir
            self._BasicImageTransform = get_class_from_dynamic_module('modeling_unlimitedocr.BasicImageTransform',
                                                                      model_dir)
            self._dynamic_preprocess = get_class_from_dynamic_module('modeling_unlimitedocr.dynamic_preprocess',
                                                                     model_dir)


register_template(
    TemplateMeta(
        MLLMTemplateType.unlimited_ocr,
        prefix=[['bos_token_id']],
        prompt=['{{QUERY}}'],
        chat_sep=None,
        template_cls=UnlimitedOCR,
    ))


@dataclass
class DeepseekV2_5TemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['<｜begin▁of▁sentence｜>{{SYSTEM}}'])
    prompt: Prompt = field(default_factory=lambda: ['<｜User｜>{{QUERY}}'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['<｜Assistant｜>'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<｜end▁of▁sentence｜>'])
    suffix: Prompt = field(default_factory=lambda: ['<｜end▁of▁sentence｜>'])


register_template(DeepseekV2_5TemplateMeta(LLMTemplateType.deepseek_v2_5))

register_template(
    DeepseekV2_5TemplateMeta(
        LLMTemplateType.deepseek_r1,
        is_thinking=True,
        thinking_prefix='<think>\n',
        default_enable_thinking=True,
        force_thinking=True,
    ))


class DeepseekV3_1Template(Template):
    jinja_enable_thinking_key = 'thinking'

    def _remove_history_thinking(self, inputs) -> None:
        messages = inputs.messages
        last_assistant = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]['role'] == 'assistant'), -1)
        for i, message in enumerate(messages):
            if message['role'] != 'assistant' or (self.is_training and i == last_assistant):
                continue
            if i + 1 < len(messages) and messages[i + 1]['role'] in ('tool', 'tool_call'):
                continue
            content = message['content']
            if isinstance(content, list) and content and isinstance(content[0], str):
                content[0] = self._remove_thinking_content(content[0])
            elif isinstance(content, str):
                message['content'] = self._remove_thinking_content(content)


register_template(
    DeepseekV2_5TemplateMeta(
        LLMTemplateType.deepseek_v3_1,
        agent_template='deepseek_v3_1',
        is_thinking=True,
        template_cls=DeepseekV3_1Template,
        thinking_prefix='<think>',
        non_thinking_prefix='</think>',
        # the think-close marker on every post-user assistant turn comes from response_opener;
        # a history turn therefore needs no additional head once its thinking is stripped.
        history_thinking_prefix='',
        # the official V3.1 jinja opens every post-user assistant turn with the think-close
        # marker, and an assistant turn continuing after tool outputs renders headerless.
        response_opener=['<｜Assistant｜></think>'],
        generation_opener=['<｜Assistant｜>'],
        suppress_opener_after_tool=True,
        default_enable_thinking=False,
    ))

REASONING_EFFORT_MAX = (
    'Reasoning Effort: Absolute maximum with no shortcuts permitted.\n'
    'You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve '
    'the root cause, rigorously stress-testing your logic against all potential paths, edge cases, '
    'and adversarial scenarios.\n'
    'Explicitly write out your entire deliberation process, documenting every intermediate step, '
    'considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n')

REASONING_EFFORT_BEYOND_MAX = (
    'Reasoning Effort: Beyond maximum \u2014 exhaustive, relentless, and uncompromising.\n'
    'You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: '
    'exhaustively decompose the problem into its most fundamental components, trace every causal chain '
    'to its root, and resolve the underlying cause rather than any surface symptom.\n'
    'Do not stop reasoning until you have independently verified the solution from multiple angles and '
    'are certain that no assumption remains unchecked and no error remains undiscovered.\n\n')


class DeepseekV4Template(DeepseekV3_1Template):
    # V4-Pro (preview) ships two thinking levels; `high` adds no prefix.
    reasoning_effort_prompts = {'high': '', 'max': REASONING_EFFORT_MAX}
    default_reasoning_effort = 'high'

    def _remove_thinking_content(self, content, thinking_suffix='</think>'):
        _, closed, answer = content.rpartition(thinking_suffix)
        return self.template_meta.history_thinking_prefix + (answer if closed else answer.strip())

    def _remove_history_thinking(self, inputs) -> None:
        if inputs.tools:
            return
        Template._remove_history_thinking(self, inputs, keep_tool_call_history=True)

    def init_env_args(self):
        super().init_env_args()
        # reasoning_effort: "max" or "high"; every accepted level is a thinking level.
        self.reasoning_effort = self._check_reasoning_effort(get_env_args('reasoning_effort', str, None))
        if self.reasoning_effort is None:
            self.reasoning_effort = self.default_reasoning_effort if self.enable_thinking else None
        self.enable_thinking = self.reasoning_effort in self.reasoning_effort_prompts
        self.chat_template_kwargs['reasoning_effort'] = self.reasoning_effort

    def _check_reasoning_effort(self, reasoning_effort):
        """Drop an unknown level so that it falls back to the default instead of disabling thinking.

        Every accepted level is a thinking level, so an unrecognized value would otherwise be
        indistinguishable from "thinking off" and silently turn reasoning off.
        """
        if reasoning_effort is not None and reasoning_effort not in self.reasoning_effort_prompts:
            logger.warning(f'Ignoring unknown reasoning_effort: {reasoning_effort!r}. '
                           f'Expected one of {list(self.reasoning_effort_prompts)}.')
            return None
        return reasoning_effort

    def _get_reasoning_effort(self, inputs=None):
        reasoning_effort = None if inputs is None else inputs.chat_template_kwargs.get('reasoning_effort')
        reasoning_effort = self._check_reasoning_effort(reasoning_effort)
        if reasoning_effort is None:
            reasoning_effort = self.reasoning_effort
        return reasoning_effort

    def _get_enable_thinking(self, inputs=None):
        reasoning_effort = None if inputs is None else inputs.chat_template_kwargs.get('reasoning_effort')
        reasoning_effort = self._check_reasoning_effort(reasoning_effort)
        if reasoning_effort is not None:
            return reasoning_effort in self.reasoning_effort_prompts
        return super()._get_enable_thinking(inputs)

    def _get_system(self, inputs):
        system = super()._get_system(inputs)
        if self._get_enable_thinking(inputs):
            prefix = self.reasoning_effort_prompts.get(self._get_reasoning_effort(inputs)) or ''
            if prefix:
                system = prefix + (system or '')
        return system

    def _fold_reasoning_content(self, inputs) -> None:
        # Official V4 encoding renders a (possibly empty) think block on every kept assistant
        # turn and ignores ``reasoning_content`` in chat mode.
        if not self._get_enable_thinking(inputs):
            for message in inputs.messages:
                if message['role'] == 'assistant':
                    message.pop('reasoning_content', None)
            return
        for message in inputs.messages:
            if message['role'] != 'assistant':
                continue
            reasoning = message.pop('reasoning_content', None) or ''
            content = message.get('content') or ''
            if not isinstance(content, str):
                raise ValueError(
                    f'an assistant turn with reasoning_content must have text content, got {type(content)}.')
            if self.template_meta.thinking_prefix in content:
                if reasoning:
                    raise ValueError('an assistant turn carries both reasoning_content and inline think content; '
                                     'keep the reasoning in one of the two.')
                continue
            message['content'] = self._thinking_turn_text(reasoning.strip('\n'), content.lstrip('\n'))

    def _get_preserve_thinking(self, inputs=None):
        if not self._get_enable_thinking(inputs):
            # chat mode keeps no thinking anywhere; every turn opens with the think-close marker
            return False
        return super()._get_preserve_thinking(inputs)

    def _get_response_prefix(self, inputs=None):
        response_prefix = None if inputs is None else inputs.chat_template_kwargs.get('response_prefix')
        if response_prefix is None:
            response_prefix = self.response_prefix
        if response_prefix is not None:
            return response_prefix
        if not self.use_chat_template:
            return ''
        # the official encoding ALWAYS marks the generation prompt: think-open in thinking
        # mode, think-close in chat mode (render_message's user->assistant transition).
        if self._get_enable_thinking(inputs):
            return self.template_meta.thinking_prefix
        return self.template_meta.non_thinking_prefix


register_template(
    DeepseekV2_5TemplateMeta(
        LLMTemplateType.deepseek_v4,
        agent_template='deepseek_v4',
        is_thinking=True,
        template_cls=DeepseekV4Template,
        thinking_prefix='<think>',
        non_thinking_prefix='</think>',
        # Official V4: the think-open marker belongs to the assistant turn itself, so the
        # opener is the bare header; stripped/chat-mode turns open with think-close instead.
        history_thinking_prefix='</think>',
        train_final_think_block='</think>',
        response_opener=['<｜Assistant｜>'],
        suppress_opener_after_tool=True,
        default_enable_thinking=True,
    ))


class DeepseekV4FlashTemplate(DeepseekV4Template):
    # V4-Flash-0731 ships three thinking levels and shifts the prefixes one level down: what `max`
    # meant in the preview release is `high` here, and `max` gets a stronger text. `low` is the
    # default and adds no prefix (it is still a thinking level).
    reasoning_effort_prompts = {'low': '', 'high': REASONING_EFFORT_MAX, 'max': REASONING_EFFORT_BEYOND_MAX}
    default_reasoning_effort = 'low'


register_template(
    DeepseekV2_5TemplateMeta(
        LLMTemplateType.deepseek_v4_flash,
        agent_template='deepseek_v4',
        is_thinking=True,
        template_cls=DeepseekV4FlashTemplate,
        thinking_prefix='<think>',
        non_thinking_prefix='</think>',
        default_enable_thinking=True,
        history_thinking_prefix='</think>',
    ))


class DeepseekV41Template(DeepseekV3_1Template):
    """DeepSeek-V4.1 prompt protocol and official ViT patch preprocessing."""

    # Unlike V3.1 (`thinking`), the V4.1 jinja switches on `enable_thinking`.
    jinja_enable_thinking_key = 'enable_thinking'
    # V4.1 shares V4's block placement and whitespace-preserving stripping.
    _is_add_non_thinking_round = Template._is_add_non_thinking_round

    IMAGE_PLACEHOLDER = '<\uff5cdeepseek_image\uff5c>'
    _GROUNDING_TOKENS = (
        '<\uff5c/polygon\uff5c>',
        '<\uff5cpolygon\uff5c>',
        '<\uff5c/point\uff5c>',
        '<\uff5cpoint\uff5c>',
        '<\uff5c/box\uff5c>',
        '<\uff5cbox\uff5c>',
        '<\uff5c/ref\uff5c>',
        '<\uff5cref\uff5c>',
    )
    _ASSISTANT_SPECIAL_TOKENS = tuple(V41_TOKEN_SENTINELS) + _GROUNDING_TOKENS
    _ASSISTANT_SPECIAL_PATTERN = '|'.join(
        re.escape(token) for token in sorted(_ASSISTANT_SPECIAL_TOKENS, key=len, reverse=True))
    _ASSISTANT_SPECIAL_RE = re.compile(_ASSISTANT_SPECIAL_PATTERN)
    _LITERAL_SPECIAL_PATTERN = '|'.join(
        re.escape(token) for token in sorted(tuple(V41_TOKEN_SENTINELS) + (IMAGE_PLACEHOLDER, ), key=len, reverse=True))
    _LITERAL_SPECIAL_RE = re.compile(_LITERAL_SPECIAL_PATTERN)
    _TOOL_CONTROL_MARKERS = frozenset({
        '<\uff5cUser\uff5c>', '<\uff5cSystem\uff5c>', '<\uff5cAssistant\uff5c>',
        '<\uff5cend\u2581of\u2581sentence\uff5c>', '<think>', '</think>', '\uff5cDSML\uff5c'
    })

    def _plain_backend(self):
        plain = getattr(self, '_v41_plain_backend', None)
        if plain is None:
            backend = getattr(self.tokenizer, 'backend_tokenizer', None)
            if backend is None:
                plain = False
            else:
                data = json.loads(backend.to_str())
                data['added_tokens'] = []
                data['padding'] = None
                data['truncation'] = None
                plain = type(backend).from_str(json.dumps(data, ensure_ascii=False))
            self._v41_plain_backend = plain
        return plain

    def _plain_encode(self, text: str):
        if not text:
            return []
        plain = self._plain_backend()
        if plain is False:
            return list(self._tokenize(text, split_special_tokens=True))
        return list(plain.encode(text, add_special_tokens=False).ids)

    def _special_token_id(self, token: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f'Tokenizer does not define control token {token!r}')
        return token_id

    def _literal_encode(self, text: str):
        if not text:
            return []
        tokens = []
        cursor = 0
        for match in self._LITERAL_SPECIAL_RE.finditer(text):
            if match.start() > cursor:
                tokens.extend(self._plain_encode(text[cursor:match.start()]))
            token = match.group(0)
            if token in V41_TOKEN_SENTINELS:
                token = V41_TOKEN_SENTINELS[token]
            tokens.append(self._special_token_id(token))
            cursor = match.end()
        if cursor < len(text):
            tokens.extend(self._plain_encode(text[cursor:]))
        return tokens

    def _assistant_encode(self, text: str):
        if not text:
            return []
        tokens = []
        cursor = 0
        for match in self._ASSISTANT_SPECIAL_RE.finditer(text):
            if match.start() > cursor:
                tokens.extend(self._plain_encode(text[cursor:match.start()]))
            token = match.group(0)
            token = V41_TOKEN_SENTINELS.get(token, token)
            tokens.append(self._special_token_id(token))
            cursor = match.end()
        if cursor < len(text):
            tokens.extend(self._plain_encode(text[cursor:]))
        return tokens

    @staticmethod
    def _token_backed_parts(content):
        ids = mask = None
        raw_ids = None
        if isinstance(content, list) and content and all(isinstance(token, int) for token in content):
            raw_ids = content
        elif isinstance(content, dict):
            raw_ids = content.get('token_ids', content.get('input_ids'))
            mask = content.get('loss_scale')
        if not isinstance(raw_ids, list) or not all(isinstance(token, int) for token in raw_ids):
            return None, None
        ids = ResponseTokens(raw_ids) if isinstance(raw_ids, ResponseTokens) else list(raw_ids)
        if mask is not None:
            if not isinstance(mask, list) or len(mask) != len(ids):
                raise ValueError('token-backed assistant content loss_scale must align with token_ids')
            mask = [float(weight) for weight in mask]
        return ids, mask

    def _prepare_token_backed_response(self, content, thinking: bool):
        ids, mask = self._token_backed_parts(content)
        wrapped = isinstance(ids, ResponseTokens)
        marker = [self._special_token_id('<think>')] if thinking else [self._special_token_id('</think>')]
        if ids[:len(marker)] == marker:
            ids = ids[len(marker):]
            if mask is not None:
                mask = mask[len(marker):]
        if mask is None:
            mask = [1.0] * len(ids)
        token_ids = marker + list(ids)
        if wrapped:
            token_ids = ResponseTokens(token_ids)
        return {'token_ids': token_ids, 'loss_scale': [0.0] * len(marker) + mask}

    def _fold_reasoning_content(self, inputs) -> None:
        if not self._get_enable_thinking(inputs):
            for message in inputs.messages:
                if message['role'] == 'assistant':
                    message.pop('reasoning_content', None)
            return
        open_marker = V41_SENTINEL_BY_TOKEN['<think>']
        close_marker = V41_SENTINEL_BY_TOKEN['</think>']
        for message in inputs.messages:
            if message['role'] != 'assistant':
                continue
            reasoning = message.pop('reasoning_content', None) or ''
            content = message.get('content') or ''
            if self._token_backed_parts(content)[0] is not None:
                continue
            if not isinstance(content, str):
                raise ValueError(
                    f'an assistant turn with reasoning_content must have text content, got {type(content)}.')
            if self.template_meta.thinking_prefix in content or open_marker in content:
                if reasoning:
                    raise ValueError('an assistant turn carries both reasoning_content and inline think content; '
                                     'keep the reasoning in one of the two.')
                continue
            message['content'] = f'{open_marker}{reasoning.strip(chr(10))}{close_marker}{content.lstrip(chr(10))}'

    def _remove_thinking_content(self, content: str, thinking_suffix=None) -> str:
        close_marker = V41_SENTINEL_BY_TOKEN['</think>']
        if close_marker in content:
            answer = content.rsplit(close_marker, 1)[1]
        else:
            answer = content
        return close_marker + answer

    TEXT = -1
    IMAGE_START = 0
    IMAGE = 1
    IMAGE_NEW_LINE = 2
    IMAGE_END = 3
    placeholder_tokens = [IMAGE_PLACEHOLDER]
    # `image_token_types` is a per-token int64 tensor, so it concatenates with the packed row
    # (see Template.packing_row / gather_keys) instead of needing a batch dimension.
    support_padding_free = True

    def init_env_args(self):
        super().init_env_args()
        effort = get_env_args('reasoning_effort', str, None)
        if effort is not None and effort.isdecimal():
            effort = int(effort)
        self.reasoning_effort = self._check_reasoning_effort(effort)
        self.chat_template_kwargs['reasoning_effort'] = self.reasoning_effort

    def _check_reasoning_effort(self, reasoning_effort):
        if reasoning_effort is None:
            return None
        if isinstance(reasoning_effort, str):
            reasoning_effort = {'low': 50, 'high': 75, 'max': 100}.get(reasoning_effort, reasoning_effort)
        if type(reasoning_effort) is not int or not 1 <= reasoning_effort <= 100:
            raise ValueError('DeepSeek-V4.1 reasoning_effort must be an integer in [1, 100] or low/high/max.')
        return reasoning_effort

    def _get_reasoning_effort(self, inputs=None):
        effort = None if inputs is None else inputs.chat_template_kwargs.get('reasoning_effort')
        if effort is None:
            effort = self.reasoning_effort
        return self._check_reasoning_effort(effort)

    def _preprocess_tool_call(self, inputs: StdTemplateInputs) -> None:
        agent = self.agent_template
        previous = agent.mark_control_tokens
        agent.mark_control_tokens = True
        try:
            super()._preprocess_tool_call(inputs)
        finally:
            agent.mark_control_tokens = previous

    def _get_system(self, inputs):
        agent = self.agent_template
        previous = agent.mark_control_tokens
        agent.mark_control_tokens = True
        try:
            system = super()._get_system(inputs)
        finally:
            agent.mark_control_tokens = previous
        effort = self._get_reasoning_effort(inputs)
        if self._get_enable_thinking(inputs):
            effort = 75 if effort is None else effort
            system = (f'Reasoning Effort: {effort} '
                      '(range 1-100, the higher the value, the more thorough the reasoning)\n\n' + (system or ''))
        if system is not None:
            system = '<\uff5cSystem\uff5c>' + system
        return system

    def _add_non_thinking_prefix(self, inputs, thinking_prefix='<think>') -> None:
        open_marker = V41_SENTINEL_BY_TOKEN['<think>']
        close_marker = V41_SENTINEL_BY_TOKEN['</think>']
        messages = inputs.messages
        last_query = -1
        for i, message in enumerate(messages):
            if message['role'] in ('user', 'tool'):
                last_query = i
        thinking = self._get_enable_thinking(inputs)
        for i, message in enumerate(messages):
            if message['role'] != 'assistant':
                continue
            content = message['content']
            first = content[0] if isinstance(content, list) and content else content
            if not isinstance(first, str) or first.startswith((open_marker, close_marker)):
                continue
            prefix = (open_marker + close_marker) if (thinking and i > last_query) else close_marker
            if isinstance(content, list):
                content[0] = prefix + first
            else:
                message['content'] = prefix + first

    def _swift_encode(self, inputs: StdTemplateInputs):
        # The jinja joins consecutive user turns -- and a user turn following a tool result -- into
        # one block, and every reasoning-free assistant turn carries explicit channel delimiters;
        # v5's base does neither.
        messages = []
        for message in inputs.messages:
            previous = messages[-1] if messages else None
            if (previous is not None and message['role'] == 'user' and isinstance(message.get('content'), str)
                    and previous['role'] in ('user', 'tool')):
                content = previous.get('content')
                if previous['role'] == 'user' and isinstance(content, str):
                    messages[-1] = {**previous, 'content': content + '\n\n' + message['content']}
                    continue
                if previous['role'] == 'tool':
                    joined = '\n\n' + message['content']
                    messages[-1] = {
                        **previous, 'content':
                        content + [joined] if isinstance(content, list) else str(content) + joined
                    }
                    continue
            messages.append(message)
        inputs.messages = messages
        self._add_non_thinking_prefix(inputs)
        self._drop_sampled_eos_suffix(inputs)
        return super()._swift_encode(inputs)

    def _drop_sampled_eos_suffix(self, inputs) -> None:
        if not inputs.extra_kwargs.get('add_eos'):
            return
        for message in reversed(inputs.messages):
            if message['role'] != 'assistant':
                continue
            ids, _ = self._token_backed_parts(message.get('content'))
            stop_id = self.template_meta.stop_token_id
            if ids and stop_id is not None and ids[-1] == stop_id:
                inputs.extra_kwargs['add_eos'] = False
            break

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        if inputs.images:
            for message in inputs.messages:
                content = message.get('content')
                if isinstance(content, str) and '<image>' in content:
                    message['content'] = content.replace('<image>', self.IMAGE_PLACEHOLDER)

    def _on_messages_ready(self, inputs: StdTemplateInputs) -> None:
        if self.template_backend != 'swift':
            return
        for message in inputs.messages:
            role = message['role']
            content = message.get('content')
            if role == 'assistant':
                if self._token_backed_parts(content)[0] is not None:
                    message['content'] = self._prepare_token_backed_response(content,
                                                                             bool(self._get_enable_thinking(inputs)))
                    continue
                if isinstance(content, list):
                    if all(isinstance(part, str) for part in content):
                        content = ''.join(content)
                    else:
                        content = ''.join(part for part in content if isinstance(part, str))
                message['content'] = self._assistant_encode('' if content is None else content)
            elif role == 'user':
                if content is None:
                    content = ''
                if not isinstance(content, str):
                    content = ''.join(part for part in content if isinstance(part, str))
                message['content'] = self._literal_encode(content)
            elif role == 'tool':
                if isinstance(content, list) and all(isinstance(token, int) for token in content):
                    continue
                items = content if isinstance(content, list) else [content]
                tokens = []
                buffer = []

                def flush():
                    if buffer:
                        tokens.extend(self._literal_encode(''.join(buffer)))
                        buffer.clear()

                for item in items:
                    if isinstance(item, int):
                        flush()
                        tokens.append(item)
                    elif isinstance(item, str) and item in self._TOOL_CONTROL_MARKERS:
                        flush()
                        tokens.append(self._special_token_id(item))
                    elif isinstance(item, str):
                        buffer.append(item)
                    elif item is not None:
                        buffer.append(str(item))
                flush()
                message['content'] = [tokens]

    def _system_ids(self, system: str):
        ids = []
        marker = '<\uff5cSystem\uff5c>'
        if system.startswith(marker):
            ids.append(self._special_token_id(marker))
            system = system[len(marker):]
        ids.extend(self._literal_encode(system))
        return ids

    def _concat_context_list(self, context_list, res_context_list, res_context_type, **kwargs):
        system = kwargs.get('system')
        query = kwargs.get('query')
        if isinstance(query, list) or isinstance(system, str):
            expanded = []
            for context in context_list:
                if isinstance(context, str) and isinstance(query, list) and '{{QUERY}}' in context:
                    head, _, tail = context.partition('{{QUERY}}')
                    if head:
                        expanded.append(head)
                    if query:
                        expanded.append(query)
                    if tail:
                        expanded.append(tail)
                elif isinstance(context, str) and isinstance(system, str) and '{{SYSTEM}}' in context:
                    head, _, tail = context.partition('{{SYSTEM}}')
                    if head:
                        expanded.append(head)
                    system_ids = self._system_ids(system)
                    if system_ids:
                        expanded.append(system_ids)
                    if tail:
                        expanded.append(tail)
                else:
                    expanded.append(context)
            context_list = expanded
            system = None
            query = None
        kwargs.update(system=system, query=query)
        return super()._concat_context_list(context_list, res_context_list, res_context_type, **kwargs)

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        # `image_token_types` is a per-token tensor aligned with `input_ids`, so it pads with the batch
        types = [row['image_token_types'] for row in batch if row.get('image_token_types') is not None]
        if types:
            max_len = max(item.shape[-1] for item in types)
            padding_side = self.padding_side if self.is_training else 'left'
            res['image_token_types'] = torch.concat([
                F.pad(item, (0, max_len - item.shape[-1]) if padding_side == 'right' else (max_len - item.shape[-1], 0))
                for item in types
            ])
        return res

    # V4.1 keeps every turn when tools are defined, same as V4.
    _remove_history_thinking = DeepseekV4Template._remove_history_thinking

    def _swift_prepare_inputs(self, inputs: StdTemplateInputs):
        super()._swift_prepare_inputs(inputs)
        if self.template_backend != 'swift':
            return
        messages = inputs.messages
        start = 0
        while start < len(messages):
            # Find the next assistant; system messages may occur in any round.
            end = start
            while end < len(messages) and messages[end]['role'] != 'assistant':
                end += 1
            queries = messages[start:end]
            if not any(message['role'] == 'system' for message in queries):
                start = end + 1
                continue

            prompt = []
            if start > 0 and queries[0]['role'] != 'tool':
                prompt.append('<\uff5cend\u2581of\u2581sentence\uff5c>')
            for message in queries:
                role, content = message['role'], message['content']
                if role == 'tool':
                    # The merged query gets one assistant header at the end.
                    if isinstance(content, list) and content[-1:] == ['<\uff5cAssistant\uff5c>']:
                        content = content[:-1]
                    elif isinstance(content, str) and content.endswith('<\uff5cAssistant\uff5c>'):
                        content = content[:-len('<\uff5cAssistant\uff5c>')]
                    if isinstance(content, list):
                        prompt.extend(content)
                    else:
                        prompt.append('' if content is None else content)
                else:
                    prefix = '<\uff5cSystem\uff5c>' if role == 'system' else '<\uff5cUser\uff5c>'
                    prompt.append(prefix)
                    if content:
                        prompt.append(content)
            prompt.append('<\uff5cAssistant\uff5c>')
            # A raw tool prompt keeps all query tokens masked during training.
            messages[start:end] = [{'role': 'tool', 'content': prompt}]
            start += 2  # Skip the merged query and its assistant response.

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        if media_type != 'image':
            raise ValueError(f'DeepSeek-V4.1 only supports images, got {media_type!r}.')
        return [self.IMAGE_PLACEHOLDER]

    @staticmethod
    def _num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
        return n_llm_h * (n_llm_w + 1) + 2

    @classmethod
    def _safe_resize(cls, height: int, width: int, best_height: int, best_width: int, patch_size: int,
                     downsample_ratio: int, max_image_tokens: int):
        n_llm_h = math.ceil((best_height // patch_size) / downsample_ratio)
        n_llm_w = math.ceil((best_width // patch_size) / downsample_ratio)
        if cls._num_image_tokens(n_llm_h, n_llm_w) <= max_image_tokens:
            return n_llm_h, n_llm_w, best_height, best_width

        aspect_ratio = height / width
        max_w = math.sqrt((max_image_tokens - 2) / aspect_ratio + 0.25) - 0.5
        max_h = max_w * aspect_ratio
        cell_size = patch_size * downsample_ratio
        if max_w < 1.0:
            best_height, best_width = (max_image_tokens - 2) // 2 * cell_size, cell_size
        elif max_h < 1.0:
            best_height, best_width = cell_size, (max_image_tokens - 3) * cell_size
        else:
            scale = min(math.floor(max_w) * cell_size / width, math.floor(max_h) * cell_size / height)
            best_height = math.floor(height * scale / patch_size) * patch_size
            best_width = math.floor(width * scale / patch_size) * patch_size
        n_llm_h = math.ceil((best_height // patch_size) / downsample_ratio)
        n_llm_w = math.ceil((best_width // patch_size) / downsample_ratio)
        if cls._num_image_tokens(n_llm_h, n_llm_w) > max_image_tokens:
            raise ValueError('Failed to fit the DeepSeek-V4.1 image span into max_image_tokens.')
        return n_llm_h, n_llm_w, best_height, best_width

    @classmethod
    def _process_image(cls, image: Image.Image, vision_config):
        patch_size = vision_config.patch_size
        downsample_ratio = vision_config.downsample_ratio
        max_image_tokens = vision_config.max_image_tokens
        width, height = image.size
        max_wh_ratio = vision_config.max_wh_ratio
        if max_wh_ratio is not None and width > height * max_wh_ratio:
            width = height * max_wh_ratio
        min_pixels = vision_config.min_pixels
        if 0 < width * height < min_pixels:
            scale = math.sqrt(min_pixels / (width * height))
            width, height = int(width * scale), int(height * scale)
        best_width = math.ceil(width / patch_size) * patch_size
        best_height = math.ceil(height / patch_size) * patch_size
        n_llm_h, n_llm_w, best_height, best_width = cls._safe_resize(height, width, best_height, best_width, patch_size,
                                                                     downsample_ratio, max_image_tokens)
        n_vit_h, n_vit_w = best_height // patch_size, best_width // patch_size
        image = image.convert('RGB')
        if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
            image = image.resize((best_width, best_height))
        else:
            image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
        pixels = ((pixels - 0.5) / 0.5).to(torch.bfloat16)
        patches = pixels.reshape(3, n_vit_h, patch_size, n_vit_w, patch_size)
        patches = patches.permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, patch_size, patch_size)
        types = [cls.IMAGE_START]
        types += ([cls.IMAGE] * n_llm_w + [cls.IMAGE_NEW_LINE]) * n_llm_h
        types.append(cls.IMAGE_END)
        return patches, (1, n_vit_h, n_vit_w), torch.tensor(types, dtype=torch.int64)

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale')
        image_token_id = self.config.image_token_id
        image_indices = findall(input_ids, image_token_id)
        images = inputs.images or []
        if len(image_indices) != len(images):
            raise ValueError(
                f'Found {len(image_indices)} DeepSeek-V4.1 image placeholders but got {len(images)} images.')

        processed = [self._process_image(image, self.config.vision_config) for image in images]
        image_token_types = [self.TEXT] * len(input_ids)
        added_tokens = 0
        for index, (_, _, types) in zip(image_indices, processed):
            index += added_tokens
            image_token_types[index:index + 1] = types.tolist()
            added_tokens += types.numel() - 1

        def _get_image_tokens(index):
            return [image_token_id] * processed[index][2].numel()

        encoded['input_ids'], encoded['labels'], encoded['loss_scale'] = self._extend_tokens(
            input_ids, labels, loss_scale, image_indices, _get_image_tokens)
        encoded['image_token_types'] = torch.tensor(image_token_types, dtype=torch.int64)
        if processed:
            encoded['pixel_values'] = torch.cat([item[0] for item in processed])
            encoded['image_grid_thw'] = torch.tensor([item[1] for item in processed], dtype=torch.int64)
        return encoded


class DeepseekV41LegacyTemplate(DeepseekV41Template):
    """DeepSeek-V4.1 base / 1017 prompt protocol.

    Their official encoder runs ``tokenizer.encode`` over the whole prompt, so added control
    tokens are recognized even when they appear literally in user/system/tool text. The 1214
    encoder keeps only template-generated spans as control tokens.
    """

    def _plain_encode(self, text: str):
        if not text:
            return []
        return list(self._tokenize(text))


register_template(
    DeepseekV2_5TemplateMeta(
        MLLMTemplateType.deepseek_v41,
        agent_template='deepseek_v41',
        is_thinking=True,
        template_cls=DeepseekV41Template,
        thinking_prefix='<think>',
        non_thinking_prefix='</think>',
        default_enable_thinking=True,
        history_thinking_prefix='</think>',
    ))

register_template(
    DeepseekV2_5TemplateMeta(
        MLLMTemplateType.deepseek_v41_1017,
        agent_template='deepseek_v41',
        is_thinking=True,
        template_cls=DeepseekV41LegacyTemplate,
        thinking_prefix='<think>',
        non_thinking_prefix='</think>',
        default_enable_thinking=True,
        history_thinking_prefix='</think>',
    ))


class DeepseekVL2Template(DeepseekVLTemplate):
    image_placeholder = ['<image>\n']
    placeholder_tokens = ['<image>']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        from deepseek_vl2.models.processing_deepseek_vl_v2 import VLChatProcessorOutput

        encoded = Template._encode(self, inputs)
        images = inputs.images
        processor = self.processor
        input_ids, labels = encoded['input_ids'], encoded['labels']
        images_seq_mask = [False] * len(input_ids)
        idx_list = findall(input_ids, processor.image_token_id)  # '<image>'
        _, images_list, _, images_spatial_crop, num_image_tokens = processor.tokenize_with_images(
            '<image>' * len(images), images, cropping=len(images) <= 2)
        new_num_tokens = 0
        for idx, n_image_tokens in zip(idx_list, num_image_tokens):
            image_tokens = [processor.image_token_id] * n_image_tokens
            input_ids = input_ids[:idx] + image_tokens + input_ids[idx + 1:]
            if labels is not None:
                labels = labels[:idx] + [-100] * n_image_tokens + labels[idx + 1:]
            images_seq_mask = images_seq_mask[:idx] + [True] * n_image_tokens + images_seq_mask[idx + 1:]
            new_num_tokens += n_image_tokens - 1

        output = VLChatProcessorOutput(
            sft_format=None,
            input_ids=torch.tensor(input_ids),
            target_ids=torch.tensor(input_ids),
            images=torch.stack(images_list) if images_list else torch.zeros((0, 3, 384, 384)),
            images_seq_mask=torch.tensor(images_seq_mask),
            images_spatial_crop=torch.tensor(images_spatial_crop),
            num_image_tokens=num_image_tokens,
        )
        output.images = output.images.to(dtype=self.model_info.torch_dtype)
        encoded = {'output': output, 'input_ids': input_ids, 'labels': labels}
        return encoded

    def _post_encode(self, model: nn.Module, inputs: Dict[str, Any]) -> Dict[str, Any]:
        inputs['images_seq_mask'] = inputs['images_seq_mask'].to(torch.bool)
        inputs['images_spatial_crop'] = inputs['images_spatial_crop'].to(torch.long)
        inputs_embeds = model.prepare_inputs_embeds(**inputs)
        return {'inputs_embeds': inputs_embeds}


# The opener is declared once, as ``response_opener``: the base renders it before every assistant
# turn, so a prompt that also ends with it would render the opener twice.
register_template(
    DeepseekV2_5TemplateMeta(
        MLLMTemplateType.deepseek_vl2,
        prompt=['<|User|>: {{QUERY}}\n\n'],
        response_opener=['<|Assistant|>:'],
        template_cls=DeepseekVL2Template,
    ))

register_template(
    DeepseekVLTemplateMeta(
        MLLMTemplateType.deepseek_janus_pro,
        prompt=['<|User|>: {{QUERY}}\n\n'],
        response_opener=['<|Assistant|>:'],
        template_cls=DeepseekJanus,
    ))
