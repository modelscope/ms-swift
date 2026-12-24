# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from ..base import Template
from ..constant import MLLMTemplateType
from ..inputs import StdTemplateInputs
from ..register import TemplateMeta, register_template
from ..utils import Context, Prompt, findall


@dataclass
class HunYuanVLTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['<｜hy_begin▁of▁sentence｜>'])
    prompt: Prompt = field(default_factory=lambda: ['{{QUERY}}<｜hy_User｜>'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<｜hy_Assistant｜><｜hy_begin▁of▁sentence｜>'])
    suffix: Prompt = field(default_factory=lambda: ['<｜hy_Assistant｜>'])
    system_prefix: Optional[Prompt] = field(
        default_factory=lambda: ['<｜hy_begin▁of▁sentence｜>{{SYSTEM}}<｜hy_place▁holder▁no▁3｜>'])


class HunYuanVLTemplate(Template):
    image_token_id = 120120
    placeholder_tokens = ['<｜hy_place▁holder▁no▁102｜>']

    # support_padding_free = True  # position_ids with batch_dim of 0 does not support padding_free

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        if self.mode == 'vllm':
            return ['<｜hy_place▁holder▁no▁100｜><｜hy_place▁holder▁no▁102｜><｜hy_place▁holder▁no▁101｜>']
        return [[-100]]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        idx_list = findall(input_ids, -100)
        processor = self.processor
        images = inputs.images
        if images:
            image_inputs = processor.image_processor(images=images, return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            merge_size = processor.image_processor.merge_size

            def _get_new_tokens(i):
                grid_h, grid_w = image_grid_thw[i][-2:]
                patch_h = grid_h // merge_size
                patch_w = grid_w // merge_size
                img_tokens: List[int] = [self.image_token_id] * (patch_h * (patch_w + 1) + 2)
                return img_tokens

            encoded['input_ids'], encoded['labels'], encoded['loss_scale'] = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_new_tokens)
            encoded['pixel_values'] = image_inputs['pixel_values']
            encoded['image_grid_thw'] = image_grid_thw

            input_ids = encoded['input_ids']
            position_ids = torch.arange(len(input_ids))
            position_ids_w = torch.arange(len(input_ids))
            position_ids_h = torch.arange(len(input_ids))
            position_ids_t = torch.arange(len(input_ids))
            image_tokens_cumsum = [0]
            for i in range(len(image_grid_thw)):
                grid_h, grid_w = image_grid_thw[i][-2:]
                patch_h = grid_h // merge_size
                patch_w = grid_w // merge_size
                num_image_tokens = patch_h * (patch_w + 1) + 2
                image_tokens_cumsum.append(image_tokens_cumsum[-1] + int(num_image_tokens))
                image_token_pos_indices = torch.where(torch.tensor(input_ids) == self.image_token_id)
                start_pos = image_token_pos_indices[0][image_tokens_cumsum[i]] + 1
                replace_num = (patch_w + 1) * patch_h
                position_ids_w[start_pos:start_pos + replace_num] = torch.tensor(
                    list(range(patch_w + 1)) * patch_h, dtype=torch.int64)
                patch_h_list = []
                for h in range(patch_h):
                    patch_h_list += [h] * (patch_w + 1)
                position_ids_h[start_pos:start_pos + replace_num] = torch.tensor(patch_h_list, dtype=torch.int64)
                position_ids_t[start_pos:start_pos + replace_num] = 0
            position_ids = torch.stack([position_ids, position_ids_w, position_ids_h, position_ids_t]).unsqueeze(0)
            encoded['position_ids'] = position_ids
            attention_mask = torch.tensor(input_ids).ne(processor.pad_id)
            encoded['attention_mask'] = attention_mask
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs

        input_ids = inputs['input_ids']
        pixel_values = inputs.get('pixel_values')
        image_grid_thw = inputs.get('image_grid_thw')
        base_model = self.get_base_model(model)
        inputs_embeds = base_model.model.embed_tokens(input_ids)

        if pixel_values is not None:
            pixel_values = pixel_values.to(base_model.dtype)
            image_embeds = base_model.vit(pixel_values, image_grid_thw)
            image_embeds = image_embeds.to(input_ids.device, non_blocking=True)
            image_mask, _ = base_model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        return {'inputs_embeds': inputs_embeds}

    def _pad_3d_position_ids(self,
                             position_ids: List[torch.Tensor],
                             padding_value: float = 0.0,
                             batch_dim: int = 1) -> torch.Tensor:
        batch_dim = 0
        return super()._pad_3d_position_ids(position_ids, padding_value, batch_dim)


register_template(HunYuanVLTemplateMeta(MLLMTemplateType.hunyuan_ocr, template_cls=HunYuanVLTemplate))


class HY4FlashTemplate(Template):

    def _get_enable_thinking(self, inputs=None):
        effort = self._get_chat_template_arg('reasoning_effort', inputs)
        enabled = super()._get_enable_thinking(inputs)
        if effort is None:
            return enabled
        if effort not in ('high', 'no_think'):
            raise ValueError(f'Invalid Hy4-flash reasoning_effort: {effort!r}')
        if self._explicit_enable_thinking or self._get_chat_template_arg('enable_thinking', inputs) is not None:
            if enabled != (effort == 'high'):
                raise ValueError(f'Conflicting enable_thinking={enabled} and reasoning_effort={effort!r}')
        return effort == 'high'

    def _get_preserve_thinking(self, inputs=None):
        if not self._get_enable_thinking(inputs):
            return False
        preserve = self._get_chat_template_arg('preserve_thinking', inputs, 'preserved_thinking')
        if preserve is None:
            preserve = self.preserve_thinking
        return bool(inputs and inputs.tools) if preserve is None else preserve

    def _get_system(self, inputs: StdTemplateInputs) -> str:
        system = super()._get_system(inputs) or ''
        effort = 'high' if self._get_enable_thinking(inputs) else 'no_think'
        return f'{system}<｜reasoning_mode:opensource｜>reasoning_effort:{effort}'

    def _fold_reasoning_content(self, inputs: StdTemplateInputs) -> None:
        # The checkpoint Jinja renders structured reasoning itself.
        if self.template_backend == 'jinja':
            return
        enabled = self._get_enable_thinking(inputs)
        start, end = self._thinking_marks()
        for message in inputs.messages:
            if message['role'] != 'assistant':
                continue
            reasoning = message.pop('reasoning', None)
            fallback = message.pop('reasoning_content', None)
            if not isinstance(reasoning, str) or not reasoning:
                reasoning = fallback
            if not enabled or not isinstance(reasoning, str) or not reasoning:
                continue
            content = message.get('content') or ''
            if not isinstance(content, str):
                raise ValueError(f'Hy4-flash requires text content with reasoning, got {type(content)}.')
            message['content'] = f'{start}{reasoning}{end}{content}'

    def _jinja_encode(self, inputs: StdTemplateInputs):
        inputs.chat_template_kwargs.update(
            reasoning_effort='high' if self._get_enable_thinking(inputs) else 'no_think',
            preserved_thinking=self._get_preserve_thinking(inputs))
        return super()._jinja_encode(inputs)

    def _non_thinking_prefix_start(self, messages) -> int:
        # Every assistant turn, including history, needs a think block.
        return -1

    def _add_non_thinking_prefix(self, inputs, thinking_prefix='<think:opensource>'):
        super()._add_non_thinking_prefix(inputs, thinking_prefix=thinking_prefix)

    def _remove_thinking_content(self, content, thinking_suffix='</think:opensource>'):
        if content.startswith(self.template_meta.thinking_prefix):
            _, marker, body = content.partition(thinking_suffix)
            if marker:
                content = body
        return self.template_meta.history_thinking_prefix + content


class HY4FlashVLTemplate(HY4FlashTemplate):
    image_token_id = 120120
    video_token_id = 120124
    use_model = True
    requires_mm_token_type_ids = True
    support_padding_free = False

    def replace_tag(self, media_type, index, inputs):
        if media_type == 'image':
            inputs.images[index] = self._load_image(inputs.images[index], True)
            return [[self.image_token_id]]
        if media_type == 'video':
            return [[self.video_token_id]]
        raise ValueError(f'HY4 Flash supports images and videos, not {media_type}.')

    def _encode(self, inputs):
        encoded = super()._encode(inputs)
        ids, labels, scales = encoded['input_ids'], encoded['labels'], encoded.get('loss_scale')
        mm_mask = [False] * len(ids)
        for kind, token in (('images', self.image_token_id), ('videos', self.video_token_id)):
            media = getattr(inputs, kind)
            if not media:
                continue
            processor = self.processor.image_processor if kind == 'images' else getattr(
                self.processor, 'video_processor', self.processor.image_processor)
            values = processor(**{kind: media}, return_tensors='pt')
            grids = values['image_grid_thw' if kind == 'images' else 'video_grid_thw']
            indices = findall(ids, token)
            if len(indices) != len(grids):
                raise ValueError(f'HY4 Flash {kind} placeholders must match media grids.')
            merge = self.processor.image_processor.merge_size

            def expand(index):
                t, h, w = (int(value) for value in grids[index])
                count = (h // merge) * (w // merge + 1)
                return [token] * (count if kind == 'images' else t * count)

            ids, labels, scales, mm_mask = self._extend_tokens(ids, labels, scales, indices, expand, mm_mask=mm_mask)
            encoded.update(values)
        encoded.update(input_ids=ids, labels=labels, loss_scale=scales)
        encoded['mm_token_type_ids'] = torch.tensor([(1 if token == self.image_token_id else 2) if masked else 0
                                                     for token, masked in zip(ids, mm_mask)],
                                                    dtype=torch.long)
        return encoded

    def _get_position_ids(self, inputs):
        if inputs.get('image_grid_thw') is None and inputs.get('video_grid_thw') is None:
            return {}
        model = self.get_base_model(self._get_model())
        owner = model if hasattr(model, 'get_rope_index') else model.model
        positions, _ = owner.get_rope_index(
            inputs['input_ids'],
            mm_token_type_ids=inputs['mm_token_type_ids'],
            image_grid_thw=inputs.get('image_grid_thw'),
            video_grid_thw=inputs.get('video_grid_thw'),
            attention_mask=inputs.get('attention_mask'),
        )
        return {'position_ids': self._concat_text_position_ids(positions)}


for name, template_cls in (('hy_v4_flash', HY4FlashTemplate), ('hy_v4_flash_vl', HY4FlashVLTemplate)):
    register_template(
        TemplateMeta(
            name,
            prefix=[],
            system_prefix=['<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>{{SYSTEM}}<｜hy_end:opensource｜>'],
            prompt=['<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>{{QUERY}}<｜hy_end:opensource｜>'],
            response_opener=['<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>'],
            chat_sep=['<｜hy_end:opensource｜>'],
            suffix=['<｜hy_end:opensource｜>'],
            is_thinking=True,
            default_enable_thinking=True,
            history_thinking_prefix='<think:opensource></think:opensource>',
            thinking_prefix='<think:opensource>',
            non_thinking_prefix='<think:opensource></think:opensource>',
            train_final_think_block='<think:opensource></think:opensource>',
            template_cls=template_cls,
        ))
