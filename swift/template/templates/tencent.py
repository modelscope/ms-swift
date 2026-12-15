# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from swift.utils import get_env_args
from ..base import Template
from ..constant import MLLMTemplateType
from ..register import TemplateMeta, register_template
from ..template_inputs import StdTemplateInputs
from ..utils import Context, Prompt, findall
from ..vision_utils import load_image, load_video_hf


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
                             padding_value: float = 0.,
                             batch_dim: int = 1) -> torch.Tensor:
        batch_dim = 0
        return super()._pad_3d_position_ids(position_ids, padding_value, batch_dim)


register_template(HunYuanVLTemplateMeta(MLLMTemplateType.hunyuan_ocr, template_cls=HunYuanVLTemplate))


@dataclass
class HYV4FlashTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=list)
    system_prefix: Optional[Prompt] = field(default_factory=lambda: [
        '<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>{{SYSTEM}}<｜hy_end:opensource｜>'
    ])
    prompt: Prompt = field(default_factory=lambda: [
        '<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>{{QUERY}}<｜hy_end:opensource｜>'
        '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>'
    ])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<｜hy_end:opensource｜>'])
    suffix: Prompt = field(default_factory=lambda: ['<｜hy_end:opensource｜>'])
    is_thinking: bool = True
    default_enable_thinking: bool = True
    thinking_prefix: str = '<think:opensource>'
    non_thinking_prefix: str = '<think:opensource></think:opensource>'
    history_thinking_prefix: str = '<think:opensource></think:opensource>'


class HYV4FlashTemplate(Template):
    HYTK = ':opensource'
    image_token_id = 120120
    video_token_id = 120124
    placeholder_tokens = ['<｜hy_image▁pad:opensource｜>', '<｜hy_video▁pad:opensource｜>']
    use_model = True
    requires_mm_token_type_ids = True
    support_padding_free = False

    def init_env_args(self):
        super().init_env_args()
        self.reasoning_effort = get_env_args('reasoning_effort', str, None)
        if self.reasoning_effort is not None:
            if self.reasoning_effort not in ('no_think', 'high'):
                raise ValueError(f"Invalid reasoning_effort={self.reasoning_effort!r}; expected 'no_think' or 'high'.")
            self.enable_thinking = self.reasoning_effort != 'no_think'
            self.chat_template_kwargs['reasoning_effort'] = self.reasoning_effort

    def _get_reasoning_effort(self, inputs=None) -> str:
        explicit = self._get_chat_template_arg('reasoning_effort', inputs)
        if explicit is not None:
            if explicit not in ('no_think', 'high'):
                raise ValueError(f"Invalid reasoning_effort={explicit!r}; expected 'no_think' or 'high'.")
            return explicit
        return 'high' if super()._get_enable_thinking(inputs) else 'no_think'

    def _get_enable_thinking(self, inputs=None):
        return self._get_reasoning_effort(inputs) != 'no_think'

    def _get_preserve_thinking(self, inputs=None):
        if not self._get_enable_thinking(inputs):
            return False
        preserve_thinking = self._get_chat_template_arg('preserve_thinking', inputs, 'preserved_thinking')
        if preserve_thinking is not None:
            return preserve_thinking
        return super()._get_preserve_thinking(inputs)

    def _non_thinking_prefix_start(self, messages) -> int:
        # The official jinja wraps every assistant turn in <think:opensource>...</think:opensource>.
        return -1

    def _add_non_thinking_prefix(self,
                                 inputs,
                                 thinking_prefix: Optional[str] = None,
                                 non_thinking_prefix: Optional[str] = None) -> None:
        if thinking_prefix is None:
            thinking_prefix = f'<think{self.HYTK}>'
        if not self._get_enable_thinking(inputs):
            for message in inputs.messages:
                if message.get('role') != 'assistant':
                    continue
                content = message.get('content')
                if isinstance(content, list) and content and isinstance(content[0], str):
                    content[0] = self._remove_thinking_content(content[0])
                elif isinstance(content, str):
                    message['content'] = self._remove_thinking_content(content)
        return super()._add_non_thinking_prefix(
            inputs, thinking_prefix=thinking_prefix, non_thinking_prefix=non_thinking_prefix)

    def _remove_thinking_content(self, content: str, thinking_suffix: Optional[str] = None) -> str:
        if thinking_suffix is None:
            thinking_suffix = f'</think{self.HYTK}>'
        _, closed, answer = content.rpartition(thinking_suffix)
        return self.template_meta.history_thinking_prefix + (answer if closed else content)

    def _get_system(self, inputs: StdTemplateInputs) -> str:
        system = super()._get_system(inputs)
        reasoning_effort = self._get_reasoning_effort(inputs)
        return (system or '') + f'<｜reasoning_mode{self.HYTK}｜>reasoning_effort:{reasoning_effort}'

    def _swift_prepare_inputs(self, inputs: StdTemplateInputs) -> None:
        think_begin, think_end = f'<think{self.HYTK}>', f'</think{self.HYTK}>'
        for msg in inputs.messages:
            if msg.get('role') != 'assistant':
                continue
            reasoning = msg.pop('reasoning', None) or msg.pop('reasoning_content', None)
            if isinstance(reasoning, str) and reasoning:
                content = msg.get('content') or ''
                if isinstance(content, str) and not content.startswith(think_begin):
                    msg['content'] = f'{think_begin}{reasoning}{think_end}{content}'
        super()._swift_prepare_inputs(inputs)

    def _jinja_encode(self, inputs: StdTemplateInputs):
        think_begin, think_end = f'<think{self.HYTK}>', f'</think{self.HYTK}>'
        for msg in inputs.messages:
            if msg.get('role') != 'assistant' or msg.get('reasoning_content') is not None:
                continue
            content = msg.get('content')
            if isinstance(content, str) and content.startswith(think_begin) and think_end in content:
                reasoning_content, _, rest = content.partition(think_end)
                msg['reasoning_content'] = reasoning_content[len(think_begin):]
                msg['content'] = rest
        inputs.chat_template_kwargs = {
            **inputs.chat_template_kwargs,
            'reasoning_effort': self._get_reasoning_effort(inputs),
            'preserved_thinking': self._get_preserve_thinking(inputs),
        }
        return super()._jinja_encode(inputs)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type in {'image', 'video'}
        if media_type == 'image':
            return ['<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>']
        video = inputs.videos[index]
        if isinstance(video, (list, tuple)):
            inputs.videos[index] = [load_image(frame) for frame in video]
        elif not isinstance(video, (np.ndarray, torch.Tensor)):
            inputs.videos[index] = load_video_hf([video])[0][0]
        return ['<｜hy_video▁start:opensource｜><｜hy_video▁pad:opensource｜><｜hy_video▁end:opensource｜>']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        mm_mask = [False] * len(input_ids)

        for media_type in ('images', 'videos'):
            mm_data = getattr(inputs, media_type)
            if not mm_data:
                continue
            if media_type == 'images':
                media_token = self.image_token_id
                media_inputs = processor.image_processor(images=mm_data, return_tensors='pt')
                media_grid_thw = media_inputs['image_grid_thw']
                merge_size = processor.image_processor.merge_size
            else:
                media_token = self.video_token_id
                video_processor = getattr(processor, 'video_processor', processor.image_processor)
                media_inputs = video_processor(videos=mm_data, return_tensors='pt')
                media_grid_thw = media_inputs['video_grid_thw']
                merge_size = getattr(video_processor, 'merge_size', processor.image_processor.merge_size)

            idx_list = findall(input_ids, media_token)
            if len(idx_list) != len(media_grid_thw):
                raise ValueError(f'HY4-flash {media_type} placeholders must match media grids.')

            def _get_new_tokens(i):
                grid_t, grid_h, grid_w = media_grid_thw[i]
                num_tokens = int(grid_t * (grid_h // merge_size) * (grid_w // merge_size + 1))
                return [media_token] * num_tokens

            input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask)
            encoded.update(media_inputs)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        if any(mm_mask):
            encoded['mm_token_type_ids'] = self.create_mm_token_type_ids(input_ids, mm_mask)
        return encoded

    def _get_get_rope_index(self):
        base_model = self.get_base_model(self._get_model())
        if hasattr(base_model, 'get_rope_index'):
            return base_model.get_rope_index
        if hasattr(base_model, 'model') and hasattr(base_model.model, 'get_rope_index'):
            return base_model.model.get_rope_index
        return None

    def _get_position_ids(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if inputs.get('image_grid_thw') is None and inputs.get('video_grid_thw') is None:
            return {}
        get_rope_index = self._get_get_rope_index()
        if get_rope_index is None:
            return {}
        position_ids, _ = get_rope_index(
            inputs['input_ids'],
            mm_token_type_ids=inputs.get('mm_token_type_ids'),
            image_grid_thw=inputs.get('image_grid_thw'),
            video_grid_thw=inputs.get('video_grid_thw'),
            attention_mask=inputs.get('attention_mask'),
        )
        return {'position_ids': self._concat_text_position_ids(position_ids)}

    def _data_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
        if any('mm_token_type_ids' in b for b in batch):
            for b in batch:
                if 'input_ids' in b and 'mm_token_type_ids' not in b:
                    b['mm_token_type_ids'] = torch.zeros(len(b['input_ids']), dtype=torch.int64)
        res = super()._data_collator(batch, padding_to=padding_to)
        res.update(self._get_position_ids(res))
        return res


register_template(HYV4FlashTemplateMeta(MLLMTemplateType.hy_v4_flash, template_cls=HYV4FlashTemplate))
