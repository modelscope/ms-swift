# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import transformers
from dataclasses import dataclass, field
from packaging import version
from typing import Any, Dict, List, Literal, Optional

from ..base import Template
from ..constant import MLLMTemplateType
from ..inputs import StdTemplateInputs
from ..media import load_video_llava
from ..register import TemplateMeta, register_template
from ..runtime import get_env_args
from ..utils import Context, Prompt, findall
from .llama import Llama3TemplateMeta
from .qwen import QwenTemplateMeta
from .utils import ChatmlTemplateMeta


class LlavaHfTemplate(Template):
    placeholder_tokens = ['<image>']

    @property
    def image_token_index(self):
        if not hasattr(self, '_image_token_index'):
            self._image_token_index = self.tokenizer.convert_tokens_to_ids(self.processor.image_token)
        return self._image_token_index

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        return ['<image>\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images
        if images:
            image_processor = self.processor.image_processor
            image_inputs = image_processor(images, return_tensors='pt').to(self.model_info.torch_dtype)
            encoded['pixel_values'] = image_inputs['pixel_values']
            if 'image_sizes' in image_inputs:
                encoded['image_sizes'] = image_inputs['image_sizes']
            if version.parse(transformers.__version__) >= version.parse('4.47'):
                input_ids = encoded['input_ids']
                labels = encoded['labels']
                idx_list = findall(input_ids, self.image_token_index)  # <image>
                height, width = image_inputs['pixel_values'][0].shape[-2:]
                added_tokens_len = 0
                for i, idx in enumerate(idx_list):
                    if 'image_sizes' in image_inputs:
                        orig_height, orig_width = image_inputs['image_sizes'][i].tolist()
                        num_image_tokens = self.processor._get_number_of_features(orig_height, orig_width, height,
                                                                                  width)
                    else:
                        num_image_tokens = (height // self.processor.patch_size) * (
                            width // self.processor.patch_size) + self.processor.num_additional_image_tokens
                    if self.processor.vision_feature_select_strategy == 'default':
                        num_image_tokens -= 1
                    input_ids = (
                        input_ids[:added_tokens_len + idx] + [self.image_token_index] * num_image_tokens
                        + input_ids[added_tokens_len + idx + 1:])
                    if labels is not None:
                        labels = (
                            labels[:added_tokens_len + idx] + [-100] * num_image_tokens
                            + labels[added_tokens_len + idx + 1:])
                    added_tokens_len += num_image_tokens - 1
                encoded['input_ids'] = input_ids
                encoded['labels'] = labels
        return encoded


register_template(
    # The llava-hf processor template space-joins turns ('{ROLE}: {text} ', no separator
    # token); the generation prompt ends at 'ASSISTANT:' without the trailing space.
    TemplateMeta(
        MLLMTemplateType.llava1_5_hf,
        prefix=['<s>'],
        prompt=['USER: {{QUERY}} '],
        response_opener=['ASSISTANT: '],
        chat_sep=[' '],
        suffix=[' '],
        system_prefix=['<s>{{SYSTEM}} '],
        strip_opener_whitespace=True,
        template_cls=LlavaHfTemplate,
    ))


class LlavaVideoHfTemplate(Template):

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        if not self.use_chat_template:
            return
        # the jinja writes `ASSISTANT: ` + ' ' + content and ends each segment with a space
        for message in inputs.messages:
            content = message.get('content')
            if message['role'] == 'assistant' and isinstance(content, str) and not content.startswith(' '):
                message['content'] = ' ' + content

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index,
                    inputs: StdTemplateInputs) -> List[Context]:
        if media_type == 'image':
            return ['<image>\n']
        assert media_type == 'video'
        media_file = inputs.videos[index]
        if media_file.rsplit('.', 1)[-1] in {'jpg', 'png'}:
            return ['<image>\n']
        else:
            inputs.videos[index] = load_video_llava(inputs.videos[index])
            return ['<video>\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images or []
        videos = inputs.videos or []
        if len(videos) > 0:
            video_processor = self.processor.video_processor
            video_inputs = video_processor(videos, return_tensors='pt').to(self.model_info.torch_dtype)
            encoded['pixel_values_videos'] = video_inputs['pixel_values_videos']
        if len(images) > 0:
            image_processor = self.processor.image_processor
            image_inputs = image_processor(images, return_tensors='pt').to(self.model_info.torch_dtype)
            encoded['pixel_values'] = image_inputs['pixel_values']
            encoded['image_sizes'] = image_inputs['image_sizes']
        return encoded


register_template(
    TemplateMeta(
        MLLMTemplateType.llava_next_video_hf,
        prefix=['{{SYSTEM}} '],
        prompt=['USER: {{QUERY}} '],
        # the jinja opens the assistant segment once per response, not after every user message:
        # two consecutive user turns render two USER segments and a single ASSISTANT opener. The
        # trailing space belongs to the user segment, so consecutive users stay separated.
        response_opener=['ASSISTANT:'],
        chat_sep=[' '],
        # the jinja ends the last text segment with a space, no eos
        suffix=[' '],
        template_cls=LlavaVideoHfTemplate,
        auto_add_bos=True,
    ))


class Llava1_6HfTemplate(LlavaHfTemplate):

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        for b in batch:
            pixel_values = b.get('pixel_values')
            if pixel_values is not None:
                b['pixel_values'] = pixel_values.squeeze(0)  # 5d -> 4d
        return super()._data_collator_mm_data(batch)


@dataclass
class LlavaMistralTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['<s>[INST] '])
    prompt: Prompt = field(default_factory=lambda: ['{{QUERY}} [/INST]'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['</s>[INST] '])
    suffix: Prompt = field(default_factory=lambda: ['</s>'])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['<<SYS>>\n{{system}}\n<</SYS>>\n\n'])


@dataclass
class LlavaMistralHfTemplateMeta(TemplateMeta):
    # The llava-hf processor jinja writes every turn itself and has no add_generation_prompt
    # branch, so a prompt-final user turn renders no assistant opener.
    prefix: Prompt = field(default_factory=lambda: ['<s>'])
    prompt: Prompt = field(default_factory=lambda: ['[INST] {{QUERY}} [/INST]'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: [' '])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['</s> '])
    suffix: Prompt = field(default_factory=lambda: ['</s> '])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['<s><<SYS>>\n{{SYSTEM}}\n<</SYS>>\n\n'])
    opener_on_generation_prompt: bool = False


register_template(LlavaMistralHfTemplateMeta(MLLMTemplateType.llava1_6_mistral_hf, template_cls=Llava1_6HfTemplate))

register_template(
    # Same jinja as llava1_5_hf, but no '<s>' in the text: this tokenizer prepends bos itself,
    # and rendering the bos into the text would lose the first word's dummy prefix.
    TemplateMeta(
        MLLMTemplateType.llava1_6_vicuna_hf,
        prefix=[],
        prompt=['USER: {{QUERY}} '],
        response_opener=['ASSISTANT: '],
        chat_sep=[' '],
        suffix=[' '],
        default_system=None,
        system_prefix=['{{SYSTEM}} '],
        auto_add_bos=True,
        strip_opener_whitespace=True,
        template_cls=Llava1_6HfTemplate,
    ))


class LLava1_6YiHfTemplate(Llava1_6HfTemplate):

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index,
                    inputs: StdTemplateInputs) -> List[Context]:
        if self.mode == 'vllm':
            return [[64000], '\n']
        else:
            return super().replace_tag(media_type, index, inputs)


register_template(ChatmlTemplateMeta(
    MLLMTemplateType.llava1_6_yi_hf,
    template_cls=LLava1_6YiHfTemplate,
))


@dataclass
class Llama3LlavaNextTemplateMeta(Llama3TemplateMeta):
    # this jinja writes the header block as '<|end_header_id|>\n\n' and then '\n{text}', so every
    # turn opens with three newlines; the turn terminator stays the bare '<|eot_id|>'.
    prompt: Prompt = field(
        default_factory=lambda: ['<|start_header_id|>user<|end_header_id|>\n\n\n{{QUERY}}<|eot_id|>'])
    response_opener: Optional[Prompt] = field(
        default_factory=lambda: ['<|start_header_id|>assistant<|end_header_id|>\n\n\n'])
    system_prefix: Optional[Prompt] = field(
        default_factory=lambda:
        ['<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\n{{SYSTEM}}<|eot_id|>'])
    # the prompt-final opener is the jinja's own '<|end_header_id|>\n\n': one newline less
    strip_opener_whitespace: bool = True


register_template(
    Llama3LlavaNextTemplateMeta(
        MLLMTemplateType.llama3_llava_next_hf,
        template_cls=Llava1_6HfTemplate,
        agent_template=None,
    ))


@dataclass
class LlavaNextQwenTemplateMeta(QwenTemplateMeta):
    # Every block is '<|im_start|>{role}\n' + '\n{text}' + '<|im_end|>\n', so the terminator
    # is part of each turn; the prompt-final opener loses only the second of its two newlines.
    default_system: Optional[str] = None
    prompt: Prompt = field(default_factory=lambda: ['<|im_start|>user\n\n{{QUERY}}<|im_end|>\n'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['<|im_start|>assistant\n\n'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<|im_end|>\n'])
    suffix: Prompt = field(default_factory=lambda: ['<|im_end|>\n'])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['<|im_start|>system\n\n{{SYSTEM}}<|im_end|>\n'])
    strip_opener_whitespace: bool = True


register_template(
    LlavaNextQwenTemplateMeta(
        MLLMTemplateType.llava_next_qwen_hf, template_cls=Llava1_6HfTemplate, agent_template=None))


class LlavaOneVisionHfTemplate(Llava1_6HfTemplate):

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = Template._encode(self, inputs)
        images = inputs.images
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        idx_list = findall(input_ids, 151646)  # <image>
        processor = self.processor
        if images:
            image_processor = processor.image_processor
            image_inputs = image_processor(images, return_tensors='pt').to(self.model_info.torch_dtype)
            height, width = image_inputs['pixel_values'][0].shape[-2:]
            added_tokens_len = 0
            for idx, _pixel_v, image_size in zip(idx_list, image_inputs['pixel_values'], image_inputs['image_sizes']):
                if isinstance(image_size, torch.Tensor):
                    image_size = image_size.tolist()
                orig_height, orig_width = image_size
                num_image_tokens = processor._get_number_of_features(orig_height, orig_width, height, width)
                input_ids = (
                    input_ids[:added_tokens_len + idx] + [151646] * num_image_tokens
                    + input_ids[added_tokens_len + idx + 1:])
                if labels is not None:
                    labels = (
                        labels[:added_tokens_len + idx] + [-100] * num_image_tokens
                        + labels[added_tokens_len + idx + 1:])
                added_tokens_len += num_image_tokens - 1
            encoded['input_ids'] = input_ids
            encoded['labels'] = labels
            encoded['pixel_values'] = image_inputs['pixel_values']
            if 'image_sizes' in image_inputs:
                encoded['image_sizes'] = image_inputs['image_sizes']
        return encoded


@dataclass
class LlavaOneVisionTemplateMeta(QwenTemplateMeta):
    # Blocks are '<|im_start|>{role} \n{text}<|im_end|>' with no separator; the generation
    # prompt ends at '<|im_start|>assistant\n' -- a different opener, not a stripped one.
    default_system: Optional[str] = None
    prompt: Prompt = field(default_factory=lambda: ['<|im_start|>user \n{{QUERY}}<|im_end|>'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['<|im_start|>assistant \n'])
    generation_opener: Optional[Prompt] = field(default_factory=lambda: ['<|im_start|>assistant\n'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<|im_end|>'])
    suffix: Prompt = field(default_factory=lambda: ['<|im_end|>'])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['<|im_start|>system \n{{SYSTEM}}<|im_end|>'])


register_template(
    LlavaOneVisionTemplateMeta(
        MLLMTemplateType.llava_onevision_hf,
        template_cls=LlavaOneVisionHfTemplate,
        agent_template=None,
    ))


class LlavaLlama3_1HfTemplate(LlavaHfTemplate):
    # DaozeZhang
    system = ('You are a helpful language and vision assistant. '
              'You are able to understand the visual content that the user provides, '
              'and assist the user with a variety of tasks using natural language.')

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        if len(encoded['pixel_values'].shape) == 5:  # (1, num_patch, 3, H/W, W/H)
            encoded['pixel_values'] = torch.squeeze(encoded['pixel_values'], dim=0)  # (num_patch, 3, H/W, W/H)
        return encoded


register_template(
    Llama3TemplateMeta(
        MLLMTemplateType.llava_llama3_1_hf,
        default_system=LlavaLlama3_1HfTemplate.system,
        template_cls=LlavaLlama3_1HfTemplate,
        agent_template=None,
    ))


class LLavaLlama3HfTemplate(Template):
    # xtuner
    image_placeholder = ['<image>\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        raw_image = inputs.images
        if raw_image:
            pixel_values = self.processor.image_processor(raw_image, return_tensors='pt')['pixel_values']
            encoded['pixel_values'] = pixel_values.to(self.model_info.torch_dtype)
        return encoded


register_template(
    Llama3TemplateMeta(
        MLLMTemplateType.llava_llama3_hf,
        template_cls=LLavaLlama3HfTemplate,
        agent_template=None,
    ))


class LLavaTemplate(Template):
    skip_prompt = False
    use_model = True

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        return [[-200], '\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images or []
        image_sizes = [x.size for x in images]
        from llava.mm_utils import process_images

        model = self.model.model
        if not hasattr(model, 'vision_tower'):
            model = model.model
        image_processor = model.vision_tower.image_processor
        if images:
            images_tensor = process_images(images, image_processor, model.config)
            encoded['pixel_values'] = images_tensor.to(model.dtype).squeeze(0)
            encoded['image_sizes'] = image_sizes
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [row.pop('pixel_values') for row in batch if row.get('pixel_values') is not None]
        res = super()._data_collator_mm_data(batch)
        if images:
            res['images'] = images
            res['image_sizes'] = sum([row.pop('image_sizes') for row in batch if row.get('image_sizes') is not None],
                                     start=[])
        return res


register_template(LlavaMistralTemplateMeta(MLLMTemplateType.llava1_6_mistral, template_cls=LLavaTemplate))

register_template(ChatmlTemplateMeta(MLLMTemplateType.llava1_6_yi, template_cls=LLavaTemplate))

register_template(
    Llama3TemplateMeta(
        MLLMTemplateType.llama3_llava_next,
        template_cls=LLavaTemplate,
        default_system=('You are a helpful language and vision assistant. '
                        'You are able to understand the visual content that the user provides, '
                        'and assist the user with a variety of tasks using natural language.'),
        agent_template=None,
    ))

register_template(QwenTemplateMeta(MLLMTemplateType.llava_next_qwen, template_cls=LLavaTemplate, agent_template=None))


class LLavaOneVision1_5Template(Template):
    image_token_id = 151655
    video_token_id = 151656
    placeholder_tokens = ['<|image_pad|>', '<|video_pad|>']
    use_model = True
    support_padding_free = True

    def init_env_args(self):
        super().init_env_args()
        self.bbox_format = get_env_args('QWENVL_BBOX_FORMAT', str, 'legacy')

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        from qwen_vl_utils import fetch_image, fetch_video

        assert media_type in {'image', 'video'}
        if media_type == 'image':
            inputs.images[index] = fetch_image({'image': inputs.images[index]})
            if self.mode == 'lmdeploy':
                return ['<|vision_start|>', [-100], '<|vision_end|>']
            else:
                return ['<|vision_start|><|image_pad|><|vision_end|>']
        else:
            video = inputs.videos[index]
            video, video_kwargs = fetch_video({'video': video}, return_video_sample_fps=True)
            inputs.mm_processor_kwargs.setdefault('fps', []).append(video_kwargs)
            tokens = ['<|vision_start|><|video_pad|><|vision_end|>']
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
                idx_list = findall(input_ids, media_token)
                merge_length = processor.image_processor.merge_size**2

                def _get_new_tokens(i,
                                    media_grid_thw=media_grid_thw,
                                    merge_length=merge_length,
                                    media_token=media_token):
                    token_len = media_grid_thw[i].prod() // merge_length
                    return [media_token] * token_len

                input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                    _get_new_tokens)
                encoded.update(media_inputs)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs
        input_ids = inputs['input_ids']
        base_model = self.get_base_model(model)
        if hasattr(base_model.model, 'embed_tokens'):
            inputs_embeds = base_model.model.embed_tokens(input_ids)
        else:
            inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
        inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, model.visual, self.processor, model.config)
        return {'inputs_embeds': inputs_embeds}


register_template(
    QwenTemplateMeta(MLLMTemplateType.llava_onevision1_5, template_cls=LLavaOneVision1_5Template, agent_template=None))


class LLavaOneVision2Template(LLavaOneVision1_5Template):
    """Template for LLaVA-OneVision-2 (Qwen3 backbone + OneVision encoder).

    Extends v1.5 template. The only architectural difference is that v2's vision
    tower requires ``patch_positions`` (per-patch [t,h,w] indices in 2x2 block
    layout) to compute 3D RoPE, whereas v1.5 derives positions from ``grid_thw``
    alone.

    Inference: ``patch_positions`` is passed through to ``model.forward()``
        natively via ``pre_forward_hook``.
    Training: ``_post_encode`` calls ``visual(..., patch_positions=...)``
        manually, so we override ``_get_inputs_embeds_hf`` to inject it.
    """

    @staticmethod
    def _build_patch_positions(grid_thw: torch.Tensor, spatial_merge_size: int = 2) -> torch.Tensor:
        """Build block-layout [t,h,w] patch positions from grid_thw.

        Mirrors ``build_patch_positions`` from the model's
        ``video_processing_llava_onevision2`` module.
        """
        out = []
        for row in grid_thw:
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            h_coords = torch.arange(h, dtype=torch.int64).repeat_interleave(w).repeat(t)
            w_coords = torch.arange(w, dtype=torch.int64).repeat(h).repeat(t)
            t_coords = torch.arange(t, dtype=torch.int64).repeat_interleave(h * w)
            pp = torch.stack([t_coords, h_coords, w_coords], dim=1)
            if spatial_merge_size > 1:
                total = t * h * w
                indices = torch.arange(total).view(t, h, w)
                h_m, w_m = h // spatial_merge_size, w // spatial_merge_size
                indices = (
                    indices.view(t, h_m, spatial_merge_size, w_m,
                                 spatial_merge_size).permute(0, 1, 3, 2, 4).contiguous().view(total))
                pp = pp[indices]
            out.append(pp)
        return torch.cat(out, dim=0)

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        image_grid_thw = encoded.get('image_grid_thw')
        video_grid_thw = encoded.get('video_grid_thw')
        if image_grid_thw is not None or video_grid_thw is not None:
            sms = self.processor.image_processor.merge_size
            all_pp = []
            if image_grid_thw is not None:
                all_pp.append(self._build_patch_positions(image_grid_thw, sms))
            if video_grid_thw is not None:
                all_pp.append(self._build_patch_positions(video_grid_thw, sms))
            encoded['patch_positions'] = torch.cat(all_pp, dim=0)
        return encoded

    def _data_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
        res = self.fetch_inputs(batch, ['patch_positions'])
        if res.get('patch_positions'):
            res['patch_positions'] = torch.concat([v for v in res['patch_positions'] if v is not None])
        for b in batch:
            b.pop('patch_positions', None)
        res.update(super()._data_collator(batch, padding_to=padding_to))
        return res

    @staticmethod
    def _get_inputs_embeds_hf(inputs_embeds, inputs, visual, processor, config):
        """Override base method to pass patch_positions to visual().

        Also handles v2's visual output: returns BaseModelOutputWithPooling
        with last_hidden_state set and pooler_output=None, unlike v1.5 which
        returns a tensor or a ModelOutput with a meaningful pooler_output.
        """
        from PIL import Image

        from twinkle.utils import to_device

        input_ids = inputs['input_ids']
        pixel_values = inputs.get('pixel_values')
        pixel_values_videos = inputs.get('pixel_values_videos')
        image_grid_thw = inputs.get('image_grid_thw')
        video_grid_thw = inputs.get('video_grid_thw')
        patch_positions = inputs.get('patch_positions')
        dtype = visual.dtype

        if pixel_values is None and pixel_values_videos is None:  # plain-text
            images = [Image.new('RGB', (32, 32), (0, 0, 0))]
            media_inputs = processor.image_processor(images=images, return_tensors='pt')
            media_inputs = to_device(media_inputs, input_ids.device)
            pixel_values = media_inputs['pixel_values'].type(dtype)
            pp = LLavaOneVision2Template._build_patch_positions(media_inputs['image_grid_thw'],
                                                                processor.image_processor.merge_size)
            image_embeds = visual(pixel_values, grid_thw=media_inputs['image_grid_thw'], patch_positions=pp)
            if hasattr(image_embeds, 'last_hidden_state'):
                image_embeds = image_embeds.last_hidden_state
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
            mixed_embeds = visual(pixel_values_mixed, grid_thw=grid_thw, patch_positions=patch_positions)
            if hasattr(mixed_embeds, 'last_hidden_state'):
                mixed_embeds = mixed_embeds.last_hidden_state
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

            if image_embeds is not None:
                image_mask = (input_ids == config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                image_mask = image_mask.to(inputs_embeds.device)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if video_embeds is not None:
                video_mask = (input_ids == config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                video_mask = video_mask.to(inputs_embeds.device)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        return inputs_embeds


register_template(
    QwenTemplateMeta(MLLMTemplateType.llava_onevision2, template_cls=LLavaOneVision2Template, agent_template=None))
