# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from ..base import Template
from ..constant import LLMTemplateType, MLLMTemplateType
from ..inputs import StdTemplateInputs
from ..media import load_batch, load_video_cogvlm2, load_video_hf
from ..register import TemplateMeta, register_template
from ..runtime import get_env_args
from ..utils import Context, Prompt, Word, findall


@dataclass
class GLMTemplateMeta(TemplateMeta):
    auto_add_bos: bool = True


class GLM4Template(Template):

    def decode_generate_ids(self, *args, **kwargs):
        return super().decode_generate_ids(*args, **kwargs).lstrip('\n')


register_template(
    GLMTemplateMeta(
        LLMTemplateType.chatglm2,
        prefix=['{{SYSTEM}}'],
        prompt=['[Round {{ROUND1}}]\n\n问：{{QUERY}}\n\n答：'],
        chat_sep=['\n\n'],
    ))


@dataclass
class ChatGLM4TemplateMeta(GLMTemplateMeta):
    prefix: Prompt = field(default_factory=list)
    prompt: Prompt = field(default_factory=lambda: ['<|user|>\n{{QUERY}}'])
    chat_sep: Optional[Prompt] = field(default_factory=list)
    # the opener belongs to the assistant turn, not the query block: consecutive user messages
    # render their own query blocks and share one opener, the way the official jinja does
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['<|assistant|>\n'])
    # the official jinja ends the conversation right after the final response: no trailing marker
    suffix: Prompt = field(default_factory=list)
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['<|system|>\n{{SYSTEM}}'])

    agent_template: str = 'chatglm4'
    stop_words: List[Word] = field(default_factory=lambda: ['<|endoftext|>', '<|user|>', '<|observation|>'])


@dataclass
class GLM4TemplateMeta(ChatGLM4TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['[gMASK]<sop>'])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['[gMASK]<sop><|system|>\n{{SYSTEM}}'])
    agent_template: str = 'glm4'
    # this jinja omits the newline after the opener at the generation prompt but keeps it before
    # a response: strip it only when the opener is the last context of the prompt
    strip_opener_whitespace: bool = True


@dataclass
class GLM4_5TemplateMeta(GLM4TemplateMeta):
    agent_template: str = 'glm4_5'
    is_thinking: bool = True
    non_thinking_prefix: str = '<think></think>\n'
    history_thinking_prefix: str = '<think></think>\n'
    # the tool block already ends with the assistant opener, so the continuation renders none
    suppress_opener_after_tool: bool = True


class ChatGLM4VTemplate(Template):

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        if self.mode == 'vllm':
            return ['<|begin_of_image|><|endoftext|><|end_of_image|>']
        return [[-100]]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        idx_list = findall(input_ids, -100)
        if idx_list:
            idx = idx_list[0]
            image = inputs.images[0]
            placeholder = '<|begin_of_image|><|endoftext|><|end_of_image|>'
            placeholder_id = self._tokenize(placeholder)
            input_ids = input_ids[:idx] + placeholder_id + input_ids[idx + 1:]
            if labels is not None:
                labels = labels[:idx] + [-100] * len(placeholder_id) + labels[idx + 1:]
            messages = inputs.messages
            messages[0]['image'] = image
            inputs2: Dict[str, Any] = self.processor.apply_chat_template(messages, return_dict=True)
            encoded['pixel_values'] = inputs2['images']
        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['position_ids'] = list(range(len(input_ids)))
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [row.pop('pixel_values') for row in batch if row.get('pixel_values') is not None]
        res = super()._data_collator_mm_data(batch)
        if images:
            res['images'] = torch.concat(images)
        return res


class GLM4vPackingTemplateMixin:
    support_padding_free = True  # https://github.com/huggingface/transformers/issues/39685
    use_model = True

    def _get_position_ids(self, inputs: Dict[str, Any]):
        base_model = self.get_base_model(self._get_model())
        attention_mask = inputs.get('attention_mask_2d')
        if attention_mask is None:
            attention_mask = inputs.get('attention_mask')
        kwargs = {}
        input_ids = inputs['input_ids']
        get_rope_index = base_model.model.get_rope_index
        if 'mm_token_type_ids' in inspect.signature(get_rope_index).parameters:
            kwargs['mm_token_type_ids'] = self.create_mm_token_type_ids(input_ids)
        elif not self.is_training:
            return {}
        position_ids, _ = get_rope_index(
            input_ids,
            image_grid_thw=inputs.get('image_grid_thw'),
            video_grid_thw=inputs.get('video_grid_thw'),
            attention_mask=attention_mask,
            **kwargs,
        )
        return {'position_ids': self._concat_text_position_ids(position_ids)}

    def _patch_create_causal_mask(self, modeling_module):
        create_causal_mask = modeling_module.create_causal_mask

        def new_create_causal_mask(*args, **kwargs):
            position_ids = kwargs.get('position_ids')
            if position_ids is not None and position_ids.dim() == 3:
                kwargs['position_ids'] = None
            return create_causal_mask(*args, **kwargs)

        modeling_module.create_causal_mask = new_create_causal_mask


register_template(
    ChatGLM4TemplateMeta(MLLMTemplateType.chatglm4v, template_cls=ChatGLM4VTemplate, suffix=['<|endoftext|>']))

register_template(ChatGLM4TemplateMeta(LLMTemplateType.chatglm4, template_cls=GLM4Template))


class GLM4VTemplate(GLM4vPackingTemplateMixin, Template):
    begin_of_image_token = 151339
    end_of_image_token = 151340
    begin_of_video_token = 151341
    end_of_video_token = 151342
    placeholder_tokens = ['<|image|>', '<|video|>']

    def init_processor(self, processor) -> None:
        if processor is None:
            return
        super().init_processor(processor)
        if not getattr(GLM4VTemplate, '_patched', False) and self.padding_free:
            GLM4VTemplate._patched = True
            from transformers.models.glm4v import modeling_glm4v

            self._patch_create_causal_mask(modeling_glm4v)
        self.image_token = self._tokenize('<|image|>')[0]
        self.video_token = self._tokenize('<|video|>')[0]

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        # TODO: model video infer bug
        if self.mode == 'vllm':
            if media_type == 'image':
                return ['<|begin_of_image|><|image|><|end_of_image|>']
            elif media_type == 'video':
                return ['<|begin_of_video|><|video|><|end_of_video|>']
        assert media_type in ['image']
        if media_type == 'image':
            return [[-100]]
        elif media_type == 'video':
            return [[-200]]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:  # noqa: C901
        encoded = super()._encode(inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        image_idx_list = findall(input_ids, -100)
        video_idx_list = findall(input_ids, -200)
        if image_idx_list:
            images = inputs.images
            image_inputs = processor.image_processor(images=images, return_tensors='pt')
            encoded['pixel_values'] = image_inputs['pixel_values']
            encoded['image_grid_thw'] = image_grid_thw = image_inputs['image_grid_thw']
            merge_length = processor.image_processor.merge_size**2
            added_tokens_len = 0
            for i, idx in enumerate(image_idx_list):
                num_image_tokens = image_grid_thw[i].prod() // merge_length
                image_tokens = ([self.begin_of_image_token] + [self.image_token] * num_image_tokens
                                + [self.end_of_image_token])

                input_ids = input_ids[:added_tokens_len + idx] + image_tokens + input_ids[added_tokens_len + idx + 1:]
                if labels is not None:
                    labels = (
                        labels[:added_tokens_len + idx] + [-100] * len(image_tokens)
                        + labels[added_tokens_len + idx + 1:])
                added_tokens_len += len(image_tokens) - 1

        if video_idx_list:
            # TODO: model video infer bug
            assert len(video_idx_list) <= 1, (
                f'GLM4.1V model only support 1 video, but detected {len(video_idx_list)} <video> ')
            assert not image_idx_list, "GLM4.1V model doesn't support inputs containing both video and images"

            video_fnames = inputs.videos
            import numpy as np
            from transformers.image_utils import load_image
            from transformers.video_utils import load_video

            video_metadata = []
            videos = []
            for fname in video_fnames:
                if isinstance(fname, (list, tuple)) and isinstance(fname[0], str):
                    video = [np.array(load_image(image_fname)) for image_fname in fname]
                    # create a 4D video because `load_video` always returns a 4D array
                    video = np.stack(video)
                    metadata = None
                else:
                    video, metadata = load_video(fname)
                videos.append(video)
                video_metadata.append(metadata)
            videos = [videos]
            video_metadata = [video_metadata]

            videos_inputs = processor.video_processor(videos=videos, video_metadata=video_metadata, return_tensors='pt')
            encoded['pixel_values_videos'] = videos_inputs['pixel_values_videos']
            encoded['video_grid_thw'] = video_grid_thw = videos_inputs['video_grid_thw']
            timestamps = videos_inputs.pop('timestamps')
            num_frames = len(video_grid_thw)
            video_structure = [self.begin_of_video_token]
            if hasattr(timestamps, 'tolist'):
                timestamps_list = timestamps.tolist()[0]
            else:
                timestamps_list = timestamps[0] if isinstance(timestamps[0], list) else timestamps
            unique_timestamps = []
            for idx in range(0, len(timestamps_list)):
                unique_timestamps.append(timestamps_list[idx])
            selected_timestamps = unique_timestamps[:num_frames]
            while len(selected_timestamps) < num_frames:
                selected_timestamps.append(selected_timestamps[-1] if selected_timestamps else 0)
            merge_length = processor.video_processor.merge_size**2
            added_tokens_len = 0
            for frame_idx in range(num_frames):
                timestamp_sec = selected_timestamps[frame_idx]
                num_image_tokens = video_grid_thw[frame_idx].prod() // merge_length
                timestamp_sec_token = processor.tokenizer(str(timestamp_sec))['input_ids']
                frame_structure = ([self.begin_of_image_token] + [self.image_token] * num_image_tokens
                                   + [self.end_of_image_token] + timestamp_sec_token)
                video_structure += frame_structure
            video_structure += [self.end_of_video_token]

            for idx in video_idx_list:
                # BUG in GLM4.1V?: All video placeholder take same tokens
                # https://github.com/huggingface/transformers/blob/v4.53.0/src/transformers/models/glm4v/processing_glm4v.py#L165-L194  # noqa: E501
                input_ids = (
                    input_ids[:added_tokens_len + idx] + video_structure + input_ids[added_tokens_len + idx + 1:])
                if labels is not None:
                    labels = (
                        labels[:added_tokens_len + idx] + [-100] * len(video_structure)
                        + labels[added_tokens_len + idx + 1:])
                added_tokens_len += len(video_structure) - 1

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        # TODO: check video
        if not self.is_training:
            return inputs
        input_ids = inputs['input_ids']
        inputs_embeds = model.get_input_embeddings()(input_ids)
        inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, model.visual, self.processor, model.config)
        return {'inputs_embeds': inputs_embeds}


register_template(GLM4TemplateMeta(LLMTemplateType.glm4, template_cls=GLM4Template))


@dataclass
class GLM4vTemplateMeta(GLM4TemplateMeta):
    # this jinja keeps the newline after the opener even when the opener ends the prompt
    strip_opener_whitespace: bool = False


register_template(GLM4vTemplateMeta(MLLMTemplateType.glm4v, template_cls=GLM4VTemplate))


class GLM4_5Template(GLM4Template):

    def _get_response_suffix(self, response_message: Optional[Dict[str, Any]] = None) -> List[Context]:
        if (self.template_meta.template_type != LLMTemplateType.glm4_5 or not self.is_training
                or self.task_type != 'causal_lm' or not self.use_chat_template):
            return super()._get_response_suffix(response_message)
        # Only append to supervised text. Token-backed responses can carry their own per-token masks.
        if response_message is not None:
            content = response_message['content']
            if isinstance(content, list) and content:
                content = content[-1]
            if not isinstance(content, str):
                return []
            for key in ('loss', 'loss_scale'):
                value = response_message.get(key)
                if isinstance(value, list):
                    value = value[-1] if value else None
                if value is not None and value <= 0:
                    return []
        # Reuse the next user's opener between turns and teach the same stop token on the final answer.
        return ['<|user|>']

    def _jinja_encode(self, inputs: StdTemplateInputs):
        for message in inputs.messages:
            if (message['role'] == 'assistant' and isinstance(message['content'], str)
                    and message['content'].endswith('<|observation|>')):
                message['content'] = message['content'][:-len('<|observation|>')]
        return super()._jinja_encode(inputs)


register_template(GLM4_5TemplateMeta(LLMTemplateType.glm4_5, template_cls=GLM4_5Template, default_enable_thinking=True))


class GLM4_7Template(GLM4_5Template):

    def _swift_encode(self, inputs: StdTemplateInputs):
        # The jinja renders the full empty block only after the last user message; earlier
        # turns keep just the closing marker ('<think></think>' GLM5.1, '</think>' GLM4.7).
        history_block = self.template_meta.history_thinking_prefix
        final_block = (
            history_block if self._get_enable_thinking(inputs) is False else self.template_meta.non_thinking_prefix)
        # the merged tool turn carries the trailing user content, so it counts as a user position
        # for the jinja's last_user_index
        last_user = -1
        for i, message in enumerate(inputs.messages):
            if message['role'] == 'user' or message.get('_tool_user_followup'):
                last_user = i
        for i, message in enumerate(inputs.messages):
            if message['role'] == 'assistant':
                content = message.get('content')
                if isinstance(content, str) and not content.startswith(('<think>', '</think>')):
                    message['content'] = (history_block if i < last_user else final_block) + content
        return super()._swift_encode(inputs)

    def _get_response_prefix(self, inputs=None):
        # The generation prefill follows the official enable_thinking switch.
        explicit = None if inputs is None else inputs.chat_template_kwargs.get('response_prefix')
        if explicit is not None:
            return explicit
        if self.response_prefix is not None:
            return self.response_prefix
        if not self.use_chat_template:
            return ''
        if self._get_enable_thinking(inputs) is False:
            return self.template_meta.history_thinking_prefix
        return self.template_meta.thinking_prefix or None


@dataclass
class GLM4_7TemplateMeta(GLM4_5TemplateMeta):
    prompt: Prompt = field(default_factory=lambda: ['<|user|>{{QUERY}}'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['<|assistant|>'])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['[gMASK]<sop><|system|>{{SYSTEM}}'])

    thinking_prefix: str = '<think>'
    non_thinking_prefix: str = '</think>'
    history_thinking_prefix: str = '</think>'
    # the assistant continuation after tool outputs renders without the turn opener
    suppress_opener_after_tool: bool = True


register_template(
    GLM4_7TemplateMeta(
        LLMTemplateType.glm4_7, template_cls=GLM4_7Template, agent_template='glm4_7', default_enable_thinking=True))

register_template(
    GLM4_7TemplateMeta(
        LLMTemplateType.glm5_1,
        template_cls=GLM4_7Template,
        agent_template='glm5_1',
        # the end-of-turn empty block is full, but stripped history turns keep only '</think>'
        non_thinking_prefix='<think></think>',
        history_thinking_prefix='</think>',
        default_enable_thinking=True,
    ))


class GLM5_2Template(GLM4_7Template):

    def init_env_args(self):
        super().init_env_args()
        if not self._explicit_enable_thinking:
            # this generation thinks by default: the system leads with 'Reasoning Effort: Max'
            # and the generation prompt ends with the think opener
            self.enable_thinking = True
        # reasoning_effort: "max" or "high"
        self.reasoning_effort = get_env_args('reasoning_effort', str, 'max')
        self.chat_template_kwargs['reasoning_effort'] = self.reasoning_effort

    def _get_system(self, inputs):
        system = super()._get_system(inputs)
        reasoning_effort = inputs.chat_template_kwargs.get('reasoning_effort')
        if reasoning_effort is None:
            reasoning_effort = self.reasoning_effort
        if self._get_enable_thinking(inputs):
            effort_str = f'Reasoning Effort: {reasoning_effort.capitalize()}'
            if system:
                system = f'{effort_str}<|system|>{system}'
            else:
                system = effort_str
        return system


register_template(
    GLM4_7TemplateMeta(
        LLMTemplateType.glm5_2,
        template_cls=GLM5_2Template,
        agent_template='glm5_1',
        # this jinja renders the full empty block on every turn, history included
        non_thinking_prefix='<think></think>',
        history_thinking_prefix='<think></think>',
        default_enable_thinking=True,
    ))


class GLM5_3Template(GLM5_2Template):
    """GLM-5.3: same `GlmMoeDsa` weights layout as GLM-5.2, but its chat template moved on.

    * `Reasoning Effort:` lost its `enable_thinking` gate, and `reasoning_effort` now also
      accepts `'low'` on top of `'high'` / `'max'`.
    * `enable_thinking` disappeared from the template altogether -- the generation prompt is
      unconditionally the think opener, so there is no non-thinking mode left to select.
      `non_thinking_prefix` is still needed: it is what `_add_non_thinking_prefix` prepends to a
      history assistant turn carrying no reasoning, which the template renders as the think-close
      marker.
    * `clear_thinking` defaults to false, which keeps historical think blocks instead of
      stripping them as GLM-5.2 did.
    """

    def _get_enable_thinking(self, inputs=None):
        # `to_generate_template_meta` drops `force_thinking`, so keep the non-chat branch explicit.
        if not self.use_chat_template:
            return True
        return super()._get_enable_thinking(inputs)

    def _get_preserve_thinking(self, inputs=None):
        if self._get_chat_template_arg('preserve_thinking', inputs) is None and self.preserve_thinking is None:
            return True
        return super()._get_preserve_thinking(inputs)

    def _get_system(self, inputs):
        system = super(GLM5_2Template, self)._get_system(inputs)
        reasoning_effort = inputs.chat_template_kwargs.get('reasoning_effort')
        if reasoning_effort is None:
            reasoning_effort = self.reasoning_effort
        effort_str = f'Reasoning Effort: {reasoning_effort.capitalize()}'
        if system:
            system = f'{effort_str}<|system|>{system}'
        else:
            system = effort_str
        return system


register_template(
    GLM4_7TemplateMeta(
        LLMTemplateType.glm5_3,
        template_cls=GLM5_3Template,
        agent_template='glm5_1',
        non_thinking_prefix='<think></think>',
        history_thinking_prefix='<think></think>',
        force_thinking=True,
    ))


class GLM5_4Template(GLM5_3Template):
    """GLM-5.4 (``glm_loop``): GLM-5.3 chat semantics on the looped MRoPE text tower.

    Checked against the official ``chat_template.jinja`` of ``ZhipuAI/GLM-5.4-BF16``: for
    text-only messages the jinja is identical to GLM-5.3's (same reasoning-effort header, think
    blocks and tool XML). The only official change is multi-modal content emission
    (``<|begin_of_image|><|image|><|end_of_image|>`` etc.), which V1's text-only tower does not
    use yet.
    """
    support_padding_free = True


register_template(
    GLM4_7TemplateMeta(
        LLMTemplateType.glm5_4,
        template_cls=GLM5_4Template,
        agent_template='glm5_1',
        non_thinking_prefix='<think></think>',
        history_thinking_prefix='<think></think>',
        force_thinking=True,
    ))


class GLM4_5VTemplate(GLM4vPackingTemplateMixin, GLM4_5Template):
    placeholder_tokens = ['<|image|>', '<|video|>']

    def _swift_encode(self, inputs: StdTemplateInputs):
        # The jinja's else branch renders '\n<think></think>' ahead of every assistant content that
        # carries no reasoning -- history turns included, unlike the trailing-only 3.5 rule.
        for message in inputs.messages:
            content = message.get('content')
            assistant_text = message.get('role') == 'assistant' and isinstance(content, str)
            if assistant_text and not content.startswith(('<think>', '</think>')):
                # the response opener already ends with the newline the jinja prints before the block
                message['content'] = '<think></think>\n' + content
        return super()._swift_encode(inputs)

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        if media_type == 'image':
            return ['<|begin_of_image|><|image|><|end_of_image|>']
        elif media_type == 'video':
            return ['<|begin_of_video|><|video|><|end_of_video|>']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        input_ids = encoded['input_ids']
        for mm_type in ['image', 'video']:
            mm_token = f'<|{mm_type}|>'
            mm_token_id = self._tokenize(mm_token)[0]

            idx_list = findall(input_ids, mm_token_id)
            if idx_list:
                split_token = self._tokenize('\n')[0]
                mm_data = getattr(inputs, f'{mm_type}s')
                if mm_type == 'image':
                    kwargs = {'images': mm_data}
                else:
                    videos, video_metadata = load_video_hf(mm_data)
                    kwargs = {'videos': [videos], 'video_metadata': [video_metadata]}
                mm_inputs = self.processor(text='\n'.join([mm_token] * len(mm_data)), return_tensors='pt', **kwargs)
                splited_tokens = self._split_list(mm_inputs['input_ids'][0].tolist(), split_token)
                for key in ['input_ids', 'token_type_ids', 'attention_mask']:
                    mm_inputs.pop(key, None)
                input_ids, encoded['labels'], encoded['loss_scale'] = self._extend_tokens(
                    input_ids,
                    encoded['labels'],
                    encoded['loss_scale'],
                    idx_list,
                    lambda i, splited_tokens=splited_tokens: splited_tokens[i],
                )
                encoded.update(mm_inputs)
        encoded['input_ids'] = input_ids
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs
        input_ids = inputs['input_ids']
        base_model = self.get_base_model(model)
        inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
        inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, model.visual, self.processor, model.config)
        return {'inputs_embeds': inputs_embeds}

    def init_processor(self, processor) -> None:
        super().init_processor(processor)
        if not getattr(GLM4_5VTemplate, '_patched', False) and self.padding_free:
            GLM4_5VTemplate._patched = True
            from transformers.models.glm4v_moe import modeling_glm4v_moe

            self._patch_create_causal_mask(modeling_glm4v_moe)


@dataclass
class GLM4_5VTemplateMeta(GLM4_5TemplateMeta):
    # this jinja keeps the newline the template file ends with after the generation prompt
    strip_opener_whitespace: bool = False
    # the tool block already ends with the assistant opener, so the following turn renders
    # without a second one (same reason as GLM-4.7)
    suppress_opener_after_tool: bool = True


register_template(
    GLM4_5VTemplateMeta(MLLMTemplateType.glm4_5v, template_cls=GLM4_5VTemplate, default_enable_thinking=True))


class GLM5NextTemplate(GLM4_5VTemplate, GLM5_3Template):
    """GLM-5.3-Flash: GLM-4.5V vision tokens, GLM-5.3 chat semantics, NoPE text tower.

    Only the vision handling and `_get_position_ids` differ from GLM5_3Template.
    """

    def _swift_encode(self, inputs: StdTemplateInputs):
        # GLM-4.5V prepends a newline-terminated '<think></think>' to every reasoning-free
        # assistant turn; the GLM-5.3 jinja renders the bare block, which GLM4_7Template supplies.
        return GLM4_7Template._swift_encode(self, inputs)

    def _get_position_ids(self, inputs: Dict[str, Any]):
        # The text tower is NoPE (`qk_rope_head_dim=0`, `Glm5NextTextModel` passes
        # `position_embeddings=None`), so there is no `get_rope_index` to call. The stacked
        # `[text_pos, model_pos]` layout is still required: GLM4vPackingTemplateMixin
        # `_data_collator` slices row 0 off as `text_position_ids`, and
        # get_packed_seq_params derives `cu_seqlens` from its per-sample restarts. Without
        # it `packed_seq_params` is never built, and every fused mcore-bridge GLM-5.3 kernel
        # (Triton kpool indexer, TileLang SparseMLA) requires `cu_seqlens` -- the DSA layers
        # would silently fall back to an O(seq_len) python loop.
        input_ids = inputs['input_ids']
        position_ids = torch.arange(input_ids.shape[-1], device=input_ids.device)
        position_ids = position_ids[None, None].expand(1, input_ids.shape[0], -1)
        return {'position_ids': self._concat_text_position_ids(position_ids)}

    def init_processor(self, processor) -> None:
        # skip the GLM-4.5V causal-mask patch: the NoPE tower is not patched
        Template.init_processor(self, processor)


register_template(
    GLM4_7TemplateMeta(
        MLLMTemplateType.glm5_next,
        template_cls=GLM5NextTemplate,
        agent_template='glm5_1',
        non_thinking_prefix='<think></think>',
        history_thinking_prefix='<think></think>',
        force_thinking=True,
    ))

glm4z1rumination_system = (
    '你是一个专业的深度研究助手，通过提供的工具与模拟浏览器交互，来帮助用户完成深度信息调研和报告撰写任务。'
    '今年是 2025 年。\n\n'
    '<核心要求>\n'
    '- 首先分解用户请求，得到包含多个子要求的列表\n'
    '- 制定初始研究计划\n'
    '- 进行多轮迭代搜索和页面浏览（at least 10 function calls）：\n'
    '    * 根据已获得的信息调整研究计划和关键词\n'
    '    * 打开页面阅读，从发现的内容中识别新的关键概念/名词\n'
    '    * 从搜索结果中提取新的关键词继续搜索\n'
    '    * 访问并仔细阅读相关页面，识别新的关键概念/名词\n\n'
    '<重要配置>\n'
    '- 采用语言\n'
    '    * 搜索关键词：英文\n'
    '    * 思考：英文\n\n'
    '<可调用的工具列表>\n'
    '[{"name": "search", "description": "Execute a search query and return search results. '
    'Use this function when you need to find information about a specific topic.", '
    '"parameters": {"type": "object", "properties": {"query": {"type": "string", '
    '"description": "Search query string, use English words unless it is a proper name in Chinese"}}, '
    '"required": ["query"], "additionalProperties": false}}, '
    '{"name": "click", "description": "Click a link in the search results and navigate to the corresponding page. '
    'Use this function when you need to view detailed content of a specific search result.", '
    '"parameters": {"type": "object", "properties": {"link_id": {"type": "integer", '
    '"description": "The link ID to click (from the sequence number in search results)"}}, '
    '"required": ["link_id"], "additionalProperties": false}}, '
    '{"name": "open", "description": "Open a specific website. Get content from any website with its URL.", '
    '"parameters": {"type": "object", "properties": {"url": {"type": "string", '
    '"description": "The target website URL or domain"}}, "required": ["url"], "additionalProperties": false}}, '
    '{"name": "finish", "description": "Finish the task. '
    'Use this function when you have found the information you need.", '
    '"parameters": {"type": "object", "properties": {}, "additionalProperties": false}}]')


@dataclass
class GLM4Z1RuminationTemplateMeta(GLM4TemplateMeta):
    # The official jinja skips every system message (`if message.role != 'system'`) and always
    # renders its built-in research protocol prompt; its prefix also keeps the newline after sop.
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['[gMASK]<sop>\n<|system|>\n{{SYSTEM}}'])


class GLM4Z1RuminationTemplate(GLM4Template):

    def _get_current_round_start(self, messages) -> int:
        if not self.is_training:
            return len(messages)
        return super()._get_current_round_start(messages)

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        inputs.system = self.template_meta.default_system
        return inputs


register_template(
    GLM4Z1RuminationTemplateMeta(
        LLMTemplateType.glm4_z1_rumination,
        template_cls=GLM4Z1RuminationTemplate,
        default_system=glm4z1rumination_system,
        is_thinking=True,
        default_enable_thinking=True,
        force_thinking=True,
    ))

codegeex4_system = '你是一位智能编程助手，你叫CodeGeeX。你会为用户回答关于编程、代码、计算机方面的任何问题，并提供格式规范、可以执行、准确安全的代码，并在必要时提供详细的解释。'  # noqa: E501

register_template(ChatGLM4TemplateMeta(LLMTemplateType.codegeex4, default_system=codegeex4_system))

register_template(
    TemplateMeta(
        LLMTemplateType.longwriter_llama,
        ['[INST]'],
        ['{{QUERY}}[/INST]'],
        ['[INST]'],
        ['<|end_of_text|>'],
        system_prefix=['<<SYS>>\n{{SYSTEM}}\n<</SYS>>\n\n'],
    ))


class CogTemplate(Template):
    placeholder_tokens = ['<|reserved_special_token_0|>']

    use_model = True

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        return []

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        model = self.model
        image = inputs.images or []
        history_inputs = inputs.to_history()
        inputs2 = model.build_conversation_input_ids(
            self.processor, query=history_inputs['query'], history=history_inputs['history'], images=image)
        image_token_len = inputs2['token_type_ids'].sum().item()
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        encoded['token_type_ids'] = [0] + [1] * image_token_len + [0] * len(input_ids[1:])
        encoded['input_ids'] = input_ids[:1] + [self.processor.pad_token_id] * image_token_len + input_ids[1:]
        if labels is not None:
            encoded['labels'] = labels[:1] + [-100] * image_token_len + labels[1:]
        if len(image) > 0:
            encoded['pixel_values'] = [[img.to(dtype=self.model_info.torch_dtype)] for img in inputs2['images']]
            if 'cross_images' in inputs2:
                # is cogagent
                encoded['cross_images'] = [[cross_img.to(dtype=self.model_info.torch_dtype)]
                                           for cross_img in inputs2['cross_images']]
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [row.pop('pixel_values')[0] for row in batch if row.get('pixel_values') is not None]
        cross_images = [row.pop('cross_images')[0] for row in batch if row.get('cross_images') is not None]
        res = super()._data_collator_mm_data(batch)
        if images:
            res['images'] = images
        if cross_images:
            res['cross_images'] = cross_images
        return res


register_template(
    TemplateMeta(
        MLLMTemplateType.cogagent_chat,
        prefix=['<s>'],
        prompt=[' [INST] {{QUERY}} [/INST] '],
        chat_sep=[],
        suffix=['</s>'],
        template_cls=CogTemplate,
    ))

register_template(
    TemplateMeta(
        MLLMTemplateType.cogagent_vqa,
        prefix=['<s>'],
        prompt=['<EOI>Question: {{QUERY}} Answer:'],
        chat_sep=None,
        suffix=['</s>'],
        template_cls=CogTemplate,
    ))


@dataclass
class CogVLMTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: [['bos_token_id']])
    prompt: Prompt = field(default_factory=lambda: ['Question: {{QUERY}} Answer:'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['\n'])


register_template(CogVLMTemplateMeta(MLLMTemplateType.cogvlm, template_cls=CogTemplate))

register_template(CogVLMTemplateMeta(MLLMTemplateType.cogvlm2, template_cls=CogTemplate))


class Cog2VideoTemplate(CogTemplate):
    use_model = True

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        model = self.model
        encoded = super(CogTemplate, self)._encode(inputs)
        videos_path = inputs.videos or []
        video = load_batch(videos_path, load_video_cogvlm2)
        history_inputs = inputs.to_history()
        inputs2 = model.build_conversation_input_ids(
            self.processor,
            query=history_inputs['query'],
            history=history_inputs['history'],
            images=video,
            template_version='chat',
        )
        video_token_len = inputs2['token_type_ids'].sum().item()
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        encoded['token_type_ids'] = [0] + [1] * video_token_len + [0] * len(input_ids[1:])
        encoded['input_ids'] = input_ids[:1] + [self.processor.pad_token_id] * video_token_len + input_ids[1:]
        if labels is not None:
            encoded['labels'] = labels[:1] + [-100] * video_token_len + labels[1:]
        if len(video) > 0:
            dtype = model.dtype
            encoded['pixel_values'] = [[img.to(dtype=dtype)] for img in inputs2['images']]
        return encoded


register_template(CogVLMTemplateMeta(
    MLLMTemplateType.cogvlm2_video,
    template_cls=Cog2VideoTemplate,
))


class GLMEdgeVTemplate(Template):
    placeholder_tokens = ['<|begin_of_image|>']

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        return ['<|begin_of_image|>' * 578]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images
        if images:
            encoded['pixel_values'] = torch.tensor(self.processor(images).pixel_values)
        return encoded


register_template(
    ChatGLM4TemplateMeta(
        MLLMTemplateType.glm_edge_v,
        prompt=['<|user|>\n{{QUERY}}'],
        response_opener=['<|assistant|>\n'],
        # each turn opens with its own `<|user|>`, so no separator; the jinja stops after the response
        chat_sep=[],
        system_prefix=['<|system|>\n{{SYSTEM}}'],
        suffix=[],
        template_cls=GLMEdgeVTemplate,
    ))


class GLMOCRTemplate(Template):
    begin_of_image_token = 59256
    end_of_image_token = 59257
    placeholder_tokens = ['<|image|>']

    def _swift_encode(self, inputs: StdTemplateInputs):
        # Same else branch as GLM4.5V: an assistant turn without reasoning still opens with the
        # empty thinking block, history turns included.
        for message in inputs.messages:
            content = message.get('content')
            assistant_text = message.get('role') == 'assistant' and isinstance(content, str)
            if assistant_text and not content.startswith(('<think>', '</think>')):
                message['content'] = '<think></think>\n' + content
        return super()._swift_encode(inputs)

    def init_processor(self, processor) -> None:
        if processor is None:
            return
        super().init_processor(processor)
        self.image_token = self._tokenize('<|image|>')[0]

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type in ['image']
        if self.mode == 'vllm':
            return ['<|begin_of_image|><|image|><|end_of_image|>']
        return [[-100]]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        image_idx_list = findall(input_ids, -100)
        if image_idx_list:
            images = inputs.images
            image_inputs = processor.image_processor(images=images, return_tensors='pt')
            encoded['pixel_values'] = image_inputs['pixel_values']
            encoded['image_grid_thw'] = image_grid_thw = image_inputs['image_grid_thw']
            merge_length = processor.image_processor.merge_size**2
            added_tokens_len = 0
            for i, idx in enumerate(image_idx_list):
                num_image_tokens = image_grid_thw[i].prod() // merge_length
                image_tokens = ([self.begin_of_image_token] + [self.image_token] * num_image_tokens
                                + [self.end_of_image_token])

                input_ids = input_ids[:added_tokens_len + idx] + image_tokens + input_ids[added_tokens_len + idx + 1:]
                if labels is not None:
                    labels = (
                        labels[:added_tokens_len + idx] + [-100] * len(image_tokens)
                        + labels[added_tokens_len + idx + 1:])
                added_tokens_len += len(image_tokens) - 1

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs
        input_ids = inputs['input_ids']
        inputs_embeds = model.get_input_embeddings()(input_ids)
        inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, model.visual, self.processor, model.config)
        return {'inputs_embeds': inputs_embeds}


@dataclass
class GLMOCRTemplateMeta(GLM4TemplateMeta):
    # the jinja keeps the newline its source ends with after the generation prompt
    strip_opener_whitespace: bool = False
    # its tool block is already the GLM-4.5 one: '<tool_call>{name}' with <arg_key>/<arg_value>
    # pairs and '<tool_response>' wraps, not the legacy 'name\n{json}' + '<|assistant|>' form
    agent_template: str = 'glm_ocr'
    # the tool block ends with the opener, the following turn renders without a second one
    suppress_opener_after_tool: bool = True


register_template(GLMOCRTemplateMeta(
    MLLMTemplateType.glm_ocr,
    template_cls=GLMOCRTemplate,
))
