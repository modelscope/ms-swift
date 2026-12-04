# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
import sys
from typing import Any, Dict, List

from ..constant import MLLMTemplateType
from ..register import register_template
from ..template_inputs import StdTemplateInputs
from ..utils import findall
from .qwen import Qwen3_8Template, QwenTemplateMeta


class Qwen4MoeTemplate(Qwen3_8Template):
    # Rendering is owned by the checkpoint's official encoder (`encoding_qwen4.py`,
    # segment-based IR with a per-segment trainable contract), not by string hooks.
    # The base swift rendering path (`Template._encode` -> `_swift_prepare_inputs` /
    # `_swift_encode`) is bypassed entirely; only the multimodal machinery of the
    # Qwen3VL family (media fetch/expansion, mrope, PLE `_post_encode`) is reused.

    @property
    def _encoder_cls(self):
        # remote-code dynamic module of the checkpoint processor
        return sys.modules[type(self.processor).__module__].Qwen4ChatEncoder

    def _encode_for_mode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        # The encoder also owns the engine-mode prompt (unexpanded vision pads).
        return self._encode(inputs)

    @staticmethod
    def _split_media_tags(content):
        if not isinstance(content, str) or ('<image>' not in content and '<video>' not in content):
            return content
        parts = []
        for piece in re.split(r'(<image>|<video>)', content):
            if piece == '<image>':
                parts.append({'type': 'image'})
            elif piece == '<video>':
                parts.append({'type': 'video'})
            elif piece:
                parts.append({'type': 'text', 'text': piece})
        return parts

    def _reconstruct_messages(self, inputs: StdTemplateInputs) -> List[Dict[str, Any]]:
        # Inverse of the StdTemplateInputs normalization: rebuild OpenAI-style messages
        # for the official encoder. Tool calls are merged back without ids, so the
        # encoder's id-based tool-result reorder is a no-op and the vision-pad order
        # stays equal to the inputs.images/videos order.
        messages = []
        system = inputs.system
        if system is None:
            system = self.template_meta.default_system
        if system:
            content = inputs.system_parts if inputs.system_parts is not None else self._split_media_tags(system)
            messages.append({'role': 'system', 'content': content})
        for message in inputs.messages:
            role = message['role']
            content = message.get('content')
            if isinstance(content, list) and content and isinstance(content[0], int):
                raise ValueError('qwen4_moe renders from text via the official encoder; '
                                 f'token-backed content is not supported. message: {message}')
            if role == 'tool_call':
                tool_call = json.loads(content) if isinstance(content, str) else content
                if messages and messages[-1]['role'] == 'assistant':
                    target = messages[-1]
                else:
                    target = {'role': 'assistant', 'content': None}
                    messages.append(target)
                target.setdefault('tool_calls', []).append({
                    'type': 'function',
                    'function': {
                        'name': tool_call['name'],
                        'arguments': tool_call.get('arguments'),
                    },
                })
                if 'loss' in message:
                    target.setdefault('loss', message['loss'])
                continue
            new_message = {'role': role, 'content': self._split_media_tags(content)}
            if role == 'assistant':
                if 'reasoning_content' in message:
                    new_message['reasoning_content'] = message['reasoning_content']
                elif isinstance(content, str) and content.startswith('<think>') and '</think>' in content:
                    reasoning, _, rest = content.partition('</think>')
                    new_message['reasoning_content'] = reasoning[len('<think>'):]
                    new_message['content'] = rest.lstrip('\n')
                if 'loss' in message:
                    new_message['loss'] = message['loss']
            messages.append(new_message)
        return messages

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        if inputs.audios:
            raise ValueError('qwen4_moe does not support audio inputs.')
        if self.is_training and self._loss_scale != 'default':
            raise ValueError('qwen4_moe only supports the default loss_scale '
                             '(the official encoder trainable contract).')
        for message in inputs.messages:
            if 'loss_scale' in message:
                raise ValueError('qwen4_moe does not support per-message loss_scale weights.')
            if 'loss' in message and message['role'] not in {'assistant', 'tool_call'}:
                raise ValueError('qwen4_moe only supports loss=False on assistant messages.')
        messages = self._reconstruct_messages(inputs)
        # Media fetch side effects only (resized PIL images / sampled video tensors +
        # video_metadata); the returned token strings are ignored, the encoder renders pads.
        for i in range(len(inputs.images)):
            self.replace_tag('image', i, inputs)
        for i in range(len(inputs.videos)):
            self.replace_tag('video', i, inputs)
        encoder = self._encoder_cls(self.tokenizer)
        add_generation_prompt = not self.is_training and (not messages or messages[-1]['role'] != 'assistant')
        segments = encoder.encode(
            messages,
            inputs.tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=self._get_enable_thinking(inputs),
            reasoning_effort=self._get_chat_template_arg('reasoning_effort', inputs),
            preserve_thinking=self._get_preserve_thinking(inputs))
        input_ids, labels = [], []
        spans = []
        start = None
        for segment in segments:
            tokens = self.tokenizer.tokenize_segment(segment.text, allow_special=segment.allow_special)
            if segment.tag == 'asst/role' and segment.text == '<|im_start|>assistant\n':
                start = len(input_ids)
            input_ids += tokens
            labels += tokens if segment.trainable else [-100] * len(tokens)
            if segment.tag == 'asst/role' and segment.text == '\n' and start is not None:
                spans.append((start, len(input_ids)))
                start = None
        assistant_messages = [message for message in messages if message['role'] == 'assistant']
        assert len(spans) == len(assistant_messages), f'{len(spans)} vs {len(assistant_messages)}'
        for (start, end), message in zip(spans, assistant_messages):
            if 'loss' in message and not message['loss']:
                labels[start:end] = [-100] * (end - start)
        encoded = {'input_ids': input_ids, 'labels': labels}
        if self.mode in {'vllm', 'lmdeploy', 'sglang'}:
            # engines expand the single vision pads themselves
            keys = ['images', 'videos']
            if self.mode == 'vllm':
                keys.append('mm_processor_kwargs')
            for key in keys:
                value = getattr(inputs, key)
                if value:
                    encoded[key] = value
        else:
            processor = self.processor
            mm_mask = [False] * len(input_ids)
            if inputs.images:
                media_inputs = processor.image_processor(images=inputs.images, return_tensors='pt', do_resize=False)
                media_grid_thw = media_inputs['image_grid_thw']
                merge_length = processor.image_processor.merge_size**2
                idx_list = findall(input_ids, self.image_token_id)

                def _get_new_tokens(i):
                    return [self.image_token_id] * (media_grid_thw[i].prod() // merge_length)

                input_ids, labels, _, mm_mask = self._extend_tokens(
                    input_ids, labels, None, idx_list, _get_new_tokens, mm_mask=mm_mask)
                encoded.update(media_inputs)
            if inputs.videos:
                # Same expansion path as the official processor.__call__: per-frame
                # timestamps + vision delimiters, spliced in token space.
                kwargs = {
                    **inputs.mm_processor_kwargs, 'do_resize': False,
                    'return_metadata': True,
                    'return_tensors': 'pt'
                }
                media_inputs, video_repls = processor._process_videos(inputs.videos, **kwargs)
                media_inputs.pop('video_metadata', None)
                idx_list = findall(input_ids, self.video_token_id)

                def _get_new_tokens(i):
                    return self.tokenizer.tokenize_segment(video_repls[i], allow_special=True)

                input_ids, labels, _, mm_mask = self._extend_tokens(
                    input_ids, labels, None, idx_list, _get_new_tokens, mm_mask=mm_mask)
                encoded.update(media_inputs)
            encoded['input_ids'] = input_ids
            encoded['labels'] = labels
            if self.requires_mm_token_type_ids and any(mm_mask):
                encoded['mm_token_type_ids'] = self.create_mm_token_type_ids(input_ids, mm_mask)
        if encoded['labels'] is not None:
            encoded['labels'][0] = -100
        if not self.is_training:
            encoded['labels'] = None
        return encoded

    def decode_generate_ids(self, generate_ids, **kwargs):
        response = super().decode_generate_ids(generate_ids, **kwargs)
        if kwargs.get('first_token', True) and isinstance(response, str):
            template_inputs = kwargs.get('template_inputs')
            messages = None if template_inputs is None else template_inputs.messages
            if not messages or messages[-1]['role'] != 'assistant':
                # The generation prompt ends with the think opener; restore the inline
                # think convention so the response round-trips into history.
                effort = self._encoder_cls.normalize_thinking_controls(
                    self._get_enable_thinking(template_inputs),
                    self._get_chat_template_arg('reasoning_effort', template_inputs))
                if effort != 'off':
                    response = '<think>' + response
        return response


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen4_moe,
        template_cls=Qwen4MoeTemplate,
        prefix=[],
        prompt=[],
        chat_sep=[],
        suffix=['<|im_end|>'],
        # declares support_system only; the encoder renders the system turn
        system_prefix=['{{SYSTEM}}'],
        default_system=None,
        stop_words=['<|im_end|>'],
        agent_template='qwen4_moe',
        preserve_thinking=True,
        default_enable_thinking=None,
        is_thinking=True))
