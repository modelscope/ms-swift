# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
from typing import Any, Dict, List, Optional

from ..base import Template
from ..constant import MLLMTemplateType
from ..register import register_template
from ..template_inputs import StdTemplateInputs
from ..utils import Context, ContextType, findall
from .qwen import Qwen3_8Template, QwenTemplateMeta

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
        if not self.use_chat_template:
            Template._swift_prepare_inputs(self, inputs)
            return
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
        if not self.use_chat_template:
            return Template._swift_encode(self, inputs)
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

    def decode_generate_ids(self, generate_ids, **kwargs):
        response = super().decode_generate_ids(generate_ids, **kwargs)
        template_inputs = kwargs.get('template_inputs')
        messages = None if template_inputs is None else template_inputs.messages
        if (self.use_chat_template and kwargs.get('first_token', True) and isinstance(response, str)
                and (not messages or messages[-1]['role'] != 'assistant') and self._get_effort(template_inputs) != 'off'
                and not self._get_response_prefix(template_inputs)):
            # The base `decode_generate_ids` already prepends `thinking_prefix` whenever it is
            # non-empty; this template registers `default_enable_thinking=None`, so the prefix is
            # empty on the default path and the think opener has to be restored here instead.
            response = THINK_O + response
        return response


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.qwen4_moe,
        template_cls=Qwen4MoeTemplate,
        prefix=[],
        prompt=[],
        chat_sep=[],
        suffix=[],
        system_prefix=['{{SYSTEM}}'],
        default_system=None,
        agent_template='qwen4_moe',
        preserve_thinking=True,
        default_enable_thinking=None,
        thinking_prefix=THINK_O,
        non_thinking_prefix=THINK_O + THINK_C,
        is_thinking=True))
