# Copyright (c) ModelScope Contributors. All rights reserved.
import json

from ..base import Template
from ..constant import MLLMTemplateType
from ..register import TemplateMeta, register_template
from ..utils import ContextType

END = '<|end_message|>'
END_SAMPLING = '<|content_model_end_sampling|>'
IMAGE_TOKEN = '<|unused_200054|>'
SYSTEM_HEADER = '<|message_system|>'
USER_HEADER = '<|message_user|>'
TOOL_HEADER = '<|message_tool|>'
MODEL_HEADER = '<|message_model|>'
TOKEN_PLACEHOLDER = '\x00inkling_response_tokens\x00'
EFFORT_MAP = {'none': 0.0, 'minimal': 0.1, 'low': 0.2, 'medium': 0.7, 'high': 0.9, 'xhigh': 0.99, 'max': 0.99}


class Inkling2LoopTemplate(Template):
    """Swift-native serialization of the official Inkling chat format.

    Frames are written here instead of delegating to `processor.apply_chat_template`:
    the assistant frame (header + content frames + end token) is the generation unit,
    so it is handed to the encoder as one RESPONSE context and is fully supervised.
    """

    load_images = True
    # Only the Megatron path packs; the HF path is rejected below because eager attention takes a 4D mask.
    support_padding_free = True
    placeholder_tokens = [IMAGE_TOKEN]

    def _preprocess_inputs(self, inputs):
        if inputs.audios or inputs.videos:
            raise ValueError('Inkling-2-Mini accepts images and text, not audio or video.')
        if self.is_training and (self.padding_free or self.packing) and not self.use_megatron:
            raise ValueError('Transformers Inkling-2-Mini does not isolate packed short convolutions; '
                             'use padding_free=False and packing=False.')
        if inputs.messages:
            super()._preprocess_inputs(inputs)
        else:
            self._preprocess_tools(inputs)

    def _swift_prepare_inputs(self, inputs):
        # Messages are normalized and rendered in `_swift_encode`; do not let the generic
        # tool-call rewriting merge them into agent-template text first.
        return None

    def _effort(self, inputs):
        kwargs = {**self.chat_template_kwargs, **inputs.chat_template_kwargs}
        effort = kwargs.get('reasoning_effort', 0.9)
        if isinstance(effort, str):
            key = effort.strip()
            if key not in EFFORT_MAP:
                raise ValueError(f'Unknown reasoning_effort: {effort}')
            value = EFFORT_MAP[key]
        else:
            value = float(effort)
        if not 0.0 <= value <= 0.99:
            raise ValueError('reasoning_effort must be in [0.0, 0.99]')
        return '0' if value == 0.0 else str(value)

    def _tool_declare(self, inputs):
        if not inputs.tools:
            return None
        specifications = []
        for tool in inputs.tools:
            function = tool.get('function', tool)
            specifications.append({
                'description': function.get('description') or '',
                'name': function['name'],
                'parameters': function.get('parameters') or {},
                'type': tool.get('type') or 'function',
            })
        declaration = json.dumps(
            specifications, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        return f'{SYSTEM_HEADER}tool_declare<|content_xml|>{declaration}{END}'

    @staticmethod
    def _normalize_tool_call(call):
        from swift.agent_template.tml import normalize_inkling_tool_arguments

        function = call.get('function', call)
        arguments = normalize_inkling_tool_arguments(function.get('arguments', {}))
        return {**call, 'function': {**function, 'arguments': arguments}}

    def _normalize(self, messages):
        """Dataset / OpenAI message shapes -> flat user|tool|assistant frames."""
        frames, pending_calls = [], []
        for original in messages:
            message = dict(original)
            role = message['role']
            if role == 'system':
                continue
            if role == 'assistant' and message.get('content') is None and not message.get('tool_calls'):
                continue
            if role == 'tool_call':
                content = message['content']
                if isinstance(content, str):
                    content = json.loads(content)
                call = self._normalize_tool_call(content)
                # The canonical pipeline splits `tool_calls` into `tool_call` messages, so the
                # frame they belong to is simply the preceding assistant turn.
                if frames and frames[-1]['role'] == 'assistant':
                    frames[-1].setdefault('tool_calls', []).append(call)
                    pending_calls.append(call)
                    continue
                message = {**message, 'role': 'assistant', 'content': '', 'tool_calls': [call]}
                role = 'assistant'
            elif role == 'tool_response':
                message['role'] = role = 'tool'
            if message.get('tool_calls'):
                message['tool_calls'] = [self._normalize_tool_call(call) for call in message['tool_calls']]
                pending_calls.extend(message['tool_calls'])
            if role == 'tool' and pending_calls:
                name, call_id = message.get('name'), message.get('tool_call_id')
                if name is not None:
                    matched = next((call for call in pending_calls if call['function']['name'] == name), None)
                elif call_id is not None:
                    matched = next((call for call in pending_calls if call.get('id') == call_id), None)
                elif len(pending_calls) > 1:
                    raise ValueError('A tool message has neither `name` nor `tool_call_id` while several tool calls '
                                     'are pending; the answer cannot be attributed safely.')
                else:
                    matched = pending_calls[0]
                if matched is None and len(pending_calls) == 1:
                    # `from_dict` drops ids when splitting the calls; the only pending call applies.
                    matched = pending_calls[0]
                if matched is not None:
                    pending_calls.remove(matched)
                    if name is None:
                        message['name'] = matched['function']['name']
            frames.append(message)
        return frames

    def _assistant_frame(self, message):
        """Render the assistant frames; raw response ids go in through `TOKEN_PLACEHOLDER`."""
        header = MODEL_HEADER + (message.get('name') or '')
        parts = []
        # `reasoning_content` renders as its own frame (same place as the official template).
        reasoning = message.get('reasoning_content')
        if isinstance(reasoning, str) and reasoning:
            parts.append(f'{header}<|content_thinking|>{reasoning}{END}')
        content = message.get('content')
        token_ids = token_scales = None
        if isinstance(content, list) and content and isinstance(content[0], int):
            token_ids = content
        elif isinstance(content, dict) and 'token_ids' in content:
            token_ids, token_scales = content['token_ids'], content.get('loss_scale')
            if token_scales is not None and len(token_scales) != len(token_ids):
                raise ValueError('assistant token_ids and loss_scale must have the same length')
        if token_ids is not None:
            # The ids are the model's own output: they already carry the stop token, so no
            # synthesized frame terminator (appending one would break logprob alignment).
            parts.append(f'{header}<|content_text|>')
            parts.append(TOKEN_PLACEHOLDER)
        elif isinstance(content, str) and content:
            parts.append(f'{header}<|content_text|>{content}{END}')
        tool_calls = message.get('tool_calls') or []
        if tool_calls:
            agent = self.agent_template
            calls = []
            for call in tool_calls:
                function = call.get('function', call)
                payload = {'name': function['name'], 'arguments': function.get('arguments') or {}}
                calls.append({'role': 'tool_call', 'content': json.dumps(payload, ensure_ascii=False)})
            parts.append(agent._format_tool_calls(calls))
        elif token_ids is None:
            parts.append(END_SAMPLING)
        return parts, token_ids, token_scales

    def _query_frames(self, message):
        role = message['role']
        header = USER_HEADER if role == 'user' else TOOL_HEADER + (message.get('name') or '')
        frames = []
        content = message.get('content')
        if content is None:
            content = ''
        if isinstance(content, str):
            chunks = content.split('<image>')
            for index, text in enumerate(chunks):
                if text or (len(chunks) == 1 and role == 'user'):
                    frames.append(f'{header}<|content_text|>{text}{END}')
                if index < len(chunks) - 1:
                    frames.append(f'{header}<|content_image|>{IMAGE_TOKEN}{END}')
            return frames
        for part in content:
            if isinstance(part, str):
                frames.append(f'{header}<|content_text|>{part}{END}')
            elif part.get('type') in (None, 'text', 'input_text'):
                frames.append(f'{header}<|content_text|>{part.get("text") or ""}{END}')
            elif part.get('type') in ('image', 'input_image', 'image_url'):
                if role != 'user':
                    raise ValueError('Image content is only supported for user and tool messages')
                frames.append(f'{header}<|content_image|>{IMAGE_TOKEN}{END}')
            else:
                raise ValueError(f'Unsupported content part type: {part.get("type")}')
        return frames

    def _swift_encode(self, inputs):
        from copy import copy, deepcopy

        source = inputs.messages
        if inputs.images:
            # The raw snapshot predates `_add_default_tags`; apply the same tag placement to it so
            # the image frames land where the official renderer puts them.
            tagged = copy(inputs)
            tagged.messages = deepcopy(source)
            for message in tagged.messages:
                message.setdefault('content', None)
            self._add_default_tags(tagged)
            source = tagged.messages
        messages = self._normalize(source)
        contexts, types, payload = [], [], []

        def add(text, context_type=ContextType.OTHER):
            if text:
                contexts.append(text)
                types.append(context_type)

        add(self._tool_declare(inputs))
        if inputs.system is not None:
            add(f'{SYSTEM_HEADER}<|content_text|>{inputs.system}{END}')
        add(f'{SYSTEM_HEADER}<|content_text|>Thinking effort level: {self._effort(inputs)}{END}')
        query_message = None
        token_payloads = []
        for message in messages:
            if message['role'] != 'assistant':
                query_message = message
                for frame in self._query_frames(message):
                    add(frame)
                continue
            parts, token_ids, token_scales = self._assistant_frame(message)
            if token_ids is not None:
                token_payloads.append((list(token_ids), token_scales))
            frame = ''.join(parts)
            for part in parts:
                add(part, ContextType.RESPONSE)
            # `loss_scale` indexes messages as [query, response] pairs; feed it the rendered frame.
            payload.append({
                'role': query_message['role'] if query_message else 'user',
                'content': self._message_text(query_message)
            })
            payload.append({
                'role': 'assistant',
                'content': frame,
                'loss': message.get('loss'),
                'loss_scale': message.get('loss_scale'),
            })
        inputs.extra_kwargs['_inkling_text'] = ''.join(contexts)
        contexts, scales = self.loss_scale(contexts, types, payload, **inputs.extra_kwargs)
        if not token_payloads:
            return contexts, scales, 0
        # Put the raw response ids back where each placeholder stood; one scale per id.
        res_contexts, res_scales = [], []
        for context, scale in zip(contexts, scales):
            if context == TOKEN_PLACEHOLDER:
                ids, per_token = token_payloads.pop(0)
                res_contexts.append(ids)
                res_scales.extend(per_token if per_token is not None else [scale] * len(ids))
            else:
                res_contexts.append(context)
                res_scales.append(scale)
        if token_payloads:
            raise RuntimeError(f'{len(token_payloads)} response token block(s) were dropped by loss_scale')
        return res_contexts, res_scales, 0

    @staticmethod
    def _message_text(message):
        if message is None:
            return ''
        content = message.get('content')
        if isinstance(content, list):
            return ''.join(part.get('text', '') if isinstance(part, dict) else str(part) for part in content)
        return content or ''

    def _encode(self, inputs):
        encoded = super()._encode(inputs)
        if not inputs.images:
            return encoded
        text = inputs.extra_kwargs.get('_inkling_text')
        assert text is not None, 'image encoding requires the rendered text'
        processed = self.processor(text=[text], images=inputs.images, return_tensors='pt')
        ids, expanded = encoded['input_ids'], processed['input_ids'][0].tolist()
        result = {'input_ids': expanded}
        for key in ('pixel_values', 'image_grid_thw'):
            if key in processed:
                result[key] = processed[key]
        labels, scales = encoded.get('labels'), encoded.get('loss_scale')
        if labels is None:
            result['labels'] = None
            result['loss_scale'] = None
            return result
        has_scales = scales is not None
        new_labels, new_scales = [], ([] if has_scales else None)
        image_token = self.processor.image_token_id
        i = j = 0
        while i < len(ids):
            if ids[i] == image_token:
                while j < len(expanded) and expanded[j] == image_token:
                    new_labels.append(-100)
                    if has_scales:
                        new_scales.append(0.)
                    j += 1
                i += 1
                continue
            assert j < len(expanded) and expanded[j] == ids[i], (i, j, ids[i],
                                                                 expanded[j] if j < len(expanded) else None)
            new_labels.append(labels[i])
            if has_scales:
                new_scales.append(scales[i])
            i += 1
            j += 1
        assert j == len(expanded)
        result['labels'] = new_labels
        result['loss_scale'] = new_scales
        return result


register_template(
    TemplateMeta(
        MLLMTemplateType.inkling2_loop,
        prefix=[],
        prompt=[],
        chat_sep=[],
        suffix=[],
        template_cls=Inkling2LoopTemplate,
        agent_template='inkling2_loop',
    ))
