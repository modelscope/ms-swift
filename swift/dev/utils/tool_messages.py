# Copyright (c) ModelScope Contributors. All rights reserved.
"""OpenAI tool messages shared by dataset conversion and direct template inputs."""
import json
from typing import Any, Dict, List

TOOL_FIELDS = ('name', 'tool_call_id', 'toolset_name', 'namespace', 'caller', 'async', 'status', 'is_error')
_RESPONSE_CALLS = {'function_call', 'custom_tool_call'}
RESPONSE_ITEMS = _RESPONSE_CALLS | {'function_call_output', 'custom_tool_call_output'}
_RESPONSE_PARTS = {'input_text', 'output_text', 'input_image', 'input_file'}


def _tool_call(call: Dict[str, Any], *, parse_arguments: bool) -> Dict[str, Any]:
    """Keep free-form input opaque even when it happens to be valid JSON."""
    if call.get('type') in {'custom', 'custom_tool_call'}:
        custom = call.get('custom') or call
        payload = {'name': custom['name'], 'arguments': {'input': custom['input']}}
    else:
        function = call.get('function') or call
        arguments = function.get('arguments', {})
        # Direct Chat input must keep its original representation for the model's Jinja.
        # Datasets and Responses items map JSON arguments to the canonical object.
        if parse_arguments and isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass
        payload = {'name': function['name'], 'arguments': arguments}
    message = {'role': 'tool_call', 'content': payload}
    call_id = call.get('call_id') if call.get('type') in _RESPONSE_CALLS else call.get('id')
    if call_id is not None:
        message['tool_call_id'] = call_id
    return message


def _response_content(message: Dict[str, Any]) -> Dict[str, Any]:
    """Keep Responses image references with their placeholders until after parallel result alignment."""
    parts, images = [], []
    structured = False
    for part in message['content']:
        kind = part['type']
        if kind in {'input_text', 'output_text'}:
            parts.append(part['text'])
        elif kind == 'input_image' and part.get('image_url'):
            images.append(part['image_url'])
            parts.append('<image>')
        elif kind in {'input_image', 'input_file'} and (part.get('file_id') or part.get('file_url')):
            parts.append(json.dumps(part, ensure_ascii=False, separators=(',', ':')))
            structured = True
        else:
            raise ValueError(f'Unsupported Responses content part: {kind}. '
                             'Provide text, an image URL or a file reference.')
    result = {**message, 'content': ('\n' if structured else '').join(parts)}
    if images:
        result['images'] = images
    return result


def _response_item(item: Dict[str, Any], *, parse_arguments: bool) -> Dict[str, Any]:
    """Only call_id pairs a Responses output with a call. The item ID identifies the output itself."""
    if item['type'] in _RESPONSE_CALLS:
        message = _tool_call(item, parse_arguments=parse_arguments)
    else:
        message = {'role': 'tool_response', 'content': item['output']}
        if item.get('call_id') is not None:
            message['tool_call_id'] = item['call_id']
        if item.get('name'):
            message['name'] = item['name']
        if isinstance(item['output'], list):
            message = _response_content(message)
    for key in ('loss', 'loss_scale', 'namespace', 'caller', 'async', 'status'):
        if item.get(key) is not None:
            message[key] = item[key]
    return message


def _align_results(messages: List[Dict[str, Any]], calls: List[int]) -> None:
    """Only reorder complete batches from this expansion, before lifting per-result media."""
    for start, index in enumerate(calls):
        if start and calls[start - 1] == index - 1:
            continue
        end = index + 1
        while end < len(messages) and messages[end].get('role') == 'tool_call':
            end += 1
        ids = [m.get('tool_call_id') for m in messages[index:end]]
        if len(ids) < 2 or not all(ids) or len(set(ids)) != len(ids):
            continue
        stop = end
        while stop < len(messages) and messages[stop].get('role') in {'tool', 'tool_response'}:
            stop += 1
        results = {m.get('tool_call_id'): m for m in messages[end:stop]}
        if stop - end == len(ids) and results.keys() == set(ids):
            messages[end:stop] = [results[call_id] for call_id in ids]


def expand_openai_tools(messages: List[Dict[str, Any]], *, parse_arguments: bool = False) -> List[Dict[str, Any]]:
    """Expand Chat Completions and Responses items without mutating the caller's dialogue."""
    expanded = []
    call_indices = []
    for message in messages:
        role = message.get('role')
        content = message.get('content')
        if (role in {'user', 'assistant', 'system'} and isinstance(content, list) and content
                and isinstance(content[0], dict) and content[0].get('type') in _RESPONSE_PARTS):
            message = _response_content(message)
        if role is None and message.get('type') in RESPONSE_ITEMS:
            message = _response_item(message, parse_arguments=parse_arguments)
            if message['role'] == 'tool_call':
                call_indices.append(len(expanded))
        elif role == 'assistant' and (message.get('tool_calls') or message.get('function_call')):
            calls = message.get('tool_calls') or [message['function_call']]
            if message.get('content') or message.get('reasoning_content'):
                turn = {k: v for k, v in message.items() if k not in {'tool_calls', 'function_call'}}
                if turn.get('content') is None and turn.get('reasoning_content'):
                    turn['content'] = ''
                expanded.append(turn)
            for call in calls:
                tool = _tool_call(call, parse_arguments=parse_arguments)
                for key in ('loss', 'loss_scale'):
                    if key in message:
                        tool[key] = message[key]
                call_indices.append(len(expanded))
                expanded.append(tool)
            continue
        elif role == 'function':
            message = {**message, 'role': 'tool_response'}
        elif role in {'tool', 'tool_response'}:
            if isinstance(content, list) and content and all(
                    isinstance(p, dict) and p.get('type') == 'text' for p in content):
                message = {**message, 'content': ''.join(p['text'] for p in content)}
        expanded.append(message)
    _align_results(expanded, call_indices)
    return expanded
