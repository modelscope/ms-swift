# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
from typing import Any, List, Optional

from .base import BaseAgentTemplate
from .protocol import Function

END = '<|end_message|>'
END_SAMPLING = '<|content_model_end_sampling|>'
SYSTEM_HEADER = '<|message_system|>'
TOOL_HEADER = '<|message_tool|>'
MODEL_HEADER = '<|message_model|>'

MESSAGE_PATTERN = re.compile(rf'{re.escape(MODEL_HEADER)}([^<]*)<\|content_(thinking|text|invoke_tool_json)\|>')


def _reject_json_constant(value):
    raise ValueError(f'Non-finite JSON number: {value}')


def normalize_inkling_tool_arguments(arguments):
    if isinstance(arguments, str):
        arguments = json.loads(arguments, parse_constant=_reject_json_constant)
    if not isinstance(arguments, dict) or not BaseAgentTemplate._is_json_value(arguments):
        raise ValueError('Inkling tool-call arguments must be a JSON object with string keys.')
    json.dumps(arguments, allow_nan=False)
    return arguments


def iter_inkling_messages(response):
    decoder = json.JSONDecoder(parse_constant=_reject_json_constant)
    position = response.find(MODEL_HEADER)
    if position < 0:
        return
    while position < len(response):
        while response.startswith(END, position):
            position += len(END)
        match = MESSAGE_PATTERN.match(response, position)
        if match is None:
            return
        name, kind = match.group(1), match.group(2)
        start = match.end()
        if kind == 'invoke_tool_json':
            while start < len(response) and response[start].isspace():
                start += 1
            try:
                payload, finish = decoder.raw_decode(response, start)
            except (ValueError, json.JSONDecodeError):
                yield kind, name, None, False
                return
            while finish < len(response) and response[finish].isspace():
                finish += 1
            complete = response.startswith(END, finish)
        else:
            finish = response.find(END, start)
            complete = finish >= 0
            payload = response[start:finish] if complete else response[start:]
        yield kind, name, payload, complete
        if not complete:
            return
        position = finish + len(END)


class Inkling2LoopAgentTemplate(BaseAgentTemplate):

    #: A model message opens with the model header; the tool-call body follows the name as
    #: ``<|content_invoke_tool_json|>``. Declare the opening marker so the parser locates and
    #: cleans calls instead of inheriting the ReAct ``Action:`` default.
    tool_call_start = MODEL_HEADER

    def get_toolcall(self, response: str, tools: Optional[List[Any]] = None) -> List[Function]:
        functions = []
        for kind, name, payload, complete in iter_inkling_messages(response):
            if kind != 'invoke_tool_json' or not complete or not isinstance(payload, dict):
                continue
            if payload.get('name') != name:
                continue
            arguments = payload.get('args')
            if not isinstance(arguments, dict):
                continue
            try:
                arguments = normalize_inkling_tool_arguments(arguments)
            except ValueError:
                continue
            functions.append(Function(name=name, arguments=arguments))
        return functions

    def _format_tools(self, tools, system=None, user_message=None):
        specifications = []
        for tool in tools:
            tool = self._parse_json(tool)
            function = self.unwrap_tool(tool)
            specifications.append({
                'name': function['name'],
                'description': function.get('description') or '',
                'parameters': function.get('parameters') or {},
                'type': tool.get('type') or 'function',
            })
        declaration = json.dumps(
            specifications, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        return f'{SYSTEM_HEADER}tool_declare<|content_xml|>{declaration}{END}' + (system or '')

    def _format_tool_calls(self, tool_call_messages):
        parts = []
        for message in tool_call_messages:
            call = self._parse_json(message['content'])
            arguments = normalize_inkling_tool_arguments(call.get('arguments', {}))
            payload = json.dumps({'name': call['name'], 'args': arguments}, separators=(',', ':'), ensure_ascii=False)
            parts.append(f'{MODEL_HEADER}{call["name"]}<|content_invoke_tool_json|>{payload}{END}')
        return ''.join(parts) + END_SAMPLING

    def _format_tool_responses(self, assistant_content, tool_messages):
        parts = [
            f'{TOOL_HEADER}{message.get("name", "")}<|content_text|>{message["content"]}{END}'
            for message in tool_messages
        ]
        return assistant_content, parts
