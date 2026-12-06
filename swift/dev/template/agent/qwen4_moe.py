# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
from typing import Any, List, Optional, Union

from .base import BaseAgentTemplate
from .protocol import Function

# Text-level mirror of the parse regexes in the checkpoint's `encoding_qwen4.py`
# (`parse_assistant_response_ids`): parameter values are JSON-decoded when possible
# and kept verbatim otherwise (no stripping).
_TOOLCALL_RE = re.compile(
    r'<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>',
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r'(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>',
    re.DOTALL,
)


class Qwen4MoeAgentTemplate(BaseAgentTemplate):
    """Response parsing and tool-schema rendering for qwen4_moe. Prompt rendering in the
    template path is owned by the checkpoint encoder (`encoding_qwen4.py`); the
    `_format_*` methods mirror its official forms for standalone agent use. Tool
    results render as bare content (no wrapper), so the base response handling applies.
    """

    tool_call_start = "<tool_call>"

    def get_toolcall(self, response: str, tools: Optional[List[Any]] = None) -> List[Function]:
        functions = []
        for match in _TOOLCALL_RE.finditer(response):
            arguments = {}
            for parameter in _PARAMETER_RE.finditer(match.group('body')):
                key, value = parameter.group('key'), parameter.group('value')
                try:
                    arguments[key] = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    arguments[key] = value
            functions.append(Function(name=match.group('name'), arguments=arguments))
        if not functions:
            return super().get_toolcall(response, tools)
        return functions

    def _format_tools(self, tools: List[Union[str, dict]], system: Optional[str] = None, user_message=None) -> str:
        tool_descs = [json.dumps(self.wrap_tool(tool), ensure_ascii=False) for tool in tools]
        tools_prompt = ('# Tools\n\n'
                        'You may call one or more functions to assist with the user query.\n\n'
                        'You are provided with function signatures within <tools></tools> XML tags:\n'
                        '<tools>\n' + '\n'.join(tool_descs) + '\n</tools>\n\n'
                        'If you choose to call a function, use exactly this format:\n'
                        '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n'
                        '{parameter-value}\n</parameter>\n</function>\n</tool_call>')
        if system:
            tools_prompt = f'{system}\n\n{tools_prompt}'
        return tools_prompt

    def _format_tool_calls(self, tool_call_messages) -> str:
        parts = []
        for message in tool_call_messages:
            tool_call = self._parse_tool_call(message['content'])
            arguments = tool_call['arguments']
            if isinstance(arguments, dict):
                pairs = list(arguments.items())
            elif isinstance(arguments, list):
                pairs = [pair for item in arguments if isinstance(item, dict) for pair in item.items()]
            else:
                pairs = []
            body = [f'<function={tool_call["name"]}>\n']
            for key, value in pairs:
                value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                body.append(f'<parameter={key}>\n{value}\n</parameter>\n')
            body.append('</function>\n')
            parts.append('<tool_call>\n' + ''.join(body) + '</tool_call>')
        return ''.join(parts)
