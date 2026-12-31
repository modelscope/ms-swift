# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
from typing import Any, List, Optional, Union

from .base import BaseAgentTemplate
from .protocol import Function

# Text-level mirror of the parse regexes in the checkpoint's `encoding_qwen4.py`
# (`parse_assistant_response_ids`): parameter values are JSON-decoded when possible
# and kept verbatim otherwise (no stripping).
# The <tool_call> wrapper is optional: its opener/closer are single special tokens, and a decoder that
# strips special tokens (skip_special_tokens=True, e.g. the OpenAI chat surface) leaves the bare body.
_TOOLCALL_RE = re.compile(
    r'(?:<tool_call>\r?\n)?<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>(?:\r?\n</tool_call>)?',
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r'(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>',
    re.DOTALL,
)


class Qwen4MoeAgentTemplate(BaseAgentTemplate):
    """Response parsing and tool-schema rendering for qwen4_moe; the `_format_*`
    methods share the template module's constants so the prompt and standalone
    agent forms stay identical. Tool results render as bare content (no wrapper).
    """

    tool_call_start = '<tool_call>'

    def get_toolcall(self, response: str, tools: Optional[List[Any]] = None) -> List[Function]:
        functions = [self._parse_call(m) for m in _TOOLCALL_RE.finditer(response)]
        if not functions:
            return super().get_toolcall(response, tools)
        return functions

    @staticmethod
    def _parse_call(match: 're.Match') -> Function:
        arguments = {}
        for parameter in _PARAMETER_RE.finditer(match.group('body')):
            key, value = parameter.group('key'), parameter.group('value')
            try:
                arguments[key] = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                arguments[key] = value
        return Function(name=match.group('name'), arguments=arguments)

    def _format_tools(self, tools: List[Union[str, dict]], system: Optional[str] = None, user_message=None) -> str:
        from ..families.qwen import TOOL_CALL_C, TOOL_CALL_EXAMPLE, TOOLS_HEAD, TOOLS_TAIL
        tool_descs = [json.dumps(self.wrap_tool(tool), ensure_ascii=False) for tool in tools]
        tools_prompt = TOOLS_HEAD + '\n'.join(tool_descs) + '\n' + TOOLS_TAIL + TOOL_CALL_EXAMPLE + TOOL_CALL_C
        if system:
            tools_prompt = f'{system}\n\n{tools_prompt}'
        return tools_prompt

    def _format_tool_calls(self, tool_call_messages) -> str:
        from ..families.qwen import TOOL_CALL_C, TOOL_CALL_O, format_tool_call_body
        parts = []
        for message in tool_call_messages:
            tool_call = self._parse_tool_call(message['content'])
            parts.append(TOOL_CALL_O + '\n' + format_tool_call_body(tool_call['name'], tool_call['arguments'])
                         + TOOL_CALL_C)
        return ''.join(parts)
