# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
from typing import List

from .base import BaseAgentTemplate
from .protocol import Function


class Step3VLAgentTemplate(BaseAgentTemplate):
    """Step3-VL tool syntax: a `<tool_calls>` block of `<tool_call>` JSON objects, and a
    `<|im_start|>tool_response` turn carrying `<tool_response>` wrappers.

    Arguments are rendered as JSON, so their types survive the round trip and no schema-aware
    decoding is needed (`supports_tool_schema` stays off).
    """

    tool_call_start = '<tool_calls>'

    def get_toolcall(self, response: str) -> List[Function]:
        functions = []
        for body in re.findall(r'<tool_call>(.*?)</tool_call>', response, re.DOTALL):
            call = self._parse_json(body)
            if isinstance(call, dict) and 'name' in call and 'arguments' in call:
                functions.append(Function(name=call['name'], arguments=call['arguments']))
        if not functions:
            # compat react_en
            return super().get_toolcall(response)
        return functions

    _TOOLS_HEADER = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
                     'You are provided with function signatures within <tools></tools> XML tags:\n<tools>')
    _TOOLS_FOOTER = (
        '\n</tools>\n\nAlways adhere to this exact format for tool use:\n<tool_calls>\n<tool_call>\n'
        '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>\n{additional_tool_calls}'
        '</tool_calls>\n\nNote:\n- For each function call, return a json object with function name and '
        'arguments within <tool_call></tool_call> XML tags.\n- `<function-name>` must be an exact match to '
        'one of the available tools.\n- `<args-json-object>` must be valid JSON that strictly follows the '
        "tool's parameters schema.")

    def _format_tools(self, tools, system=None, user_message=None) -> str:
        declarations = ''.join('\n' + json.dumps(tool, sort_keys=True) for tool in tools)
        block = self._TOOLS_HEADER + declarations + self._TOOLS_FOOTER
        return f'{system}\n\n{block}' if system else block

    def _format_tool_calls(self, tool_call_messages) -> str:
        frames = []
        for message in tool_call_messages:
            tool_call = self._parse_tool_call(message['content'])
            arguments = tool_call['arguments']
            arguments = arguments if isinstance(arguments, str) else json.dumps(arguments, sort_keys=True)
            frames.append(
                f'<tool_call>\n{{"name": {json.dumps(tool_call["name"])}, "arguments": {arguments}}}\n</tool_call>')
        # the engine emits the turn separator (chat_sep) after the assistant response, so the
        # tool-call block must not close the turn itself or the separator renders twice.
        return '\n<tool_calls>' + ''.join('\n' + frame for frame in frames) + '\n</tool_calls>'

    def _format_tool_responses(self, assistant_content, tool_messages):
        if isinstance(assistant_content, list):
            last_content, res = self._format_tool_responses(assistant_content[-1], tool_messages)
            return assistant_content[:-1] + [last_content], res
        res = ['<|im_start|>tool_response']
        for message in tool_messages:
            content = message['content']
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            res += ['\n<tool_response>\n', content, '\n</tool_response>']
        # close the tool turn and open the assistant one; a user follow-up trims the opener
        res += ['<|im_end|>\n', '<|im_start|>assistant\n']
        return assistant_content, res
