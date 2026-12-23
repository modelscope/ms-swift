# Copyright (c) ModelScope Contributors. All rights reserved.
import json
from typing import List, Optional, Union

from .qwen3_coder import Qwen3_5AgentTemplate

TOOL_CALL_FORMAT = (
    '\n\nFor each function call, output the function name and arguments within the following XML format:\n'
    '<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n'
    '<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n'
    '</parameter>\n</function>\n</tool_call>')


class NanbeigeAgentTemplate(Qwen3_5AgentTemplate):
    """Tools block and XML calls from Nanbeige's official chat template."""

    def _tools_block(self, tools: List[Union[str, dict]]) -> str:
        tool_descs = [json.dumps(self.wrap_tool(tool), ensure_ascii=False) for tool in tools]
        return ('# Tools\n\n'
                'You may call one or more functions to assist with the user query.\n\n'
                'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n'
                + '\n'.join(tool_descs) + '\n</tools>' + TOOL_CALL_FORMAT)

    def _format_tools(self, tools: List[Union[str, dict]], system: Optional[str] = None, user_message=None) -> str:
        block = self._tools_block(tools)
        return f'{system}\n\n{block}' if system else block

    def _format_tool_calls(self, tool_call_messages) -> str:
        tool_calls = []
        for message in tool_call_messages:
            tool_call = self._parse_json(message['content'])
            arguments = tool_call.get('arguments', tool_call.get('parameters')) or {}
            if isinstance(arguments, str):
                arguments = self._parse_json(arguments) or {}
            block = [f'<tool_call>\n<function={tool_call["name"]}>']
            for name, value in arguments.items():
                value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                block.append(f'\n<parameter={name}>\n{value}\n</parameter>')
            block.append('\n</function>\n</tool_call>')
            tool_calls.append(''.join(block))
        return self._get_tool_calls(tool_calls)
