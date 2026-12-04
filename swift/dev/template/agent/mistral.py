# Copyright (c) ModelScope Contributors. All rights reserved.
import re
from typing import List, Optional, Tuple, Union

import json

from ..utils import Prompt
from .base import BaseAgentTemplate
from .protocol import Function


class MistralAgentTemplate(BaseAgentTemplate):
    """Mistral 2512 wire format: ``[TOOL_CALLS]name[ARGS]{json}`` calls, tool results outside ``[INST]``."""

    tool_call_start = "[TOOL_CALLS]"
    # name up to [ARGS], arguments up to the next call, the turn's </s>, or the end of the response
    toolcall_pattern = r"\[TOOL_CALLS\]([^\n\[]+?)\[ARGS\](.*?)(?=\[TOOL_CALLS\]|</s>|$)"

    def get_toolcall(self, response: str) -> List[Function]:
        functions = []
        for match in re.finditer(self.toolcall_pattern, response, re.DOTALL):
            name, arguments = match.group(1).strip(), match.group(2).strip()
            if name:
                functions.append(Function(name=name, arguments=arguments or "{}"))
        if not functions:
            # compat react_en
            return super().get_toolcall(response)
        return functions

    def _format_tool_responses(
        self,
        assistant_content: str,
        tool_messages,
    ) -> Tuple[str, Prompt]:
        # One block per result, with no [INST] around it: the jinja emits it right after the
        # calling turn's </s>, and a user turn that follows opens its own [INST].
        return assistant_content, [
            f"[TOOL_RESULTS]{tool_message['content']}[/TOOL_RESULTS]" for tool_message in tool_messages
        ]

    def _format_tools(self, tools: List[Union[str, dict]], system: Optional[str] = None, user_message=None) -> str:
        # The jinja prints the tool list as ONE json array, right before the first user turn.
        specs = []
        for tool in tools:
            function = tool["function"]
            specs.append({
                "type": tool.get("type", "function"),
                "function": {
                    "name": function["name"],
                    "description": function.get("description") or "",
                    "parameters": function.get("parameters") or {},
                },
            })
        return f"{system or ''}[AVAILABLE_TOOLS]{json.dumps(specs, ensure_ascii=False)}[/AVAILABLE_TOOLS]"

    def _format_tool_calls(self, tool_call_messages):
        # One block per call: the name verbatim, the arguments as the caller wrote them (a str) or
        # serialized (a dict). The turn's </s> is NOT part of the block -- the encoder emits it as
        # the round separator, or as the response suffix when the call ends the sample.
        tool_calls = []
        for message in tool_call_messages:
            tool_call = self._raw_tool_call(message["content"])
            arguments = tool_call["arguments"]
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            tool_calls.append(f"[TOOL_CALLS]{tool_call['name']}[ARGS]{arguments or '{}'}")
        return "".join(tool_calls)
