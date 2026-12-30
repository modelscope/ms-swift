# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Agent template module for handling tool calling and function execution.

This module provides base classes and utilities for creating agent templates
that support tool calling in conversational AI systems. It includes support
for various agent formats like ReAct, function calling, and parallel execution.
"""
import ast
import json
import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

from swift.infer_engine import Function
from swift.template import Prompt, split_str_parts_by


@dataclass
class AgentKeyword:
    action: str = 'Action:'
    action_input: str = 'Action Input:'
    observation: str = 'Observation:'


@dataclass
class ToolDesc:
    name_for_model: str
    name_for_human: str
    description_for_model: str
    parameters: str
    args_format: str


class ReactCompatMixin:
    """
    Mixin class providing ReAct-style agent compatibility.

    This mixin handles parsing and formatting of tool calls in the ReAct format,
    where actions and inputs are marked with specific keywords in the text.
    """
    keyword = AgentKeyword()

    @staticmethod
    def _split_action_action_input(response: str, keyword: AgentKeyword) -> List[Function]:
        agent_parts = split_str_parts_by(response, list(asdict(keyword).values()))
        functions = []
        action_content = None

        for part in agent_parts:
            key, content = part['key'].lower(), part['content']
            if action_content is None and key == keyword.action.lower():
                action_content = content
            elif action_content is not None and key == keyword.action_input.lower():
                functions.append(Function(name=action_content, arguments=content))
                action_content = None

        return functions

    def get_toolcall(self, response: str) -> List[Function]:
        """
        Extract tool calls from an agent response.

        Args:
            response: The agent's response text.

        Returns:
            List of Function objects representing tool calls.
        """
        functions = self._split_action_action_input(response, self.keyword)
        if len(functions) == 0 and self.keyword != ReactCompatMixin.keyword:
            # compat react
            functions = self._split_action_action_input(response, ReactCompatMixin.keyword)
        return functions

    def _format_tool_responses(
        self,
        assistant_content: Union[str, List[str]],
        tool_messages,
    ) -> Tuple[Union[str, List[str]], 'Prompt']:
        """
        Format tool execution results into the conversation.

        Args:
            assistant_content: The assistant's message containing tool calls. A list when consecutive
                assistant messages (e.g. text followed by tool calls) were merged into segments.
            tool_messages: List of tool execution result messages.

        Returns:
            Tuple of (formatted assistant content, formatted tool responses).
        """
        assert len(tool_messages) > 0
        if isinstance(assistant_content, list):
            # Keep merged assistant segments aligned with their loss/loss_scale entries.
            last_content, res = self._format_tool_responses(assistant_content[-1], tool_messages)
            return assistant_content[:-1] + [last_content], res
        with_action = self.keyword.action in assistant_content and self.keyword.action_input in assistant_content
        if with_action:
            if not assistant_content.endswith(self.keyword.observation):
                if not assistant_content.endswith('\n'):
                    assistant_content += '\n'
                assistant_content += self.keyword.observation
            res = []
            for i, tool_message in enumerate(tool_messages):
                if i > 0:
                    res.append(self.keyword.observation)
                tool_content = tool_message['content']
                res.append(tool_content)
                if not tool_content.endswith('\n'):
                    res.append('\n')
        else:
            res = []
            for tool_message in tool_messages:
                res.append(tool_message['content'])
        return assistant_content, res

    def _format_react_standalone_tool_responses(self, tool_messages) -> 'Prompt':
        assert len(tool_messages) > 0
        res = []
        for tool_message in tool_messages:
            tool_content = tool_message['content']
            res.extend(['\n', self.keyword.observation, '\n', tool_content])
        return res

    def _format_standalone_tool_responses(self, tool_messages) -> 'Prompt':
        """Format observations that do not follow an assistant tool call."""
        raise NotImplementedError(
            f'Agent template {self.__class__.__name__} does not support standalone tool responses.')

    @staticmethod
    def _parse_tool_call(content) -> Dict[str, Any]:
        obj = BaseAgentTemplate._parse_json(content)
        name = obj['name']
        arguments = obj.get('arguments')
        if arguments is None:
            arguments = obj.get('parameters')
        arguments = BaseAgentTemplate._parse_json(arguments)
        assert arguments is not None, f'content: {content}'
        return {'name': name, 'arguments': arguments}

    def _format_tool_calls(self, tool_call_messages) -> str:
        """
        Format tool call messages into ReAct format.

        Args:
            tool_call_messages: List of messages containing tool call information.

        Returns:
            Formatted string with Action, Action Input, and Observation markers.
        """
        # -> assistant_content
        tool_calls = []
        for message in tool_call_messages:
            tool_call = self._parse_tool_call(message['content'])
            tool_calls.append(f'{self.keyword.action} {tool_call["name"]}\n'
                              f'{self.keyword.action_input} {tool_call["arguments"]}\n')
        tool_calls.append(self.keyword.observation)
        return ''.join(tool_calls)


class BaseAgentTemplate(ReactCompatMixin, ABC):
    """
    Abstract base class for agent templates.

    This class provides common functionality for parsing and formatting tools,
    as well as handling tool calls in different formats. Subclasses must
    implement the following methods to define their specific behavior:
    - `_format_tools`: Format tool definitions for the prompt
    - `_format_tool_calls`: Format tool call messages
    - `_format_tool_responses`: Format tool execution results
    - `get_toolcall`: Extract tool calls from agent responses
    """

    #: Whether the merged turn must write the ReAct observation marker itself.
    uses_react_tool_responses = False

    def _append_user_turns(self, tool_content, user_messages) -> Optional['Prompt']:
        """Append user turns after already-rendered tool content, closing every round."""
        prompt = ''.join(self.template_meta.prompt)
        if '{{QUERY}}' not in prompt:
            return None
        prefix, suffix = prompt.split('{{QUERY}}', 1)
        chat_sep = ''.join(self.template_meta.chat_sep or [])
        if len(user_messages) > 1 and not chat_sep:
            return None
        res = list(tool_content)
        if chat_sep and (not res or not (isinstance(res[-1], str) and res[-1].endswith(chat_sep))):
            res.append(chat_sep)
        for i, message in enumerate(user_messages):
            res.append(prefix + message['content'])
            res.append(suffix if i == len(user_messages) - 1 else chat_sep)
        return res

    def _format_tool_user_followup(self, tool_messages, user_messages) -> Optional['Prompt']:
        """Append user turns after the tool round, keeping that round's terminator.

        `suffix` is usually `<turn terminator><assistant start>`; only the assistant part is
        moved to the end of the last user turn, so every round stays closed.
        """
        prompt = ''.join(self.template_meta.prompt)
        if '{{QUERY}}' not in prompt:
            return None
        prefix, suffix = prompt.split('{{QUERY}}', 1)
        chat_sep = ''.join(self.template_meta.chat_sep or [])
        assistant_start = suffix[len(chat_sep):] if chat_sep and suffix.startswith(chat_sep) else suffix
        try:
            _, tool_content = self._format_tool_responses('', tool_messages)
        except NotImplementedError:
            return None
        tool_content = list(tool_content)
        if not tool_content or not assistant_start:
            return None
        last = tool_content[-1]
        if not isinstance(last, str) or not last.endswith(assistant_start):
            return None
        trimmed = last[:-len(assistant_start)]
        if trimmed:
            tool_content[-1] = trimmed
        else:
            tool_content.pop()
        return self._append_user_turns(tool_content, user_messages)

    def _format_react_tool_user_followup(self, tool_content, user_messages) -> Optional['Prompt']:
        """Append user turns after an already-rendered ReAct observation."""
        return self._append_user_turns(tool_content, user_messages)

    def _add_tool_call_prefix(self, tool_content: str, pre_message=None) -> str:
        """Hook to prepend a separator before tool_call content based on the preceding message.

        Subclasses can override this to match their jinja template's separator logic
        (e.g., Qwen3.5/3.6 inserts '\n\n' when assistant has effective content before tool_calls).

        Args:
            tool_content: The formatted tool_call string from _format_tool_calls.
            pre_message: The message immediately before the tool_call block, or None.

        Returns:
            tool_content with any necessary prefix prepended.
        """
        return tool_content

    @staticmethod
    def _get_tool_name(tool):
        return tool.get('name_for_model') or tool.get('name')

    @staticmethod
    def unwrap_tool(tool):
        assert isinstance(tool, dict), f'tool: {tool}'
        if 'type' in tool and 'function' in tool:
            tool = tool['function']
        return tool

    @staticmethod
    def wrap_tool(tool):
        assert isinstance(tool, dict), f'tool: {tool}'
        if 'type' not in tool and 'function' not in tool:
            tool = {'type': 'function', 'function': tool}
        return tool

    def _get_tool_schemas(self, tools: Optional[List[Union[str, dict]]]) -> Dict[str, dict]:
        tool_schemas = {}
        for tool in tools or []:
            tool = self._parse_json(tool)
            if not isinstance(tool, dict):
                continue
            function = self.unwrap_tool(tool)
            if not isinstance(function, dict):
                continue
            parameters = self._parse_json(function.get('parameters'))
            if isinstance(parameters, dict):
                tool_schemas[self._get_tool_name(function)] = parameters
        return tool_schemas

    @staticmethod
    def _is_json_value(obj: Any) -> bool:
        """True when ``obj`` is a JSON data model at every nesting level.

        ``Function`` serialises ``arguments`` with ``json.dumps``, so a nested ``set``/``bytes``/
        non-string dict key raises there and the caller (``InferEngine._get_toolcall``) swallows
        the exception, silently dropping the tool call. A top-level isinstance check is not
        enough: ``{'a': {1, 2}}`` and ``[{1, 2}]`` are both ``dict``/``list`` at the surface.
        """
        if isinstance(obj, float):
            return math.isfinite(obj)
        if obj is None or isinstance(obj, (str, bool, int)):
            return True
        if isinstance(obj, list):
            return all(BaseAgentTemplate._is_json_value(v) for v in obj)
        if isinstance(obj, dict):
            return all(isinstance(k, str) and BaseAgentTemplate._is_json_value(v) for k, v in obj.items())
        return False

    @staticmethod
    def _schema_types(param_schema: Any) -> set:
        """Collect type hints for decoding unquoted arguments, without validating the schema."""
        if not isinstance(param_schema, dict):
            return set()
        types = set()
        param_type = param_schema.get('type')
        if isinstance(param_type, list):
            types.update(t for t in param_type if isinstance(t, str))
        elif isinstance(param_type, str):
            types.add(param_type)
        if not types:
            # Literal and Enum schemas need not include an explicit type.
            values = [param_schema['const']] if 'const' in param_schema else param_schema.get('enum')
            if isinstance(values, list) and values and all(v is None or isinstance(v, str) for v in values):
                types.update('null' if v is None else 'string' for v in values)
        for key in ('anyOf', 'oneOf', 'allOf'):
            options = param_schema.get(key)
            if isinstance(options, list):
                for option in options:
                    types |= BaseAgentTemplate._schema_types(option)
        return types

    @staticmethod
    def _is_string_param(param_schema: Any, value: str) -> bool:
        """True when the schema declares this argument as a string (possibly nullable)."""
        types = BaseAgentTemplate._schema_types(param_schema)
        if 'string' not in types:
            return False
        # A bare `null` on a nullable string stays ambiguous; decode it as JSON null.
        return not ('null' in types and value.strip() == 'null')

    @staticmethod
    def _decode_schema_args(pairs,
                            tool_schemas: Optional[Dict[str, dict]],
                            func_name: str,
                            decode: Optional[Callable[[str, Any], Any]] = None) -> Dict[str, Any]:
        """Decode unquoted wire-format ``(key, text)`` pairs using the function's tool schema.

        Single place where "text -> typed argument" happens, so a new model family cannot
        introduce another decoding rule. String arguments keep the raw text (the wire format
        drops quotes, so only the schema can tell ``"12345"`` from ``12345``). Non-JSON results
        from the AST fallback are rejected and the raw text is kept instead, because
        ``Function`` would fail to ``json.dumps`` them.
        """
        tool_schemas = tool_schemas or {}
        schema = tool_schemas.get(func_name) or {}
        properties = schema.get('properties')
        properties = properties if isinstance(properties, dict) else {}
        args = {}
        for key, value in pairs:
            key = key.strip()
            param = properties.get(key, schema.get('additionalProperties'))
            if BaseAgentTemplate._is_string_param(param, value):
                args[key] = value
                continue
            raw = value.strip()
            parsed = decode(raw, param) if decode else BaseAgentTemplate._parse_json(raw)
            if parsed is None:
                # `null` is a valid JSON value; anything else is a parse failure.
                args[key] = None if raw == 'null' else value
            elif BaseAgentTemplate._is_json_value(parsed):
                args[key] = parsed
            else:
                # `ast.literal_eval` can yield set/bytes/complex/tuple, possibly nested.
                args[key] = value
        return args

    @staticmethod
    def _parse_tool(tool, lang: Literal['zh', 'en']) -> ToolDesc:
        tool = BaseAgentTemplate.unwrap_tool(tool)
        name_for_model = BaseAgentTemplate._get_tool_name(tool)
        name_for_human = tool.get('name_for_human') or name_for_model

        description = tool.get('description')
        if description is None:
            description = tool.get('description_for_model')
        parameters = tool.get('parameters') or {}
        parameters = parameters if isinstance(parameters, str) else json.dumps(parameters, ensure_ascii=False)
        args_format = '此工具的输入应为JSON对象。' if lang == 'zh' else 'Format the arguments as a JSON object.'
        tool_desc = ToolDesc(
            name_for_model=name_for_model,
            name_for_human=name_for_human,
            description_for_model=description,
            parameters=parameters,
            args_format=args_format)
        assert name_for_model is not None and description is not None, f'tool_desc: {tool_desc}'
        return tool_desc

    @staticmethod
    def _parse_json(json_str: str) -> Optional[Any]:
        """
        Parse a JSON string with fallback to ast.literal_eval.

        Args:
            json_str: String to parse, or already parsed object.

        Returns:
            Parsed object, or None if parsing fails.
        """
        if not isinstance(json_str, str):
            return json_str
        try:
            res = json.loads(json_str)
        except json.JSONDecodeError:
            try:
                res = ast.literal_eval(json_str)
            except Exception:
                return
        return res

    @abstractmethod
    def _format_tools(self,
                      tools: List[Union[str, dict]],
                      system: Optional[str] = None,
                      user_message: Optional[dict] = None) -> str:
        """
        Format tools for inclusion in the agent prompt.

        Args:
            tools: List of tool definitions (strings or dictionaries).
            system: System prompt text.
            user_message: Optional user message to incorporate.

        Returns:
            Formatted string to include in the prompt.
        """
        pass
