# Copyright (c) ModelScope Contributors. All rights reserved.

import ast
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from ..utils import Prompt, split_str_parts_by
from .protocol import Function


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
    """Mixin providing ReAct-style tool-call parsing/formatting via keyword markers."""

    keyword = AgentKeyword()

    @property
    def tool_call_start(self) -> Optional[str]:
        """Markup that opens a call in this format; ``None`` when it has no fixed marker."""
        return self.keyword.action

    def find_tool_call_start(self, text: str, calls: List[Dict[str, Any]]) -> Optional[int]:
        marker = self.tool_call_start
        index = text.find(marker) if marker else -1
        return index if index >= 0 else None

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

    def get_toolcall(self, response: str, tools: Optional[List[Any]] = None) -> List[Function]:
        """Extract tool calls from an agent response.

        ``tools`` carries the request's tool definitions for formats whose wire text omits a
        parameter's type; only read by families that set ``supports_tool_schema``.
        """
        functions = self._split_action_action_input(response, self.keyword)
        if len(functions) == 0 and self.keyword != ReactCompatMixin.keyword:
            # compat react
            functions = self._split_action_action_input(response, ReactCompatMixin.keyword)
        return functions

    #: Whether :meth:`get_toolcall` needs ``tools``: a format writing bare parameter values cannot tell
    #: ``"123"`` from ``123`` without the schema. Formats that encode the type on the wire leave it False.
    supports_tool_schema = False

    @staticmethod
    def _tool_schemas(tools: Optional[List[Any]]) -> Dict[str, Dict[str, Any]]:
        """``tools`` -> ``{function_name: parameter_schema}`` for schema-driven decoding."""
        schemas: Dict[str, Dict[str, Any]] = {}
        for tool in tools or ():
            if isinstance(tool, str):
                try:
                    tool = json.loads(tool)
                except (json.JSONDecodeError, ValueError):
                    continue
            if not isinstance(tool, dict):
                continue
            function = tool.get('function') if isinstance(tool.get('function'), dict) else tool
            name = function.get('name')
            parameters = function.get('parameters')
            if isinstance(parameters, str):
                try:
                    parameters = json.loads(parameters)
                except (json.JSONDecodeError, ValueError):
                    continue
            if isinstance(name, str) and isinstance(parameters, dict):
                schemas[name] = parameters
        return schemas

    def _format_tool_responses(
        self,
        assistant_content: str,
        tool_messages,
    ) -> Tuple[str, 'Prompt']:
        """Format tool execution results: (assistant content, formatted tool responses)."""
        assert len(tool_messages) > 0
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

    @staticmethod
    def _raw_tool_call(content) -> Dict[str, Any]:
        """``{'name', 'arguments'}`` of one payload with the arguments form preserved (no JSON parse).

        Unlike ``_parse_tool_call``, a str arguments stays str for renderers reproducing the model
        jinja's ``tojson`` output (an OpenAI str-arguments call renders as an escaped JSON string).
        """
        obj = BaseAgentTemplate._parse_json(content)
        name = obj['name']
        arguments = obj.get('arguments')
        if arguments is None:
            arguments = obj.get('parameters')
        return {'name': name, 'arguments': arguments}

    @staticmethod
    def _parse_tool_call(content) -> Dict[str, Any]:
        raw = BaseAgentTemplate._raw_tool_call(content)
        arguments = BaseAgentTemplate._parse_json(raw['arguments'])
        assert arguments is not None, f'content: {content}'
        return {'name': raw['name'], 'arguments': arguments}

    def _format_tool_calls(self, tool_call_messages) -> str:
        """Format tool call messages as Action / Action Input / Observation assistant content."""
        tool_calls = []
        for message in tool_call_messages:
            tool_call = self._parse_tool_call(message['content'])
            tool_calls.append(
                f"{self.keyword.action} {tool_call['name']}\n{self.keyword.action_input} {tool_call['arguments']}\n")
        tool_calls.append(self.keyword.observation)
        return ''.join(tool_calls)


class BaseAgentTemplate(ReactCompatMixin, ABC):
    """Abstract base for agent templates: tool parsing/formatting across wire formats.

    Subclasses implement ``_format_tools`` / ``_format_tool_calls`` / ``_format_tool_responses`` /
    ``get_toolcall`` for their specific format.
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
        """Append user turns after the tool round, keeping that round's terminator."""
        prompt = ''.join(self.template_meta.prompt)
        if '{{QUERY}}' not in prompt:
            return None
        prefix, suffix = prompt.split('{{QUERY}}', 1)
        chat_sep = ''.join(self.template_meta.chat_sep or [])
        assistant_start = suffix[len(chat_sep):] if chat_sep and suffix.startswith(chat_sep) else suffix
        if not assistant_start:
            # the opener was split out of prompt into response_opener, so the prompt suffix carries
            # none of it; the tool block still ends with the opener and has to be trimmed.
            assistant_start = ''.join(p for p in (self.template_meta.response_opener or []) if isinstance(p, str))
        try:
            _, tool_content = self._format_tool_responses('', tool_messages)
        except NotImplementedError:
            return None
        tool_content = list(tool_content)
        if not tool_content:
            return None
        if self.template_meta.inline_tool_turn:
            # tool_call/tool_response/follow-up share one assistant turn, so the tool block carries
            # no turn opener to trim; _append_user_turns closes the turn with chat_sep itself.
            return self._append_user_turns(tool_content, user_messages)
        last = tool_content[-1]
        if not assistant_start or not isinstance(last, str) or not last.endswith(assistant_start):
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
        """Hook to prepend a separator before tool_call content, matching the subclass's jinja logic.

        ``pre_message`` is the message immediately before the tool_call block, or None.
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
            args_format=args_format,
        )
        assert name_for_model is not None and description is not None, f'tool_desc: {tool_desc}'
        return tool_desc

    @staticmethod
    def _is_json_value(obj: Any) -> bool:
        if obj is None or isinstance(obj, (str, bool, int, float)):
            return True
        if isinstance(obj, list):
            return all(BaseAgentTemplate._is_json_value(value) for value in obj)
        if isinstance(obj, dict):
            return all(isinstance(key, str) and BaseAgentTemplate._is_json_value(value) for key, value in obj.items())
        return False

    @staticmethod
    def _schema_types(param_schema: Any) -> set:
        if not isinstance(param_schema, dict):
            return set()
        types = set()
        param_type = param_schema.get('type')
        if isinstance(param_type, list):
            types.update(value for value in param_type if isinstance(value, str))
        elif isinstance(param_type, str):
            types.add(param_type)
        for key in ('anyOf', 'oneOf'):
            for option in param_schema.get(key) or ():
                types |= BaseAgentTemplate._schema_types(option)
        return types

    @staticmethod
    def _is_string_param(param_schema: Any, value: str) -> bool:
        types = BaseAgentTemplate._schema_types(param_schema)
        if 'string' not in types:
            return False
        return not ('null' in types and value.strip() == 'null')

    @staticmethod
    def _decode_schema_args(pairs, tool_schemas, func_name, decode=None) -> Dict[str, Any]:
        tool_schemas = tool_schemas or {}
        properties = (tool_schemas.get(func_name) or {}).get('properties')
        properties = properties if isinstance(properties, dict) else {}
        decode = decode or BaseAgentTemplate._parse_json
        args = {}
        for key, value in pairs:
            key = key.strip()
            if BaseAgentTemplate._is_string_param(properties.get(key), value):
                args[key] = value
                continue
            raw = value.strip()
            parsed = decode(raw)
            if parsed is None:
                args[key] = None if raw == 'null' else value
            elif BaseAgentTemplate._is_json_value(parsed):
                args[key] = parsed
            else:
                args[key] = value
        return args

    @staticmethod
    def _parse_json(json_str: str) -> Optional[Any]:
        """Parse a JSON string (fallback: ast.literal_eval); non-str passes through, None on failure."""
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
        """Format tool definitions (str or dict) into the agent prompt text; subclasses implement."""
        pass
