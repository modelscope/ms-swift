# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
from typing import List, Optional, Union

from swift.infer_engine import Function
from .hermes import HermesAgentTemplate


def render_extra_keys(obj, handled_keys):
    """Helper function to render extra keys not explicitly handled"""
    result = ''
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key not in handled_keys:
                result += f'\n<{key}>{json.dumps(value, ensure_ascii=False)}</{key}>'
    return result


TOOL_DESC_SUFFIX = (
    '</tools>\n\nIf you choose to call a function ONLY reply in the following format with '
    'NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n'
    'value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n'
    'that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n'
    'Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> '
    'block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n'
    '- You may provide optional reasoning for your function call in natural language BEFORE the function call, '
    'but NOT after\n- If there is no function call available, '
    'answer the question like normal with your current '
    'knowledge and do not tell the user about function calls\n</IMPORTANT>')


class Qwen3CoderAgentTemplate(HermesAgentTemplate):
    # Separator inserted between consecutive <tool_call> blocks.
    tool_call_separator = '\n'

    @staticmethod
    def _find_function_call(single_content: str) -> Optional[Function]:
        single_content = single_content.strip()
        # Check whether the complete function tag is included
        if not single_content.startswith('<function=') or not single_content.endswith('</function>'):
            return None

        # Extract function name
        func_name_match = re.search(r'<function=([^>]+)>', single_content)
        if not func_name_match:
            return None

        func_name = func_name_match.group(1).strip()
        parameters = {}

        param_pattern = r'<parameter=([^>]+)>(.*?)</parameter>'
        for param_name, value in re.findall(param_pattern, single_content, re.DOTALL):
            # Remove only the two newlines added by _format_tool_calls, preserving code indentation.
            if len(value) >= 2 and value.startswith('\n') and value.endswith('\n'):
                value = value[1:-1]
            elif len(value) >= 4 and value.startswith('\r\n') and value.endswith('\r\n'):
                value = value[2:-2]
            else:
                value = value.strip()
            parameters[param_name.strip()] = value

        return Function(name=func_name, arguments=json.dumps(parameters, ensure_ascii=False))

    def get_toolcall(self, response: str) -> List[Function]:
        # Extract the tool call parameters from the model's response
        toolcall_list = re.findall(r'<tool_call>(.*?)</tool_call>', response, re.DOTALL)
        functions = []
        for toolcall in toolcall_list:
            function = self._find_function_call(toolcall)
            if function:
                functions.append(function)
        if len(functions) == 0:
            # Compat react_en
            return super(HermesAgentTemplate, self).get_toolcall(response)
        return functions

    def _format_tools(self, tools: List[Union[str, dict]], system: Optional[str] = None, user_message=None) -> str:
        if system is None:
            system = 'You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.'
        tool_descs = [f'{system}\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>']
        for tool in tools:
            tool_desc = ''

            # Check function key
            if isinstance(tool, dict) and 'function' in tool:
                tool = tool['function']

            # Add function name
            tool_desc += f"<function>\n<name>{tool['name']}</name>"

            # Add description if available
            if 'description' in tool:
                tool_desc += f"\n<description>{tool['description'].strip()}</description>"

            # Add parameters section
            tool_desc += '\n<parameters>'

            # Process parameters if they exist in the expected structure
            if ('parameters' in tool and isinstance(tool['parameters'], dict) and 'properties' in tool['parameters']
                    and isinstance(tool['parameters']['properties'], dict)):

                for param_name, param_fields in tool['parameters']['properties'].items():
                    tool_desc += '\n<parameter>'
                    tool_desc += f'\n<name>{param_name}</name>'

                    if 'type' in param_fields:
                        tool_desc += f"\n<type>{str(param_fields['type'])}</type>"

                    if 'description' in param_fields:
                        tool_desc += f"\n<description>{param_fields['description'].strip()}</description>"

                    # Add any extra parameter fields
                    handled_param_keys = ['name', 'type', 'description']
                    tool_desc += render_extra_keys(param_fields, handled_param_keys)

                    tool_desc += '\n</parameter>'
            # Add any extra parameter section fields
            handled_keys = ['type', 'properties']
            if 'parameters' in tool:
                tool_desc += render_extra_keys(tool['parameters'], handled_keys)

            tool_desc += '\n</parameters>'

            # Add any extra function fields
            handled_keys = ['type', 'name', 'description', 'parameters']
            tool_desc += render_extra_keys(tool, handled_keys)

            tool_desc += '\n</function>'

            tool_descs.append(tool_desc)

        tool_descs.append(TOOL_DESC_SUFFIX)
        tool_descs = '\n'.join(tool_descs)
        return tool_descs

    def _format_tool_calls(self, tool_call_messages):
        result_parts = []
        for idx, message in enumerate(tool_call_messages):
            tool_call = self._parse_tool_call(message['content'])
            result_parts.append(f"<tool_call>\n<function={tool_call['name']}>\n")
            # Processing parameters (if present)
            if 'arguments' in tool_call and tool_call['arguments']:
                for args_name, args_value in tool_call['arguments'].items():
                    result_parts.append(f'<parameter={args_name}>\n')
                    # Handle different types of parameter values
                    if isinstance(args_value, (dict, list, bool)) or args_value is None:
                        # JSON containers and literals must preserve JSON spelling.
                        args_value = json.dumps(args_value, ensure_ascii=False)
                    else:
                        # For other types, convert to strings
                        args_value = str(args_value)
                    result_parts.append(f'{args_value}\n</parameter>\n')
            # Close tags
            result_parts.append('</function>\n</tool_call>')
            # ref: https://github.com/QwenLM/Qwen3-Coder/blob/0ae30f55e9d6c47ff763c334f99c135ad68915dd/qwencoder-eval/tool_calling_eval/berkeley-function-call-leaderboard/bfcl_eval/model_handler/local_inference/qwen_fc.py#L21  # noqa
            if idx != len(tool_call_messages) - 1:
                result_parts.append(self.tool_call_separator)
        return ''.join(result_parts)

    def _get_tool_responses(self, tool_messages):
        res_tool = []
        for tool_message in tool_messages:
            tool_content = tool_message['content']
            res_tool.append(f'<tool_response>\n{tool_content}\n</tool_response>\n')
        return ''.join(res_tool)

    def _add_tool_call_prefix(self, tool_content: str, pre_message=None) -> str:
        """Trim preceding assistant content and separate it from the first tool call."""
        if not pre_message or pre_message.get('role') != 'assistant':
            return tool_content
        content = pre_message.get('content', '')
        if not isinstance(content, str):
            return tool_content
        # Qwen3-Coder's jinja uses content|trim before '\n\n<tool_call>'. Normalize
        # the message before Template merges it with the formatted tool calls.
        pre_message['content'] = content.strip()
        return ('\n\n' if pre_message['content'] else '') + tool_content


class Qwen3_5AgentTemplate(Qwen3CoderAgentTemplate):

    def _add_tool_call_prefix(self, tool_content: str, pre_message=None) -> str:
        """Qwen3.5/3.6 jinja keeps the preceding assistant ``content``
        (including ``<think>...</think>`` reasoning) before ``<tool_call>``
        and inserts ``\n\n`` between them only when the effective content
        (after stripping the <think> block and its trailing newlines) is
        non-empty.

        The previous implementation used ``pre_message['content']`` only to
        decide on the separator and dropped the reasoning entirely — this
        is the root cause of #10255. Mirror the jinja by always preserving
        the preceding assistant content, and only inserting the separator
        when there is non-empty effective (post-think) text.
        """
        if not pre_message or pre_message.get('role') != 'assistant':
            return tool_content
        content = pre_message.get('content', '')
        if not isinstance(content, str) or not content:
            return tool_content
        # Mirror jinja: content.split('</think>')[-1].lstrip('\n') then content|trim
        if '</think>' in content:
            effective = content.split('</think>')[-1].lstrip('\n')
        else:
            effective = content
        if effective.strip():
            return content + '\n\n' + tool_content
        # Pure-reasoning turn (only `<think>...</think>`): preserve the
        # reasoning and emit the tool_call directly after, matching jinja.
        return content + tool_content

    def _tool_call_prefix_absorbs_content(self, pre_message) -> bool:
        """Qwen3.5/3.6 re-emits the preceding assistant content verbatim
        (reasoning included), so the encoder must fold the preceding message
        into the merged tool_call turn — otherwise every tool-call turn
        renders its assistant content twice (measured on #10259: 9 of 13
        samples mismatch the official jinja with the reasoning duplicated).
        """
        if not pre_message or pre_message.get('role') != 'assistant':
            return False
        content = pre_message.get('content', '')
        return isinstance(content, str) and bool(content)

    def _format_tools(self, tools: List[Union[str, dict]], system: Optional[str] = None, user_message=None) -> str:
        tool_descs = [json.dumps(self.wrap_tool(tool), ensure_ascii=False) for tool in tools]
        tools_prompt = """# Tools

You have access to the following functions:\n\n<tools>
""" + '\n'.join(tool_descs) + f'\n{TOOL_DESC_SUFFIX}'
        if system:
            tools_prompt += f'\n\n{system}'
        return tools_prompt

    def _get_tool_responses(self, tool_messages):
        res_tool = []
        for tool_message in tool_messages:
            tool_content = tool_message['content']
            res_tool.append(f'<tool_response>\n{tool_content}\n</tool_response>')
        return '\n'.join(res_tool)
