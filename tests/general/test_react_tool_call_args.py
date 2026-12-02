# Copyright (c) ModelScope Contributors. All rights reserved.
"""ReAct tool calls must serialise their arguments as JSON.

`ReactCompatMixin._format_tool_calls` backs the Qwen ReAct families (``qwen_en``, ``qwen_zh``,
their parallel variants, ``react_grpo``). Qwen-Agent's prompt asks for ``✿ARGS✿`` to be a JSON
object, and datasets store ``function.arguments`` as a JSON string. Since ``_parse_tool_call``
returns the decoded dict, the f-string used to write Python repr (``{'city': '北京'}``, ``True``,
``None``) instead of JSON, so the rendered assistant turn no longer matched the prompt contract.
"""
import json
import pytest

from swift.agent_template import agent_template_map

ARGS = {'city': '北京', 'days': 3, 'detailed': True, 'unit': None}
TEMPLATES = ['qwen_en', 'qwen_zh', 'qwen_en_parallel', 'qwen_zh_parallel', 'react_grpo']


@pytest.mark.parametrize('template_type', TEMPLATES)
def test_react_tool_call_arguments_are_json(template_type):
    agent = agent_template_map[template_type]()
    content = json.dumps({'name': 'get_weather', 'arguments': ARGS}, ensure_ascii=False)
    text = agent._format_tool_calls([{'role': 'assistant', 'content': content}])

    marker = f'{agent.keyword.action_input} '
    assert marker in text
    arguments = text.split(marker, 1)[1].split('\n', 1)[0]
    assert json.loads(arguments) == ARGS
    assert 'True' not in arguments and 'None' not in arguments and "'" not in arguments

    functions = agent.get_toolcall(text)
    assert len(functions) == 1
    assert functions[0].name == 'get_weather'
    assert json.loads(functions[0].arguments) == ARGS
