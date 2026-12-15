# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM-4 / ChatGLM-4 tool calls must embed JSON arguments, not Python repr.

The GLM-4 chat template renders ``tool_calls[i].function.arguments`` verbatim. Datasets store
that field as a JSON string, so ``_format_tool_calls`` has to re-serialize the dict returned by
``_parse_tool_call``. Interpolating the dict directly produced Python repr (``{'city': '北京'}``,
``True``, ``None``), which is not valid JSON, is not what the model was trained on, and cannot be
parsed back by ``get_toolcall``.
"""
import json
import pytest

from swift.agent_template import agent_template_map

ARGS = {'city': '北京', 'days': 3, 'detailed': True, 'unit': None, 'tags': ['aqi', 'pm25']}


def _content(args):
    return json.dumps({'name': 'realtime_aqi', 'arguments': args}, ensure_ascii=False)


@pytest.mark.parametrize('template_type', ['chatglm4', 'glm4'])
def test_glm4_renders_json_arguments(template_type):
    agent = agent_template_map[template_type]()
    text = agent._format_tool_calls([{'role': 'assistant', 'content': _content(ARGS)}])

    # The arguments block starts after the function name and ends at the observation marker.
    name, arguments = text.split('\n', 1)
    arguments = arguments.rsplit('<|observation|>', 1)[0]
    assert name == 'realtime_aqi'
    # Juxtaposing the dict renders `{'city': ...}`: assert real JSON, including JSON literals.
    assert json.loads(arguments) == ARGS
    assert 'True' not in arguments and 'None' not in arguments and "'" not in arguments

    functions = agent.get_toolcall(text)
    assert len(functions) == 1
    assert functions[0].name == 'realtime_aqi'
    assert json.loads(functions[0].arguments) == ARGS
