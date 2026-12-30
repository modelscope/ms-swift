# Copyright (c) ModelScope Contributors. All rights reserved.
"""Qwen4-MoE tool-call parsing with and without the special-token wrapper."""
import json
import pytest

from swift.dev.template.agent.qwen4_moe import Qwen4MoeAgentTemplate

CALL = '<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n</function>'


@pytest.mark.parametrize(
    'response',
    [
        f'<tool_call>\n{CALL}\n</tool_call>',
        CALL,  # skip_special_tokens=True strips the wrapper tokens
    ])
def test_toolcall_parses_with_or_without_the_wrapper(response):
    functions = Qwen4MoeAgentTemplate().get_toolcall(response)
    assert [(f.name, json.loads(f.arguments)) for f in functions] == [('get_weather', {'city': 'Beijing'})]


def test_toolcall_keeps_two_calls_in_one_turn():
    response = f'<tool_call>\n{CALL}\n</tool_call>\n<tool_call>\n{CALL}\n</tool_call>'
    assert len(Qwen4MoeAgentTemplate().get_toolcall(response)) == 2
