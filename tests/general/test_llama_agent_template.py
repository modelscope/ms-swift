# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.agent_template import agent_template_map
from swift.template import TEMPLATE_MAPPING

NESTED = '{"title": "standup", "when": {"start": "09:00", "end": "10:00"}}'
# "user" looks like a call and comes after the first '}}'.
LOOKALIKE = '{"when": {"at": {}}, "user": {"name": "bob", "parameters": {}}}'


def _call(arguments, name='f'):
    return '{"name": "' + name + '", "parameters": ' + arguments + '}'


def _parse(response, template_type='llama3'):
    agent_template = agent_template_map[TEMPLATE_MAPPING[template_type].agent_template]()
    return [(f.name, f.arguments) for f in agent_template.get_toolcall(response)]


def test_nested_arguments():
    for template_type, eom_token in (('llama3', '<|eom_id|>'), ('llama3_2', '<|eom_id|>'), ('llama4', '<|eom|>')):
        for arguments in (NESTED, LOOKALIKE, '{"x": "a}} b"}'):
            assert _parse(_call(arguments) + eom_token, template_type) == [('f', arguments)]


def test_multiple_calls():
    # The second call uses a Python literal, so it is still parsed from the regex match.
    response = 'Sure. ' + '; '.join([_call(NESTED, 'a'), _call('{"x": True}', 'b'), _call(NESTED, 'c')])
    assert _parse(response) == [('a', NESTED), ('b', '{"x": true}'), ('c', NESTED)]


def test_match_starts_before_the_call():
    flat = _call('{"x": 1}')
    unread = '{"parameters": oops ' + flat
    wrapped = '{"name": "x", "info": {"parameters": {}}, "tool_call": ' + flat + '}'
    for response in (unread, wrapped):
        assert _parse(response) == [('f', '{"x": 1}')]


def test_not_calls():
    truncated = '{"name": "f", "parameters": {"user": {"name": "bob", "parameters": {}}, "bio": "cut'
    for response in (truncated, '{"name": "doc", "parameters": null} {"parameters": {"x": 1}}'):
        assert _parse(response) == []
