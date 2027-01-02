# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest

from swift.dev.template.agent import agent_template_map


def _parse_single(agent, response, tools=None):
    functions = agent.get_toolcall(response, tools=tools)
    assert len(functions) == 1
    return functions[0].name, json.loads(functions[0].arguments)


def test_minicpm5_format_wraps_non_string_xml_special_chars_in_cdata():
    agent = agent_template_map['minicpm5']()
    arguments = {
        'filter': {
            'expr': 'a < b'
        },
        'query': {
            'params': 'x=1&y=2'
        },
        'tags': ['<b>bold</b>'],
        'plain': {
            'k': 'v'
        },
    }
    rendered = agent._format_tool_calls([{'content': json.dumps({'name': 'search', 'arguments': arguments})}])

    assert '<param name="filter"><![CDATA[{"expr": "a < b"}]]></param>' in rendered
    assert '<param name="query"><![CDATA[{"params": "x=1&y=2"}]]></param>' in rendered
    assert '<param name="tags"><![CDATA[["<b>bold</b>"]]]></param>' in rendered
    assert '<param name="plain">{"k": "v"}</param>' in rendered

    name, parsed = _parse_single(agent, rendered)
    assert name == 'search'
    assert parsed == arguments


@pytest.mark.parametrize(
    'response,tools,expected',
    [
        (
            '<function name="query">'
            '<param name="filter">{"expr": "a < b"}</param>'
            '<param name="tags">["<b>hi</b>"]</param>'
            '<param name="limit">5</param>'
            '</function>',
            None,
            {
                'filter': {
                    'expr': 'a < b'
                },
                'tags': ['<b>hi</b>'],
                'limit': 5,
            },
        ),
        (
            '<function name="eval_expr">'
            '<param name="code">x < 5 && y > 2</param>'
            '<param name="doc"><![CDATA[a < b\nc & d]]></param>'
            '</function>',
            [{
                'type': 'function',
                'function': {
                    'name': 'eval_expr',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'code': {
                                'type': 'string'
                            },
                            'doc': {
                                'type': 'string'
                            },
                        },
                    },
                },
            }],
            {
                'code': 'x < 5 && y > 2',
                'doc': 'a < b\nc & d',
            },
        ),
        (
            '<function name="render">'
            '<param name="html"><div>hello</div></param>'
            '<param name="snippet"><![CDATA[<param name="x">1</param>]]></param>'
            '<param name="empty"></param>'
            '<param name="empty_cdata"><![CDATA[]]></param>'
            '</function>',
            [{
                'type': 'function',
                'function': {
                    'name': 'render',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'html': {
                                'type': 'string'
                            },
                            'snippet': {
                                'type': 'string'
                            },
                            'empty': {
                                'type': 'string'
                            },
                            'empty_cdata': {
                                'type': 'string'
                            },
                        },
                    },
                },
            }],
            {
                'html': '<div>hello</div>',
                'snippet': '<param name="x">1</param>',
                'empty': '',
                'empty_cdata': '',
            },
        ),
    ],
)
def test_minicpm5_get_toolcall_preserves_non_cdata_angle_brackets(response, tools, expected):
    agent = agent_template_map['minicpm5']()
    _, parsed = _parse_single(agent, response, tools=tools)
    assert parsed == expected
