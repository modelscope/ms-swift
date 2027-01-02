# Copyright (c) ModelScope Contributors. All rights reserved.
import json

from swift.agent_template import agent_template_map


def test_mistral_parallel_calls():
    template = agent_template_map['mistral']()
    calls = [
        {
            'name': 'lookup',
            'arguments': {
                'ids': [1, 2],
                'details': {
                    'key': 'a,b'
                }
            }
        },
        {
            'name': 'save',
            'arguments': {
                'active': False
            }
        },
    ]
    messages = [{'content': json.dumps(call)} for call in calls]
    responses = [
        '[TOOL_CALLS]' + json.dumps(calls) + '</s>',
        '[TOOL_CALLS] ' + json.dumps(calls, indent=2) + '</s>',
        '[TOOL_CALLS][' + json.dumps(calls) + ']</s>',
        template._format_tool_calls(messages),
    ]
    for response in responses:
        parsed = template.get_toolcall(response)
        assert [{'name': f.name, 'arguments': json.loads(f.arguments)} for f in parsed] == calls
