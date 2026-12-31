# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression tests for IEEE-754 float precision across JSON loading and ``Json()`` caches (#10216)."""
import json
import pytest
from datasets import load_dataset as hf_load_dataset


@pytest.mark.parametrize('use_dev', [True, False])
@pytest.mark.parametrize('string_arguments', [True, False])
def test_tool_call_and_schema_float_precision(tmp_path, use_dev, string_arguments):
    args = {'zoom': 0.7, 'pan': 0.3, 'ratio': 0.6}
    raw_args = json.dumps(args) if string_arguments else args
    tool_call = {'id': 'c1', 'type': 'function', 'function': {'name': 'cam', 'arguments': raw_args}}
    zoom_prop = {'type': 'number', 'default': 0.7, 'minimum': 0.3}
    params = {'type': 'object', 'properties': {'zoom': zoom_prop}}
    tool_def = {'type': 'function', 'function': {'name': 'cam', 'parameters': params}}
    msg_fc = [{'role': 'user', 'content': 'Adjust.'}, {'role': 'assistant', 'tool_calls': [tool_call]}]
    msg_plain = [{'role': 'user', 'content': 'Thanks.'}, {'role': 'assistant', 'content': 'Welcome.'}]
    rows = [{'messages': msg_fc, 'tools': [tool_def]}, {'messages': msg_plain}]
    jsonl = tmp_path / 'mixed_fc.jsonl'
    jsonl.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

    if use_dev:
        from swift.dev.dataset import load_dataset
        from swift.dev.template.agent.hermes import HermesAgentTemplate
        from swift.dev.template.inputs import StdTemplateInputs
        train, _ = load_dataset([str(jsonl)], num_proc=1, load_from_cache_file=False)
    else:
        from swift.agent_template.hermes import HermesAgentTemplate
        from swift.dataset import load_dataset
        from swift.template.template_inputs import StdTemplateInputs
        train, _ = load_dataset(str(jsonl), num_proc=None, load_from_cache_file=False)

    row = train[0]
    assert row['messages'][1] == {'role': 'tool_call', 'content': {'name': 'cam', 'arguments': args}}
    assert row['tools'][0]['function']['parameters']['properties']['zoom'] == zoom_prop

    std = StdTemplateInputs.from_dict(row)
    agent = HermesAgentTemplate()
    rendered_call = agent._format_tool_calls([m for m in std.messages if m['role'] == 'tool_call'])
    rendered_tools = agent._format_tools(std.tools)
    assert '"zoom": 0.7' in rendered_call and '"default": 0.7' in rendered_tools
    for drift in ('0.7000000000000001', '0.30000000000000004', '0.6000000000000001'):
        assert drift not in rendered_call and drift not in rendered_tools


def test_json_field_loader_float_precision(tmp_path):
    import swift.dev.dataset  # noqa: F401
    wrapped = tmp_path / 'wrapped.json'
    wrapped.write_text(json.dumps({'records': [{'v': 0.7}, {'v': 0.3}, {'v': 0.6}]}), encoding='utf-8')
    ds = hf_load_dataset('json', data_files=str(wrapped), field='records', split='train')
    assert [r['v'] for r in ds] == [0.7, 0.3, 0.6]
