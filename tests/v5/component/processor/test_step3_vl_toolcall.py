# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.agent_template.step3_vl import Step3VLAgentTemplate
from swift.infer_engine.infer_engine import InferEngine
from swift.template import get_template


def _make_tokenizer():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token='<|im_end|>',
        pad_token='<|endoftext|>',
        additional_special_tokens=['<|im_start|>', '<think>', '</think>'])
    tokenizer.model_info = SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=8192)
    tokenizer.model_meta = SimpleNamespace(is_multimodal=True)
    return tokenizer


class TestStep3VLToolCall(unittest.TestCase):

    def setUp(self):
        self.agent = Step3VLAgentTemplate()

    def test_parse_model_output(self):
        response = ('<think>\nThe user wants the weather and a computation.\n</think>\n'
                    '<tool_calls>\n'
                    '<tool_call>\n'
                    '{"name": "get_weather", "arguments": {"city": "北京", "days": 3, "metric": true}}\n'
                    '</tool_call>\n'
                    '<tool_call>\n'
                    '{"name": "calc", "arguments": {"expr": "1 + 2", "opts": {"round": null, "tags": ["a", 1]}}}\n'
                    '</tool_call>\n'
                    '</tool_calls><|im_end|>\n')
        functions = self.agent.get_toolcall(response)
        self.assertEqual([f.name for f in functions], ['get_weather', 'calc'])
        for f in functions:
            self.assertIsInstance(f.arguments, str)
        self.assertEqual(json.loads(functions[0].arguments), {'city': '北京', 'days': 3, 'metric': True})
        self.assertEqual(
            json.loads(functions[1].arguments), {
                'expr': '1 + 2',
                'opts': {
                    'round': None,
                    'tags': ['a', 1]
                }
            })

    def test_round_trip_with_format_tool_calls(self):
        calls = [
            {
                'name': 'run',
                'arguments': {
                    'cmd': 'echo "hi"\n',
                    'timeout': 5
                }
            },
            {
                'name': 'search',
                'arguments': {
                    'q': 'step3_vl 工具调用',
                    'limit': None
                }
            },
        ]
        messages = [{'role': 'tool_call', 'content': json.dumps(call, ensure_ascii=False)} for call in calls]
        rendered = self.agent._format_tool_calls(messages)
        self.assertIn('<tool_calls>', rendered)
        functions = self.agent.get_toolcall(rendered)
        self.assertEqual([f.name for f in functions], [c['name'] for c in calls])
        self.assertEqual([json.loads(f.arguments) for f in functions], [c['arguments'] for c in calls])

    def test_react_fallback_and_plain_text(self):
        react_response = 'Action: get_weather\nAction Input: {"city": "Beijing"}'
        functions = self.agent.get_toolcall(react_response)
        self.assertEqual([f.name for f in functions], ['get_weather'])
        self.assertEqual(json.loads(functions[0].arguments), {'city': 'Beijing'})
        self.assertEqual(self.agent.get_toolcall('Hello, how can I help you today?'), [])
        self.assertEqual(self.agent.get_toolcall('<tool_call>not valid json</tool_call>'), [])

    def test_production_infer_engine_extraction(self):
        template = get_template(_make_tokenizer(), template_type='step3_vl')
        self.assertIsInstance(template.agent_template, Step3VLAgentTemplate)

        tools = [{
            'type': 'function',
            'function': {
                'name': 'get_weather',
                'description': 'Query weather',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'city': {
                            'type': 'string'
                        }
                    },
                    'required': ['city']
                }
            }
        }]
        encoded = template.encode({
            'messages': [{
                'role': 'user',
                'content': 'What is the weather in Beijing?'
            }],
            'tools': tools
        })
        prompt = template.tokenizer.decode(encoded['input_ids'])
        self.assertIn('<tool_calls>', prompt)

        response = ('<tool_calls>\n'
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Beijing"}}\n</tool_call>\n'
                    '</tool_calls>')
        engine = SimpleNamespace(template=template)
        tool_calls = InferEngine._get_toolcall(engine, response)
        self.assertIsNotNone(tool_calls)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].type, 'function')
        self.assertEqual(tool_calls[0].function.name, 'get_weather')
        self.assertEqual(json.loads(tool_calls[0].function.arguments), {'city': 'Beijing'})

    def test_edge_cases_and_template_inputs(self):
        bare = self.agent.get_toolcall('<tool_call>{"name": "ping", "arguments": {"n": 1}}</tool_call>')
        self.assertEqual(len(bare), 1)
        self.assertIsInstance(bare[0].arguments, str)
        self.assertEqual(json.loads(bare[0].arguments), {'n': 1})

        str_args = self.agent.get_toolcall('<tool_call>{"name": "ping", "arguments": "{\\"n\\": 2}"}</tool_call>')
        self.assertEqual(len(str_args), 1)
        self.assertEqual(str_args[0].arguments, '{"n": 2}')

        mixed = ('<tool_calls>\n'
                 '<tool_call>{"name": "first", "arguments": {"a": 1}}</tool_call>\n'
                 '<tool_call>{broken json</tool_call>\n'
                 '<tool_call>{"arguments": {"missing_name": true}}</tool_call>\n'
                 '<tool_call>{"name": "missing_arguments"}</tool_call>\n'
                 '<tool_call>{"name": "second", "arguments": {}}</tool_call>\n'
                 '</tool_calls>')
        functions = self.agent.get_toolcall(mixed)
        self.assertEqual([f.name for f in functions], ['first', 'second'])
        self.assertEqual([json.loads(f.arguments) for f in functions], [{'a': 1}, {}])
        self.assertEqual(self.agent.get_toolcall('<tool_call>{"arguments": {}}</tool_call>'), [])

        template = get_template(_make_tokenizer(), template_type='step3_vl')
        engine = SimpleNamespace(template=template)
        tools = [{'type': 'function', 'function': {'name': 'ping', 'parameters': {'type': 'object'}}}]
        edge_response = '<tool_call>{"name": "ping", "arguments": {}}</tool_call>'
        tool_calls = InferEngine._get_toolcall(engine, edge_response, template_inputs=SimpleNamespace(tools=tools))
        self.assertIsNotNone(tool_calls)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].function.name, 'ping')


if __name__ == '__main__':
    unittest.main()
