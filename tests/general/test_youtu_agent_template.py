# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.agent_template import agent_template_map
from swift.template import get_template

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get weather',
            'parameters': {
                'type': 'object',
                'properties': {
                    'city': {
                        'type': 'string'
                    }
                },
                'required': ['city']
            }
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'get_time',
            'description': 'Get time',
            'parameters': {
                'type': 'object',
                'properties': {}
            }
        },
    },
]

# Golden rendering produced by the official tencent/Youtu-LLM-2B chat_template.jinja for the
# tool region of a two-tool-call round. The first `<tool_call>` follows the assistant content
# bare; every subsequent call is prefixed with '\n'.
GOLDEN_TOOL_REGION = ('Let me check.'
                      '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>\n'
                      '<tool_call>{"name": "get_time", "arguments": {}}</tool_call>'
                      '<|end_of_text|>'
                      '<|User|><tool_response>sunny</tool_response>\n'
                      '<tool_response>10am</tool_response>'
                      '<|Assistant|>')


def _byte_processor():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token='<|end_of_text|>', bos_token='<|begin_of_text|>', pad_token='<|endoftext|>')
    return SimpleNamespace(
        tokenizer=tokenizer,
        model_info=SimpleNamespace(config={}, task_type='causal_lm', max_model_len=8192),
        model_meta=SimpleNamespace(is_multimodal=False))


class TestYoutuToolCallSeparator(unittest.TestCase):

    def test_consecutive_tool_calls_are_separated_by_newline(self):
        agent_template = agent_template_map['youtu']()
        messages = [
            {
                'role': 'tool_call',
                'content': '{"name": "get_weather", "arguments": {"city": "Beijing"}}'
            },
            {
                'role': 'tool_call',
                'content': '{"name": "get_time", "arguments": {}}'
            },
        ]
        rendered = agent_template._format_tool_calls(messages)
        self.assertEqual(
            rendered, '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>\n'
            '<tool_call>{"name": "get_time", "arguments": {}}</tool_call>')

    def test_single_tool_call_has_no_separator(self):
        agent_template = agent_template_map['youtu']()
        rendered = agent_template._format_tool_calls([{
            'role': 'tool_call',
            'content': '{"name": "get_time", "arguments": {}}'
        }])
        self.assertEqual(rendered, '<tool_call>{"name": "get_time", "arguments": {}}</tool_call>')

    def test_encoded_training_round_matches_the_official_template(self):
        processor = _byte_processor()
        template = get_template(processor, template_type='youtu_llm')
        template.set_mode('train')
        messages = [{
            'role': 'system',
            'content': 'You are helpful.',
        }, {
            'role': 'user',
            'content': 'query',
        }, {
            'role':
            'assistant',
            'content':
            'Let me check.',
            'loss':
            False,
            'tool_calls': [
                {
                    'type': 'function',
                    'function': {
                        'name': 'get_weather',
                        'arguments': {
                            'city': 'Beijing'
                        }
                    },
                },
                {
                    'type': 'function',
                    'function': {
                        'name': 'get_time',
                        'arguments': {},
                    },
                },
            ],
        }, {
            'role': 'tool',
            'content': 'sunny',
        }, {
            'role': 'tool',
            'content': '10am',
        }, {
            'role': 'assistant',
            'content': 'done',
            'loss': False,
        }]
        encoded = template.encode({
            'messages': messages,
            'tools': TOOLS,
            'add_eos': True,
            'chat_template_kwargs': {
                'enable_thinking': False
            }
        })
        text = processor.tokenizer.decode(encoded['input_ids'])
        self.assertIn(GOLDEN_TOOL_REGION, text)


if __name__ == '__main__':
    unittest.main()
