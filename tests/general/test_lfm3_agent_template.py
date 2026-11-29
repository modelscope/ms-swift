# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.agent_template import agent_template_map
from swift.template import get_template


def _byte_processor():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<|im_end|>', pad_token='<|endoftext|>')
    return SimpleNamespace(
        tokenizer=tokenizer,
        model_info=SimpleNamespace(config={}, task_type='causal_lm', max_model_len=8192),
        model_meta=SimpleNamespace(is_multimodal=False))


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

TOOL_CALL_MESSAGES = [{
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
}]

# The official LFM3 chat template (LiquidAI/LFM3-1.7B chat_template.jinja) renders every tool
# message as its own `<|im_start|>tool` turn; the results of one round are never merged.
EXPECTED_TOOL_TURNS = ('<|im_start|>tool\n'
                       '<tool_response>\n'
                       'sunny\n'
                       '</tool_response><|im_end|>\n'
                       '<|im_start|>tool\n'
                       '<tool_response>\n'
                       '10am\n'
                       '</tool_response><|im_end|>\n')


class TestLFM3ToolResponseTurns(unittest.TestCase):

    def test_standalone_tool_responses_render_one_turn_per_message(self):
        tool_messages = [{'role': 'tool', 'content': 'sunny'}, {'role': 'tool', 'content': '10am'}]
        rendered = agent_template_map['lfm3']()._format_standalone_tool_responses(tool_messages)
        self.assertEqual(''.join(rendered), EXPECTED_TOOL_TURNS)

    def test_tool_user_followup_keeps_one_turn_per_tool_message(self):
        processor = _byte_processor()
        template = get_template(processor, template_type='lfm3')
        # template_meta is attached lazily during encode (see Template._preprocess_tools).
        template.agent_template.template_meta = template.template_meta
        tool_messages = [{'role': 'tool', 'content': 'sunny'}, {'role': 'tool', 'content': '10am'}]
        user_messages = [{'role': 'user', 'content': 'thanks'}]
        rendered = template.agent_template._format_tool_user_followup(tool_messages, user_messages)
        text = ''.join(rendered)
        self.assertIn(EXPECTED_TOOL_TURNS, text)
        self.assertTrue(text.endswith('<|im_start|>user\nthanks<|im_end|>\n<|im_start|>assistant\n'))

    def test_encoded_training_round_matches_the_official_template(self):
        # Golden rendering produced by LiquidAI/LFM3-1.7B chat_template.jinja for the same
        # conversation (tool calls, two tool results, history turn).
        processor = _byte_processor()
        template = get_template(processor, template_type='lfm3')
        template.set_mode('train')
        messages = [{
            'role': 'system',
            'content': 'You are helpful.',
        }, {
            'role': 'user',
            'content': 'query',
        }] + TOOL_CALL_MESSAGES + [
            {
                'role': 'tool',
                'content': 'sunny',
            },
            {
                'role': 'tool',
                'content': '10am',
            },
            {
                'role': 'assistant',
                'content': 'done',
                'loss': False,
            },
        ]
        encoded = template.encode({'messages': messages, 'tools': TOOLS, 'add_eos': False})
        text = processor.tokenizer.decode(encoded['input_ids'])
        self.assertIn(EXPECTED_TOOL_TURNS, text)
        expected = ('<|startoftext|><|im_start|>system\n'
                    'You are helpful.\n\n'
                    '<tools>\n'
                    '{"name": "get_weather", "description": "Get weather", "parameters": '
                    '{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}\n'
                    '{"name": "get_time", "description": "Get time", "parameters": {"type": "object", '
                    '"properties": {}}}\n'
                    '</tools><|im_end|>\n'
                    '<|im_start|>user\n'
                    'query<|im_end|>\n'
                    '<|im_start|>assistant\n'
                    '<think></think>Let me check.<tool_call>\n'
                    '<function=get_weather>\n'
                    '<parameter=city>\n'
                    'Beijing\n'
                    '</parameter>\n'
                    '</function>\n'
                    '</tool_call>\n\n'
                    '<tool_call>\n'
                    '<function=get_time>\n'
                    '</function>\n'
                    '</tool_call><|im_end|>\n' + EXPECTED_TOOL_TURNS + '<|im_start|>assistant\n'
                    '<think></think>done')
        self.assertEqual(text, expected)


if __name__ == '__main__':
    unittest.main()
