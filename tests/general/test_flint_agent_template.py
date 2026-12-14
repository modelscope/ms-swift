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

# Golden rendering produced by the official RecursiveSI/flint chat_template.jinja for the
# tool region of a two-tool-call round. Key points:
# - consecutive tool calls are rendered back to back with no separator;
# - `<|observation|>` precedes **every** tool response (the first one closes the
#   assistant tool-call turn, each subsequent one opens its own turn).
GOLDEN_TOOL_REGION = ('Let me check.'
                      '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</arg_value></tool_call>'
                      '<tool_call>get_time</tool_call>'
                      '<|observation|>'
                      '<tool_response>sunny</tool_response>'
                      '<|observation|>'
                      '<tool_response>10am</tool_response>')


def _byte_processor():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token='<|end_of_text|>', pad_token='<|endoftext|>')
    return SimpleNamespace(
        tokenizer=tokenizer,
        model_info=SimpleNamespace(config={}, task_type='causal_lm', max_model_len=8192),
        model_meta=SimpleNamespace(is_multimodal=False))


class TestFlintToolResponseFormatting(unittest.TestCase):

    def test_every_tool_response_is_preceded_by_observation(self):
        # The official jinja renders `<|observation|><tool_response>...` inside the message
        # loop, i.e. one `<|observation|>` per tool message.
        agent_template = agent_template_map['flint']()
        _, res = agent_template._format_tool_responses('Let me check.', [
            {
                'role': 'tool',
                'content': 'sunny'
            },
            {
                'role': 'tool',
                'content': '10am'
            },
        ])
        self.assertEqual(res, [
            '<tool_response>sunny</tool_response>',
            '<|observation|>',
            '<tool_response>10am</tool_response>',
            '<|assistant|>',
        ])

    def test_standalone_tool_responses_have_one_observation_each(self):
        agent_template = agent_template_map['flint']()
        res = agent_template._format_standalone_tool_responses([
            {
                'role': 'tool',
                'content': 'sunny'
            },
            {
                'role': 'tool',
                'content': '10am'
            },
        ])
        self.assertEqual(res, [
            '<|observation|>',
            '<tool_response>sunny</tool_response>',
            '<|observation|>',
            '<tool_response>10am</tool_response>',
        ])

    def test_encoded_training_round_matches_the_official_template(self):
        processor = _byte_processor()
        template = get_template(processor, template_type='flint')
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
        encoded = template.encode({'messages': messages, 'tools': TOOLS, 'add_eos': False})
        text = processor.tokenizer.decode(encoded['input_ids'])
        self.assertIn(GOLDEN_TOOL_REGION, text)
        # Single-tool rounds are unchanged: the closing `<|observation|>` of the assistant
        # tool-call turn directly precedes the one tool response.
        single = [{
            'role': 'user',
            'content': 'query',
        }, {
            'role':
            'assistant',
            'content':
            'Let me check.',
            'loss':
            False,
            'tool_calls': [{
                'type': 'function',
                'function': {
                    'name': 'get_weather',
                    'arguments': {
                        'city': 'Beijing'
                    }
                },
            }],
        }, {
            'role': 'tool',
            'content': 'sunny',
        }, {
            'role': 'assistant',
            'content': 'done',
            'loss': False,
        }]
        encoded = template.encode({'messages': single, 'tools': TOOLS, 'add_eos': False})
        text = processor.tokenizer.decode(encoded['input_ids'])
        self.assertIn(
            '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</arg_value></tool_call>'
            '<|observation|><tool_response>sunny</tool_response><|assistant|>', text)


if __name__ == '__main__':
    unittest.main()
