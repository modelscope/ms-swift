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

# Golden rendering produced by the official inclusionAI/Ling-3.0 chat_template.jinja for the
# tool region of a two-tool-call round. Key points:
# - the tool preamble ends with '</tool_call>' and the thinking option follows on the next line;
# - the assistant content and the first tool call are separated by '\n' (content is non-empty);
# - a call renders '<tool_call>{name}\n' before its arguments, so a call without arguments
#   renders '<tool_call>get_time\n\n</tool_call>'.
GOLDEN_TOOL_REGION = ('</tool_call>\ndetailed thinking off<|role_end|>')
GOLDEN_ASSISTANT_TURN = ('Let me check.\n'
                         '<tool_call>get_weather\n'
                         '<arg_key>city</arg_key>\n'
                         '<arg_value>Beijing</arg_value>\n'
                         '</tool_call>\n'
                         '<tool_call>get_time\n'
                         '\n'
                         '</tool_call>'
                         '<|role_end|>'
                         '<role>OBSERVATION</role>\n'
                         '<tool_response>\nsunny\n</tool_response>\n'
                         '<tool_response>\n10am\n</tool_response>'
                         '<|role_end|>')


def _byte_processor():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<|role_end|>', pad_token='<|endoftext|>')
    return SimpleNamespace(
        tokenizer=tokenizer,
        model_info=SimpleNamespace(config={}, task_type='causal_lm', max_model_len=8192),
        model_meta=SimpleNamespace(is_multimodal=False))


class TestLing3ToolCallRendering(unittest.TestCase):

    def test_format_example_has_no_trailing_newline(self):
        # The jinja preamble string ends with '</tool_call>' and the thinking option follows.
        agent_template = agent_template_map['ling3']()
        rendered = agent_template._format_tools(TOOLS, system='You are helpful.')
        self.assertTrue(rendered.endswith('</tool_call>'))
        self.assertNotIn('</tool_call>\n\n', rendered)

    def test_tool_call_renders_newline_after_function_name(self):
        agent_template = agent_template_map['ling3']()
        rendered = agent_template._format_tool_calls([{
            'role': 'tool_call',
            'content': '{"name": "get_time", "arguments": {}}'
        }])
        self.assertEqual(rendered, '<tool_call>get_time\n\n</tool_call>')
        rendered = agent_template._format_tool_calls([{
            'role':
            'tool_call',
            'content':
            '{"name": "get_weather", "arguments": {"city": "Beijing"}}'
        }])
        self.assertEqual(
            rendered, '<tool_call>get_weather\n<arg_key>city</arg_key>'
            '\n<arg_value>Beijing</arg_value>\n</tool_call>')

    def test_tool_call_prefix_follows_assistant_content(self):
        agent_template = agent_template_map['ling3']()
        self.assertEqual(
            agent_template._add_tool_call_prefix('<tc/>', {
                'role': 'assistant',
                'content': 'hi'
            }), '\n<tc/>')
        self.assertEqual(agent_template._add_tool_call_prefix('<tc/>', {'role': 'assistant', 'content': ''}), '<tc/>')
        self.assertEqual(agent_template._add_tool_call_prefix('<tc/>', None), '<tc/>')

    def test_encoded_training_round_matches_the_official_template(self):
        processor = _byte_processor()
        template = get_template(processor, template_type='ling3')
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
        self.assertIn(GOLDEN_ASSISTANT_TURN, text)


if __name__ == '__main__':
    unittest.main()
