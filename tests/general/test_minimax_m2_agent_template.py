# Copyright (c) ModelScope Contributors. All rights reserved.
import json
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

# Golden rendering produced by the official MiniMax-M2 chat_template.jinja (identical in
# M2.1/M2.5/M2.7) for the same conversation. Key points:
# - a '\n' separates the assistant content from <minimax:tool_call> unconditionally;
# - a tool call with empty arguments renders as '<invoke name="...">\n</invoke>' with no
#   blank line between the invoke open and close tags.
GOLDEN_TOOL_REGION = ('Let me check.\n'
                      '<minimax:tool_call>\n'
                      '<invoke name="get_weather">\n'
                      '<parameter name="city">Beijing</parameter>\n'
                      '</invoke>\n'
                      '<invoke name="get_time">\n'
                      '</invoke>\n'
                      '</minimax:tool_call>[e~[\n'
                      ']~b]tool\n'
                      '<response>sunny</response>\n'
                      '<response>10am</response>[e~[\n')


def _byte_processor():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='[e~[', pad_token='<|endoftext|>')
    return SimpleNamespace(
        tokenizer=tokenizer,
        model_info=SimpleNamespace(config={}, task_type='causal_lm', max_model_len=8192),
        model_meta=SimpleNamespace(is_multimodal=False))


class TestMinimaxM2ToolCallFormatting(unittest.TestCase):

    def test_tool_call_prefix_is_unconditional(self):
        # The official jinja renders `{{- '\n' ~ toolcall_begin_token ~ '\n' }}` regardless of
        # whether the assistant produced any content before the calls.
        agent_template = agent_template_map['minimax_m2']()
        tool_content = '<minimax:tool_call>\n<invoke name="f">\n</invoke>\n</minimax:tool_call>'
        for pre_message in [
            {
                'role': 'assistant',
                'content': 'Let me check.'
            },
            {
                'role': 'assistant',
                'content': ''
            },
                None,
        ]:
            with self.subTest(pre_message=pre_message):
                self.assertEqual(agent_template._add_tool_call_prefix(tool_content, pre_message), '\n' + tool_content)

    def test_empty_arguments_have_no_extra_blank_line(self):
        message = {'role': 'tool_call', 'content': json.dumps({'name': 'get_time', 'arguments': {}})}
        rendered = agent_template_map['minimax_m2']()._format_tool_calls([message])
        self.assertEqual(rendered, '<minimax:tool_call>\n<invoke name="get_time">\n</invoke>\n</minimax:tool_call>')

    def test_encoded_training_round_matches_the_official_template(self):
        processor = _byte_processor()
        template = get_template(processor, template_type='minimax_m2')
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
        # The system/user region comes before the tool region; check both.
        self.assertIn(']~b]user\nquery[e~[\n]~b]ai\n', text)
        self.assertIn(GOLDEN_TOOL_REGION, text)


if __name__ == '__main__':
    unittest.main()
