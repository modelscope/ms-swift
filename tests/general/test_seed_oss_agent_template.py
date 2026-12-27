# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.agent_template.seed_oss import SeedAgentTemplate
from swift.template import get_template


def _byte_processor():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<seed:eos>', pad_token='<seed:pad>')
    return SimpleNamespace(
        tokenizer=tokenizer,
        model_info=SimpleNamespace(config={}, task_type='causal_lm', max_model_len=8192),
        model_meta=SimpleNamespace(is_multimodal=False))


class TestSeedOssAgentTemplateBinding(unittest.TestCase):

    def test_template_binds_seed_agent_template_automatically(self):
        # Every other tool-capable template binds its agent template in the meta; seed_oss
        # missed it, so accessing template.agent_template raised a ValueError and users had
        # to pass `--agent_template seed_oss` manually.
        template = get_template(_byte_processor(), template_type='seed_oss')
        self.assertIsInstance(template.agent_template, SeedAgentTemplate)

    def test_encode_with_tools_does_not_raise(self):
        template = get_template(_byte_processor(), template_type='seed_oss')
        template.set_mode('train')
        tools = [{
            'type': 'function',
            'function': {
                'name': 'get_time',
                'description': 'Get time',
                'parameters': {
                    'type': 'object',
                    'properties': {}
                }
            },
        }]
        messages = [{
            'role': 'user',
            'content': 'query',
        }, {
            'role': 'assistant',
            'content': '',
            'loss': False,
            'tool_calls': [{
                'type': 'function',
                'function': {
                    'name': 'get_time',
                    'arguments': {},
                },
            }],
        }, {
            'role': 'tool',
            'content': '10am',
        }]
        encoded = template.encode({'messages': messages, 'tools': tools, 'add_eos': False})
        text = template.processor.tokenizer.decode(encoded['input_ids'])
        self.assertIn('<seed:tool_call>\n<function=get_time>\n</function>\n</seed:tool_call>', text)
        self.assertIn('<seed:bos>tool\n10am<seed:eos>', text)

    def test_tool_call_round_trip(self):
        agent_template = SeedAgentTemplate()
        functions = agent_template.get_toolcall('<seed:tool_call>\n<function=get_time>\n</function>\n</seed:tool_call>')
        self.assertEqual(len(functions), 1)
        self.assertEqual(functions[0].name, 'get_time')


if __name__ == '__main__':
    unittest.main()
