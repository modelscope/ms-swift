# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.template import get_template


def _make_tokenizer():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token='<|endoftext|>',
        pad_token='<|endoftext|>',
        additional_special_tokens=['<|im_start|>', '<|im_end|>', '<think>', '</think>'])
    tokenizer.model_info = SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=8192)
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False)
    return tokenizer


class TestPaddingFreeCuSeqLens(unittest.TestCase):
    """The collator builds the varlen metadata once per batch instead of per attention layer.

    See issue #10782.
    """

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _make_tokenizer()

    def _encode(self, template, texts):
        out = []
        for text in texts:
            out.append(
                template.encode(
                    {'messages': [
                        {
                            'role': 'user',
                            'content': 'q'
                        },
                        {
                            'role': 'assistant',
                            'content': text
                        },
                    ]},
                    return_length=True))
        return out

    def test_collator_emits_cu_seq_lens_for_cpu_batch(self):
        template = get_template(self.tokenizer, template_type='qwen3', padding_free=True)
        template.set_mode('train')
        encoded = self._encode(template, ['hello', 'world!'])
        total_len = sum(e['length'] for e in encoded)
        res = template._data_collator(encoded)

        self.assertIn('cu_seq_lens_q', res)
        self.assertIn('cu_seq_lens_k', res)
        cu = res['cu_seq_lens_q'].tolist()
        self.assertEqual(cu[0], 0)
        self.assertEqual(cu[-1], total_len)
        # max lengths are plain ints: no per-layer device sync on them
        self.assertIsInstance(res['max_length_q'], int)
        self.assertIsInstance(res['max_length_k'], int)

    def test_no_cu_seq_lens_without_padding_free(self):
        template = get_template(self.tokenizer, template_type='qwen3')
        template.set_mode('train')
        encoded = self._encode(template, ['hi'])
        res = template._data_collator(encoded)
        self.assertNotIn('cu_seq_lens_q', res)


if __name__ == '__main__':
    unittest.main()
