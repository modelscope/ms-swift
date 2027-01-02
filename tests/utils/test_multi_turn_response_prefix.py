import unittest
from types import SimpleNamespace

from swift.rl_core.data import OnPolicySample
from swift.rlhf_trainers.utils import encode_sample, replace_assistant_response_with_ids
from swift.template import Template, TemplateMeta


class _TinyTokenizer:
    eos_token = '<|im_end|>'
    pad_token = '<|endoftext|>'
    eos_token_id = 1
    pad_token_id = 0
    model_max_length = 1024

    def __init__(self):
        self._vocab = {
            '<|endoftext|>': 0,
            '<|im_end|>': 1,
            '<|im_start|>': 2,
            'user': 3,
            'assistant': 4,
            '\n': 5,
            '<think>': 6,
            '</think>': 7,
            'Q1': 10,
            'A': 11,
            'Q2': 12,
            'B': 13,
            'a': 14,
        }
        self._id_to_token = {v: k for k, v in self._vocab.items()}
        self._tokens = sorted(self._vocab.keys(), key=len, reverse=True)
        self.tokenizer = self
        self.model_info = SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=1024)
        self.model_meta = SimpleNamespace(is_multimodal=False, template='tiny_non_think')

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token)

    def encode(self, text, add_special_tokens=False):
        ids = []
        i = 0
        while i < len(text):
            for tok in self._tokens:
                if text.startswith(tok, i):
                    ids.append(self._vocab[tok])
                    i += len(tok)
                    break
            else:
                raise ValueError(f'Unknown token at: {text[i:]!r}')
        return ids

    def decode(self, token_ids, **kwargs):
        return ''.join(self._id_to_token.get(token_id, '') for token_id in token_ids)

    def __call__(self, text, **kwargs):
        return {'input_ids': self.encode(text, add_special_tokens=False)}


class TestMultiTurnResponsePrefix(unittest.TestCase):

    def test_non_thinking_prefix_is_added_to_every_generated_assistant_turn(self):
        messages = [
            {
                'role': 'user',
                'content': 'Q1'
            },
            {
                'role': 'assistant',
                'content': 'A'
            },
            {
                'role': 'user',
                'content': 'Q2'
            },
            {
                'role': 'assistant',
                'content': 'B'
            },
        ]

        result = replace_assistant_response_with_ids(
            messages,
            completion_ids=[[11], [12]],
            loss_mask=[[1], [1]],
            non_thinking_prefix_ids=[9, 8],
        )

        self.assertEqual(result[1]['content'], {'loss_scale': [0, 0, 1], 'token_ids': [9, 8, 11]})
        self.assertEqual(result[3]['content'], {'loss_scale': [0, 0, 1], 'token_ids': [9, 8, 12]})

    def test_each_turn_handles_an_existing_masked_prefix_independently(self):
        messages = [
            {
                'role': 'user',
                'content': 'Q1'
            },
            {
                'role': 'assistant',
                'content': 'A'
            },
            {
                'role': 'user',
                'content': 'Q2'
            },
            {
                'role': 'assistant',
                'content': 'B'
            },
        ]

        result = replace_assistant_response_with_ids(
            messages,
            completion_ids=[[9, 8, 11], [12]],
            loss_mask=[[0, 0, 1], [1]],
            non_thinking_prefix_ids=[9, 8],
        )

        self.assertEqual(result[1]['content'], {'loss_scale': [0, 0, 1], 'token_ids': [9, 8, 11]})
        self.assertEqual(result[3]['content'], {'loss_scale': [0, 0, 1], 'token_ids': [9, 8, 12]})

    def test_sampled_prefix_values_at_turn_start_are_preserved_as_actions(self):
        messages = [
            {
                'role': 'user',
                'content': 'Q1'
            },
            {
                'role': 'assistant',
                'content': 'A'
            },
        ]

        result = replace_assistant_response_with_ids(
            messages,
            completion_ids=[[9, 8, 11]],
            loss_mask=[[1, 1, 1]],
            non_thinking_prefix_ids=[9, 8],
        )

        self.assertEqual(
            result[1]['content'],
            {
                'loss_scale': [0, 0, 1, 1, 1],
                'token_ids': [9, 8, 9, 8, 11],
            },
        )

    def test_encode_sample_injects_masked_prefix_for_all_multi_turn_responses(self):
        tok = _TinyTokenizer()
        meta = TemplateMeta(
            template_type='tiny_non_think',
            prefix=[],
            prompt=['<|im_start|>user\n{{QUERY}}<|im_end|>\n<|im_start|>assistant\n'],
            chat_sep=['<|im_end|>\n'],
            suffix=['<|im_end|>'],
            is_thinking=True,
            default_enable_thinking=False,
            non_thinking_prefix='<think>\n\n</think>\n\n',
        )
        template = Template(tok, meta, loss_scale='default')
        template.set_mode('train')

        sample = OnPolicySample(
            messages=[
                {
                    'role': 'user',
                    'content': 'Q1'
                },
                {
                    'role': 'assistant',
                    'content': 'A'
                },
                {
                    'role': 'user',
                    'content': 'Q2'
                },
                {
                    'role': 'assistant',
                    'content': 'B'
                },
            ],
            response_token_ids=[[11], [13]],
            response_loss_mask=[[1], [1]],
        )
        enc = encode_sample(sample, template)
        prefix_ids = tok.encode('<think>\n\n</think>\n\n')
        input_ids = enc['input_ids']
        labels = enc['labels']

        # Both turn 1 (A=11) and turn 2 (B=13) must be preceded by the masked prefix
        idx_a = input_ids.index(11)
        idx_b = input_ids.index(13)
        self.assertEqual(input_ids[idx_a - len(prefix_ids):idx_a], prefix_ids)
        self.assertEqual(input_ids[idx_b - len(prefix_ids):idx_b], prefix_ids)
        self.assertEqual(labels[idx_a - len(prefix_ids):idx_a], [-100] * len(prefix_ids))
        self.assertEqual(labels[idx_b - len(prefix_ids):idx_b], [-100] * len(prefix_ids))
        self.assertEqual(labels[idx_a], 11)
        self.assertEqual(labels[idx_b], 13)
        # Original sample must remain unmutated
        self.assertEqual(sample.response_token_ids, [[11], [13]])
        self.assertEqual(sample.response_loss_mask, [[1], [1]])


if __name__ == '__main__':
    unittest.main()
