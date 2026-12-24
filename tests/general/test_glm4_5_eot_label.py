# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.template import get_template


def _make_glm_tokenizer():
    # A byte-level GLM tokenizer keeps this regression independent of model downloads
    # while exercising the `<|user|>` turn terminator splice.
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token='<|endoftext|>',
        pad_token='<|endoftext|>',
        additional_special_tokens=[
            '[gMASK]', '<sop>', '<|system|>', '<|user|>', '<|assistant|>', '<|observation|>', '<think>', '</think>'
        ])
    tokenizer.model_info = SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=8192)
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False)
    return tokenizer


class TestGLM4_5EndOfTurnLabel(unittest.TestCase):
    """GLM-4.5/4.6 (`glm4_5`) must keep the turn-terminating `<|user|>` token in labels.

    The model stops generating on `<|user|>` (see the shipped generation_config.json
    stop tokens), so without it in the supervised tokens the model is never taught to
    stop. See issue #10875.
    """

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _make_glm_tokenizer()

    def _supervised_text(self, messages, template_type='glm4_5'):
        template = get_template(self.tokenizer, template_type=template_type)
        template.set_mode('train')
        encoded = template.encode({'messages': messages})
        return self.tokenizer.decode([t for t in encoded['labels'] if t != -100])

    def test_single_turn_trains_turn_terminator(self):
        supervised = self._supervised_text([
            {
                'role': 'user',
                'content': 'hi'
            },
            {
                'role': 'assistant',
                'content': 'hello'
            },
        ])
        self.assertTrue(supervised.endswith('hello<|user|>'), supervised)

    def test_every_answer_trains_turn_terminator(self):
        supervised = self._supervised_text([
            {
                'role': 'user',
                'content': 'hi'
            },
            {
                'role': 'assistant',
                'content': 'hello'
            },
            {
                'role': 'user',
                'content': 'again'
            },
            {
                'role': 'assistant',
                'content': 'world'
            },
        ])
        self.assertEqual(supervised.count('<|user|>'), 2, supervised)
        self.assertTrue(supervised.endswith('world<|user|>'), supervised)

    def test_masked_final_answer_has_no_stop_target(self):
        # A masked (unsupervised) final answer must not get a stop label from the
        # separately appended suffix; only the first answer contributes one.
        messages = [
            {
                'role': 'user',
                'content': 'first'
            },
            {
                'role': 'assistant',
                'content': 'one'
            },
            {
                'role': 'user',
                'content': 'second'
            },
            {
                'role': 'assistant',
                'content': 'two',
                'loss': False
            },
        ]
        self.assertEqual(self._supervised_text(messages).count('<|user|>'), 1)
        for key, value in (('loss_scale', 0.0), ):
            masked = [dict(m) for m in messages]
            masked[-1].pop('loss')
            masked[-1][key] = value
            self.assertEqual(self._supervised_text(masked).count('<|user|>'), 1)

    def test_stop_token_id_is_unchanged(self):
        template = get_template(self.tokenizer, template_type='glm4_5')
        self.assertEqual(template.template_meta.stop_token_id, self.tokenizer.eos_token_id)

    def test_preference_answers_train_the_turn_terminator(self):
        stop = self.tokenizer.convert_tokens_to_ids('<|user|>')
        for mode, extra, sides in (
            ('rlhf', {
                'rejected_response': 'goodbye'
            }, ('chosen', 'rejected')),
            ('kto', {
                'label': True
            }, ('chosen', )),
        ):
            with self.subTest(mode=mode):
                template = get_template(self.tokenizer, template_type='glm4_5')
                template.set_mode(mode)
                messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}]
                encoded = template.encode({'messages': messages, **extra})
                for side in sides:
                    self.assertEqual(encoded[f'{side}_input_ids'][-1], stop)
                    self.assertEqual(encoded[f'{side}_labels'][-1], stop)
                if mode == 'kto':
                    self.assertIs(encoded['label'], True)


if __name__ == '__main__':
    unittest.main()
