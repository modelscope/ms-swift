import unittest
from types import SimpleNamespace

from swift.template.utils import update_generation_config_eos_token


def _make_template(stop_words):
    return SimpleNamespace(template_meta=SimpleNamespace(stop_words=stop_words),
                           _tokenize=lambda text: [{'<|endoftext|>': 999}.get(text, 123)])


class TestUpdateGenerationConfigEosToken(unittest.TestCase):

    def test_tuple_eos_token_id_is_supported(self):
        generation_config = SimpleNamespace(eos_token_id=(1, 2))
        update_generation_config_eos_token(generation_config, _make_template(['<|endoftext|>']))
        self.assertEqual(generation_config.eos_token_id, [1, 2, 999])

    def test_list_eos_token_id_is_not_mutated_in_place(self):
        original = [1, 2]
        generation_config = SimpleNamespace(eos_token_id=original)
        update_generation_config_eos_token(generation_config, _make_template(['<|endoftext|>']))
        self.assertEqual(original, [1, 2])
        self.assertEqual(generation_config.eos_token_id, [1, 2, 999])

    def test_existing_stop_word_keeps_single_int(self):
        generation_config = SimpleNamespace(eos_token_id=999)
        update_generation_config_eos_token(generation_config, _make_template(['<|endoftext|>']))
        self.assertEqual(generation_config.eos_token_id, 999)


if __name__ == '__main__':
    unittest.main()
