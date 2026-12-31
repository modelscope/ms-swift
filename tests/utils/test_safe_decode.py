# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.template import Template


class FakeTokenizer:

    def decode(self, input_ids, **kwargs):
        return ''.join(chr(96 + token) for token in input_ids)


class DummyTemplate(Template):

    def __init__(self, tokenizer, placeholder_tokens):
        self.processor = tokenizer
        self.placeholder_tokens = placeholder_tokens


class TestSafeDecode(unittest.TestCase):

    def setUp(self):
        self.template = DummyTemplate(FakeTokenizer(), [999, 998])

    def test_empty(self):
        self.assertEqual(self.template.safe_decode([]), '')

    def test_plain_tokens(self):
        self.assertEqual(self.template.safe_decode([1, 2, 3]), 'abc')

    def test_placeholder_between_text(self):
        self.assertEqual(self.template.safe_decode([1, 999, 2]), 'a[999 * 1]b')

    def test_repeated_placeholder_run(self):
        self.assertEqual(self.template.safe_decode([1, 999, 999, 2]), 'a[999 * 2]b')

    def test_distinct_placeholder_run(self):
        self.assertEqual(self.template.safe_decode([1, 999, 998, 2]), 'a[999 * 1][998 * 1]b')

    def test_distinct_placeholders_at_boundaries(self):
        self.assertEqual(self.template.safe_decode([999, 998, 1]), '[999 * 1][998 * 1]a')
        self.assertEqual(self.template.safe_decode([1, 999, 998]), 'a[999 * 1][998 * 1]')

    def test_negative_tokens(self):
        self.assertEqual(self.template.safe_decode([1, -100, -100, 2]), 'a[-100 * 2]b')


if __name__ == '__main__':
    unittest.main()
