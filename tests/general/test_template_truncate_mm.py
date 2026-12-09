# Copyright (c) ModelScope Contributors. All rights reserved.
import itertools
import torch
import unittest

from swift.template.base import Template


def _groupby_mm_runs(mm_token_type_ids: torch.Tensor):
    return [(val, sum(1 for _ in grp)) for val, grp in itertools.groupby(mm_token_type_ids.tolist()) if val > 0]


class TestTemplateTruncateMultimodalBoundaries(unittest.TestCase):
    """Template._truncate must preserve visual delimiters so media runs do not merge."""

    @staticmethod
    def _make_template(max_length: int, placeholder_tokens=None):
        template = object.__new__(Template)
        template.max_length = max_length
        template.placeholder_tokens = [151655, 151656] if placeholder_tokens is None else list(placeholder_tokens)
        return template

    def test_right_truncation_keeps_vision_delimiters_and_separate_mm_runs(self):
        vs, img, ve = 151652, 151655, 151653
        # 3 images separated by text; max_length cuts inside text between image 1 and image 2.
        input_ids = [
            10,
            11,
            vs,
            img,
            img,
            ve,
            20,
            21,
            22,
            23,
            24,
            25,
            vs,
            img,
            img,
            img,
            ve,
            30,
            31,
            32,
            vs,
            img,
            img,
            ve,
            40,
            41,
        ]
        labels = list(input_ids)
        mm_types = torch.tensor([1 if t == img else 0 for t in input_ids], dtype=torch.long)
        encoded = {'mm_token_type_ids': mm_types, 'loss_scale': [1.0] * len(input_ids)}
        template = self._make_template(max_length=16)

        out_ids, out_labels = template._truncate(input_ids, labels, encoded, 'right')

        self.assertEqual(len(out_ids), 16)
        self.assertEqual(len(out_labels), 16)
        self.assertEqual(out_labels[0], -100)
        self.assertEqual(encoded['loss_scale'][0], 0)
        # All 3 images keep their surrounding <|vision_start|> / <|vision_end|> delimiters.
        self.assertEqual(out_ids.count(vs), 3)
        self.assertEqual(out_ids.count(ve), 3)
        # mm_token_type_ids retains 3 distinct runs of lengths (2, 3, 2), matching image_grid_thw.
        self.assertEqual(_groupby_mm_runs(encoded['mm_token_type_ids']), [(1, 2), (1, 3), (1, 2)])

    def test_left_truncation_keeps_vision_delimiters_and_separate_mm_runs(self):
        vs, img, ve = 151652, 151655, 151653
        input_ids = [
            10,
            11,
            vs,
            img,
            img,
            ve,
            20,
            21,
            vs,
            img,
            img,
            ve,
            30,
            31,
            32,
            33,
            34,
            35,
        ]
        labels = list(input_ids)
        mm_types = torch.tensor([1 if t == img else 0 for t in input_ids], dtype=torch.long)
        encoded = {'mm_token_type_ids': mm_types}
        template = self._make_template(max_length=12)

        out_ids, _ = template._truncate(input_ids, labels, encoded, 'left')

        self.assertEqual(len(out_ids), 12)
        self.assertEqual(out_ids.count(vs), 2)
        self.assertEqual(out_ids.count(ve), 2)
        self.assertEqual(_groupby_mm_runs(encoded['mm_token_type_ids']), [(1, 2), (1, 2)])
        # Left truncation retains the tail text tokens after the second image.
        self.assertEqual(out_ids[-4:], [32, 33, 34, 35])

    def test_text_only_truncation_unchanged(self):
        input_ids = [1, 2, 3, 4, 5, 6, 7, 8]
        labels = [1, 2, 3, 4, 5, 6, 7, 8]
        encoded = {}
        template = self._make_template(max_length=5, placeholder_tokens=[])

        out_r, lbl_r = template._truncate(input_ids, labels, encoded, 'right')
        self.assertEqual(out_r, [1, 2, 3, 4, 5])
        self.assertEqual(lbl_r, [-100, 2, 3, 4, 5])

        out_l, lbl_l = template._truncate(input_ids, labels, encoded, 'left')
        self.assertEqual(out_l, [4, 5, 6, 7, 8])
        self.assertEqual(lbl_l, [-100, 5, 6, 7, 8])

    def test_2d_and_list_mm_token_type_ids_do_not_broadcast_or_crash(self):
        vs, img, ve = 151652, 151655, 151653
        input_ids = [10, 11, vs, img, img, ve, 20, 21, 22, vs, img, ve, 30, 31]
        labels = list(input_ids)
        mm_list = [1 if t == img else 0 for t in input_ids]

        # 2D [1, L] tensor (emitted by several HF VL processors)
        encoded_2d = {'mm_token_type_ids': torch.tensor([mm_list], dtype=torch.long)}
        template = self._make_template(max_length=10)
        out_ids, _ = template._truncate(input_ids, labels, encoded_2d, 'right')
        self.assertEqual(len(out_ids), 10)
        self.assertEqual(out_ids.count(vs), 2)
        self.assertEqual(out_ids.count(ve), 2)
        self.assertEqual(tuple(encoded_2d['mm_token_type_ids'].shape), (1, 10))
        self.assertEqual(_groupby_mm_runs(encoded_2d['mm_token_type_ids'][0]), [(1, 2), (1, 1)])

        # Python list token types
        encoded_list = {'image_token_types': list(mm_list)}
        out_ids_l, _ = template._truncate(input_ids, labels, encoded_list, 'right')
        self.assertEqual(len(out_ids_l), 10)
        self.assertIsInstance(encoded_list['image_token_types'], list)
        self.assertEqual(len(encoded_list['image_token_types']), 10)
        self.assertEqual(_groupby_mm_runs(torch.tensor(encoded_list['image_token_types'])), [(1, 2), (1, 1)])

        # 2D Python list [[...]] token types (must also be sliced in sync with input_ids)
        encoded_2d_list = {'mm_token_type_ids': [list(mm_list)]}
        out_ids_2dl, _ = template._truncate(input_ids, labels, encoded_2d_list, 'right')
        self.assertEqual(len(out_ids_2dl), 10)
        self.assertIsInstance(encoded_2d_list['mm_token_type_ids'], list)
        self.assertEqual(len(encoded_2d_list['mm_token_type_ids']), 1)
        self.assertEqual(len(encoded_2d_list['mm_token_type_ids'][0]), 10)
        self.assertEqual(_groupby_mm_runs(torch.tensor(encoded_2d_list['mm_token_type_ids'][0])), [(1, 2), (1, 1)])

    def test_mismatched_mm_token_type_ids_shape_raises_value_error(self):
        input_ids = [10, 11, 12, 13, 14, 15, 16, 17]
        labels = list(input_ids)
        template = self._make_template(max_length=5)

        with self.assertRaises(ValueError):
            template._truncate(input_ids, labels, {'mm_token_type_ids': [0, 1, 0]}, 'right')

        with self.assertRaises(ValueError):
            template._truncate(input_ids, labels,
                               {'mm_token_type_ids': torch.zeros((2, len(input_ids)), dtype=torch.long)}, 'right')


if __name__ == '__main__':
    unittest.main()
