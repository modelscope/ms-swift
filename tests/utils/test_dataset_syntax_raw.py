# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.dataset.dataset_syntax import DatasetSyntax


class TestDatasetSyntaxGetRaw(unittest.TestCase):

    def test_get_raw_round_trip(self):
        for raw in ('org/dataset', 'org/dataset:subset', 'org/dataset:subset1/subset2', 'org/dataset#100',
                    'org/dataset:subset#100', 'org/dataset:subset1/subset2#100'):
            with self.subTest(raw=raw):
                self.assertEqual(DatasetSyntax.parse(raw).get_raw(), raw)

    def test_get_raw_does_not_add_colon_without_subsets(self):
        self.assertEqual(DatasetSyntax.parse('org/dataset#10').get_raw(), 'org/dataset#10')

    def test_get_raw_preserves_parsed_fields(self):
        dataset_syntax = DatasetSyntax.parse('org/dataset:subset1/subset2#100')
        self.assertEqual(dataset_syntax.dataset, 'org/dataset')
        self.assertEqual(dataset_syntax.subsets, ['subset1', 'subset2'])
        self.assertEqual(dataset_syntax.dataset_sample, 100)


if __name__ == '__main__':
    unittest.main()
