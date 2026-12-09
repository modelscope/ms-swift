# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from datasets import Dataset
from types import SimpleNamespace
from unittest.mock import patch

from swift.dataset.packing import PackingDataset


class TestOversizedPackWarning(unittest.TestCase):

    def _pack(self, lengths, strategy):
        dataset = Dataset.from_dict({'lengths': lengths})
        template = SimpleNamespace(max_length=100)
        with patch('swift.dataset.packing.logger') as logger:
            packed = PackingDataset(template, dataset, packing_length=100, packing_strategy=strategy)
        self.assertEqual(sorted(i for group in packed.packed_idx for i in group), list(range(len(lengths))))
        return packed, logger

    def test_oversized_sample_preserved(self):
        for strategy in ('sequential', 'binpack'):
            with self.subTest(strategy=strategy):
                packed, logger = self._pack([80, 150, 20], strategy)
                self.assertIn([1], packed.packed_idx)
                self.assertEqual(max(packed.packed_length), 150)
                logger.warning.assert_called_once()
                self.assertIn('1/', logger.warning.call_args.args[0])
                self.assertIn('maximum packed length: 150', logger.warning.call_args.args[0])

    def test_exact_length_is_not_oversized(self):
        for strategy in ('sequential', 'binpack'):
            with self.subTest(strategy=strategy):
                packed, logger = self._pack([100, 40, 60], strategy)
                self.assertLessEqual(max(packed.packed_length), 100)
                logger.warning.assert_not_called()

    def test_multi_sequence_row(self):
        packed, logger = self._pack([[80, 60], [20, 20]], 'sequential')
        self.assertEqual(packed.packed_length, [140, 40])
        logger.warning.assert_called_once()
        self.assertIn('1/2', logger.warning.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
