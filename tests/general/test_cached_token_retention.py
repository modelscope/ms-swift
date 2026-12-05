import unittest
from types import SimpleNamespace
from unittest.mock import patch
from datasets import Dataset

from swift.pipelines.utils import _select_dataset


class TestCachedTokenRetention(unittest.TestCase):

    def _filter(self, lengths, expected, log=None, strategy='delete', column='lengths'):
        args = SimpleNamespace(max_length=100, truncation_strategy=strategy)
        dataset = Dataset.from_dict({column: lengths})
        with patch('swift.pipelines.utils.logger') as logger:
            result = _select_dataset(args, dataset)
        self.assertEqual(list(result['lengths']), expected)
        if log is None:
            logger.info.assert_not_called()
        else:
            logger.info.assert_any_call(log)

    def test_scalar_lengths(self):
        self._filter([100, 100, 1000], [100, 100], 'Cached tokens retained: 200/1200 (16.67%)')

    def test_multi_sequence_lengths(self):
        self._filter([[80, 60], [150, 20], [10, 10]], [[80, 60], [10, 10]],
                     'Cached tokens retained: 160/330 (48.48%)')

    def test_all_removed(self):
        self._filter([200, 300], [], 'Cached tokens retained: 0/500 (0.00%)')

    def test_no_filter(self):
        self._filter([10, 20], [10, 20])
        self._filter([10, 200], [10, 200], strategy='left')
        self._filter([], [])

    def test_legacy_length_column(self):
        self._filter([100, 300], [100], 'Cached tokens retained: 100/400 (25.00%)', column='length')


if __name__ == '__main__':
    unittest.main()
