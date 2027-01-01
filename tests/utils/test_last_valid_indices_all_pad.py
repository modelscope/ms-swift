import unittest

import torch

from swift.utils.torch_utils import get_last_valid_indices


class TestLastValidIndicesAllPad(unittest.TestCase):

    def test_all_padding_rows_return_minus_one(self):
        mask = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(get_last_valid_indices(mask).tolist(), [-1, 0, -1])

    def test_right_and_left_padding_unchanged(self):
        mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]])
        self.assertEqual(get_last_valid_indices(mask).tolist(), [2, 4])


if __name__ == '__main__':
    unittest.main()
