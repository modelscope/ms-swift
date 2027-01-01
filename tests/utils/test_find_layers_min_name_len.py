import unittest

import torch.nn as nn

from swift.utils.transformers_utils import find_layers


class _NestedModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.a = nn.Module()
        self.a.b = nn.Module()
        self.a.b.c = nn.Linear(2, 2)
        self.other = nn.ReLU()


class TestFindLayersMinNameLen(unittest.TestCase):

    def test_min_name_len_larger_than_name_depth(self):
        model = _NestedModel()
        names = find_layers(model, lambda name, m: isinstance(m, nn.Linear), min_name_len=5)
        self.assertEqual(names, ['a.b.c'])

    def test_default_behavior_unchanged(self):
        model = _NestedModel()
        names = find_layers(model, lambda name, m: isinstance(m, nn.Linear))
        self.assertEqual(names, ['c'])


if __name__ == '__main__':
    unittest.main()
