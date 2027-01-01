import unittest

import numpy as np
import torch

from swift.metrics.utils import MeanMetric


class TestMeanMetricNdim(unittest.TestCase):

    def test_multidimensional_tensor_counts_all_elements(self):
        metric = MeanMetric()
        metric.update(torch.ones(2, 3))
        self.assertEqual(metric.compute()['value'], 1.0)

    def test_multidimensional_numpy_array_counts_all_elements(self):
        metric = MeanMetric()
        metric.update(np.array([[1., 2.], [3., 4.]]))
        self.assertEqual(metric.compute()['value'], 2.5)

    def test_scalar_and_1d_unchanged(self):
        metric = MeanMetric()
        metric.update(torch.tensor(4.))
        metric.update([2., 6.])
        self.assertEqual(metric.compute()['value'], 4.0)


if __name__ == '__main__':
    unittest.main()
