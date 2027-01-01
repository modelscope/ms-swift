import unittest

import torch

from swift.utils.transformers_utils import get_model_parameter_info


class TestModelParameterInfoZero(unittest.TestCase):

    def test_parameterless_model_does_not_divide_by_zero(self):
        info = get_model_parameter_info(torch.nn.Module())
        self.assertIn('0.0000M Params', info)
        self.assertIn('[0.0000%]', info)

    def test_normal_model_unchanged(self):
        info = get_model_parameter_info(torch.nn.Linear(2, 2))
        self.assertIn('[100.0000%]', info)


if __name__ == '__main__':
    unittest.main()
