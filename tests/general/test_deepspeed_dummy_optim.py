# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from accelerate.utils import is_deepspeed_available
from types import SimpleNamespace
from unittest import mock

from swift.optimizers.base import OptimizerCallback
from swift.trainers.mixin import SwiftMixin


class TestDeepSpeedDummyOptim(unittest.TestCase):

    def setUp(self):
        self.model = torch.nn.Linear(2, 1)
        self.trainer = object.__new__(SwiftMixin)
        self.trainer.model = self.model
        self.trainer.args = SimpleNamespace(optim='adamw_torch', weight_decay=0.01)
        self.trainer.optimizer_callback = OptimizerCallback(self.trainer.args, self.trainer)

    @unittest.skipUnless(is_deepspeed_available(), 'deepspeed is not installed')
    def test_dummy_optimizer_is_preserved(self):
        from accelerate.utils import DummyOptim

        optimizer = DummyOptim(self.model.parameters())
        self.trainer.optimizer = optimizer

        result = self.trainer.create_optimizer()

        self.assertIs(result, optimizer)
        self.assertFalse(hasattr(optimizer, 'param_groups'))

    def test_real_optimizer_still_filters_empty_groups(self):
        optimizer = torch.optim.AdamW([
            {
                'params': list(self.model.parameters()),
                'lr': 1e-5
            },
            {
                'params': [],
                'lr': 1e-5
            },
        ])
        self.trainer.optimizer = optimizer

        result = self.trainer.create_optimizer()

        self.assertIs(result, optimizer)
        self.assertEqual(len(optimizer.param_groups), 1)

    def test_optimizer_setup_without_deepspeed(self):
        optimizer = torch.optim.AdamW([
            {
                'params': list(self.model.parameters()),
                'lr': 1e-5
            },
            {
                'params': [],
                'lr': 1e-5
            },
        ])
        self.trainer.optimizer = optimizer

        with mock.patch('accelerate.utils.is_deepspeed_available', return_value=False):
            result = self.trainer.create_optimizer()

        self.assertIs(result, optimizer)
        self.assertEqual(len(optimizer.param_groups), 1)


if __name__ == '__main__':
    unittest.main()
