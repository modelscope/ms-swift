# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from swift.utils.torch_utils import synchronize, time_synchronize


def _patch_availability(**available):
    flags = ('npu', 'musa', 'cuda', 'mps')
    stack = ExitStack()
    for flag in flags:
        name = f'is_torch_{flag}_available'
        stack.enter_context(patch(f'swift.utils.torch_utils.{name}', return_value=available.get(flag, False)))
    return stack


class TestSynchronize(unittest.TestCase):

    def test_cpu_is_noop(self):
        with _patch_availability(), \
                patch('torch.cuda.synchronize') as mock_cuda_sync, \
                patch('torch.mps.synchronize') as mock_mps_sync:
            self.assertIsNone(synchronize())

        mock_cuda_sync.assert_not_called()
        mock_mps_sync.assert_not_called()

    def test_time_synchronize_on_cpu(self):
        with _patch_availability():
            self.assertIsInstance(time_synchronize(), float)

    def test_cuda(self):
        with _patch_availability(cuda=True), patch('torch.cuda.synchronize') as mock_cuda_sync:
            synchronize('cuda:0')

        mock_cuda_sync.assert_called_once_with('cuda:0')

    def test_mps(self):
        with _patch_availability(mps=True), \
                patch('torch.mps.synchronize') as mock_mps_sync, \
                patch('torch.cuda.synchronize') as mock_cuda_sync:
            synchronize()

        mock_mps_sync.assert_called_once_with()
        mock_cuda_sync.assert_not_called()

    def test_npu_and_musa(self):
        import torch
        npu = MagicMock()
        with _patch_availability(npu=True), patch.object(torch, 'npu', npu, create=True):
            synchronize()
        npu.synchronize.assert_called_once_with(None)

        musa = MagicMock()
        with _patch_availability(musa=True), patch.object(torch, 'musa', musa, create=True):
            synchronize()
        musa.synchronize.assert_called_once_with(None)


if __name__ == '__main__':
    unittest.main()
