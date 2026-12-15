# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from unittest.mock import Mock, patch

from swift.model import patcher

GIB = 1024**3


@unittest.skipUnless(patcher.transformers_5, 'Transformers 5 device mapping')
class TestMpDdpDeviceMap(unittest.TestCase):

    def test_filters_unsupported_placement_params(self):

        def estimate(model, max_memory, *, low_zero, no_split_module_classes):
            return {0: GIB}

        self._check_forwarding(estimate, None)

    def test_preserves_supported_placement_params(self):

        def estimate(model, max_memory, *, low_zero, no_split_module_classes, no_placement_params):
            self.assertEqual(no_placement_params, {'weight'})
            return {0: GIB}

        self._check_forwarding(estimate, {'weight'})

    def _check_forwarding(self, estimate, placement):
        from transformers.integrations import accelerate as tf_accelerate

        model = torch.nn.Linear(2, 2)
        memory = {0: 2 * GIB}
        with patch.object(patcher, '_mp_ddp_patched', False), \
                patch.object(patcher, 'is_mp_ddp', return_value=True), \
                patch.object(patcher, 'get_device_count', return_value=4), \
                patch.object(patcher, 'get_dist_setting', return_value=(0, 0, 2, 2)), \
                patch.object(patcher, '_get_max_memory', return_value=memory), \
                patch.object(patcher, '_sync_max_memory', return_value=memory), \
                patch.object(patcher.DDP, '__init__'), \
                patch.object(patcher.trainer.Accelerator, '__init__'), \
                patch.object(patcher.trainer.Accelerator, 'verify_device_map'), \
                patch.object(tf_accelerate, 'get_balanced_memory', estimate), \
                patch.object(tf_accelerate, 'infer_auto_device_map') as infer:
            patcher.patch_mp_ddp()
            tf_accelerate.infer_auto_device_map(
                model, no_split_module_classes={'Linear'}, no_placement_params=placement)
            infer.assert_called_once_with(
                model, {0: GIB}, verbose=False, no_split_module_classes={'Linear'}, no_placement_params=placement)


class TestMpDdpMaxMemory(unittest.TestCase):
    """`_get_max_memory` must query the active accelerator, not a pinned CUDA namespace."""

    @patch.object(patcher, 'get_device_count', return_value=1)
    def test_resolves_memory_through_the_active_accelerator(self, _):
        device_api = Mock()
        device_api.mem_get_info.return_value = (8 * GIB, 16 * GIB)

        with patch.object(patcher, 'get_device', return_value=torch.device('cpu')), \
                patch.object(patcher, 'get_torch_device', return_value=device_api):
            max_memory = patcher._get_max_memory([0])

        self.assertEqual(max_memory[0], 8 * GIB)
        device_api.mem_get_info.assert_called_once_with(0)

    @patch.object(patcher, 'get_device_count', return_value=2)
    def test_devices_outside_the_shard_report_zero(self, _):
        device_api = Mock()
        device_api.mem_get_info.return_value = (4 * GIB, 8 * GIB)

        with patch.object(patcher, 'get_device', return_value=torch.device('cpu')), \
                patch.object(patcher, 'get_torch_device', return_value=device_api):
            max_memory = patcher._get_max_memory([1])

        self.assertEqual(max_memory[0], 0)
        self.assertEqual(max_memory[1], 4 * GIB)
        device_api.mem_get_info.assert_called_once_with(1)

    @patch.object(patcher, 'get_device_count', return_value=1)
    def test_reports_available_cpu_memory(self, _):
        device_api = Mock()
        device_api.mem_get_info.return_value = (1 * GIB, 2 * GIB)

        with patch.object(patcher, 'get_device', return_value=torch.device('cpu')), \
                patch.object(patcher, 'get_torch_device', return_value=device_api):
            max_memory = patcher._get_max_memory([0])

        self.assertGreater(max_memory['cpu'], 0)


if __name__ == '__main__':
    unittest.main()
