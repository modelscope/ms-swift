# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest

from swift.rl_core.advantage import compute_advantages, compute_advantages_dynamic


class TestGRPOAdvantage(unittest.TestCase):

    def test_constant_and_close_rewards(self):
        # Six copies of 0.9 can have a different float32 mean. The second group has a real, small gap.
        rewards = torch.tensor([0.9] * 6 + [0., 1e-6] * 3)
        weights = torch.ones(1)
        fixed, _ = compute_advantages(rewards[:, None], weights, num_generations=6)
        # The repeated request uses its last reward and must receive the same advantage in both positions.
        dynamic, _ = compute_advantages_dynamic(
            torch.cat([torch.ones(1), rewards])[:, None],
            weights,
            prompt_ids=['a'] * 7 + ['b'] * 6,
            request_ids=['0'] + [str(i) for i in range(12)])
        torch.testing.assert_close(fixed[:6], torch.zeros(6), rtol=0, atol=0)
        torch.testing.assert_close(dynamic[:7], torch.zeros(7), rtol=0, atol=0)
        signal = rewards[6:]
        expected = (signal - signal.mean()) / (signal.std() + 1e-4)
        torch.testing.assert_close(fixed[6:], expected)
        torch.testing.assert_close(dynamic[7:], expected)
