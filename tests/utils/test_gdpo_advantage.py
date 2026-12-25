import torch
import unittest

from swift.rl_core.advantage import compute_advantages


class TestGDPOAdvantage(unittest.TestCase):

    def _advantages(self, num_generations):
        # Prompt 0: accuracy varies within the group. Prompt 1: every completion is wrong.
        # The format reward is constant within each group, so it carries no signal.
        accuracy = torch.cat([torch.tensor([1., 0.] * num_generations)[:num_generations], torch.zeros(num_generations)])
        fmt = torch.cat([torch.full((num_generations, ), 0.9), torch.full((num_generations, ), 0.3)])
        rewards_per_func = torch.stack([accuracy, fmt], dim=1)
        advantages, _ = compute_advantages(
            rewards_per_func, torch.ones(2), num_generations, advantage_estimator='grpo', scale_rewards='gdpo')
        return advantages

    def test_constant_reward_in_group_gives_no_advantage(self):
        # For these group sizes the float32 group mean of 0.3 or 0.9 is not exact.
        for num_generations in (6, 7, 12):
            with self.subTest(num_generations=num_generations):
                advantages = self._advantages(num_generations)
                torch.testing.assert_close(
                    advantages[num_generations:], torch.zeros(num_generations), atol=1e-6, rtol=0)

    def test_group_with_signal_keeps_its_advantages(self):
        # The group with varying accuracy keeps nonzero advantages, equal for equal rewards.
        advantages = self._advantages(6)
        self.assertGreater(advantages[:6].abs().min().item(), 0.5)
        torch.testing.assert_close(advantages[0:6:2], advantages[0:1].expand(3))


if __name__ == '__main__':
    unittest.main()
