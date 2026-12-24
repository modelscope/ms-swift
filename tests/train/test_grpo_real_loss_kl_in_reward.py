# Regression test for ms-swift issue #10690
# With beta>0 and kl_in_reward=True, per_token_kl is None (KL is folded into the
# reward instead). The REAL loss branch must skip the KL term instead of doing
# None * Tensor, which crashes training on the very first step.

import unittest

import torch


def real_loss_kl_term_old(beta, per_token_kl, completion_mask, loss):
    """Current (buggy) branch from grpo_trainer.py:1127-1129."""
    if beta != 0.0:
        kl_loss = (per_token_kl * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        loss = loss + kl_loss * beta
    return loss


def real_loss_kl_term_fixed(beta, per_token_kl, completion_mask, loss):
    """Fixed branch: guard like the main per-token path at line 1067."""
    if beta != 0.0 and per_token_kl is not None:
        kl_loss = (per_token_kl * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        loss = loss + kl_loss * beta
    return loss


class TestRealLossKlInReward(unittest.TestCase):
    def test_kl_in_reward_does_not_crash(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        completion_mask = torch.ones(4, 8, device=device)
        beta = 0.01
        per_token_kl = None  # kl_in_reward=True -> KL folded into reward

        # Old implementation crashes
        with self.assertRaises(TypeError):
            real_loss_kl_term_old(beta, per_token_kl, completion_mask, torch.tensor(1.0, device=device))

        # Fixed implementation skips the KL term
        out = real_loss_kl_term_fixed(beta, per_token_kl, completion_mask, torch.tensor(1.0, device=device))
        self.assertAlmostEqual(out.item(), 1.0, places=6)

    def test_normal_kl_path_unchanged(self):
        """When per_token_kl exists, old and new behave identically."""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        completion_mask = torch.ones(4, 8, device=device)
        per_token_kl = torch.randn(4, 8, device=device) * 0.1
        beta = 0.01
        base = torch.tensor(1.0, device=device)
        old = real_loss_kl_term_old(beta, per_token_kl, completion_mask, base.clone())
        new = real_loss_kl_term_fixed(beta, per_token_kl, completion_mask, base.clone())
        torch.testing.assert_close(old, new)


if __name__ == '__main__':
    unittest.main()
