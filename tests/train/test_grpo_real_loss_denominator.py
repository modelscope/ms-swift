# Regression test for ms-swift issue #10688
# GRPO REAL loss must normalize by the number of *valid* groups (those with both
# positive and negative samples), not by the total number of groups. Invalid
# groups contribute zero to the numerator but must not dilute the denominator.

import unittest

import torch


def real_loss_denominator_total(group_rewards, batch_scores, batch_pos_mask, batch_neg_mask, tau):
    """Current (buggy) implementation from grpo_trainer.py:1114-1125."""
    scaled_scores = batch_scores / tau
    zeros = torch.zeros(batch_scores.size(0), 1, device=batch_scores.device, dtype=batch_scores.dtype)
    neg_input = scaled_scores.masked_fill(~batch_neg_mask, float('-inf'))
    neg_loss = torch.logsumexp(torch.cat([neg_input, zeros], dim=1), dim=1)
    pos_input = (-scaled_scores).masked_fill(~batch_pos_mask, float('-inf'))
    pos_loss = torch.logsumexp(torch.cat([pos_input, zeros], dim=1), dim=1)
    return (neg_loss + pos_loss).sum() / group_rewards.size(0)


def real_loss_denominator_valid(group_rewards, batch_scores, batch_pos_mask, batch_neg_mask, tau, n_valid):
    """Fixed implementation: divide by the number of valid groups."""
    scaled_scores = batch_scores / tau
    zeros = torch.zeros(batch_scores.size(0), 1, device=batch_scores.device, dtype=batch_scores.dtype)
    neg_input = scaled_scores.masked_fill(~batch_neg_mask, float('-inf'))
    neg_loss = torch.logsumexp(torch.cat([neg_input, zeros], dim=1), dim=1)
    pos_input = (-scaled_scores).masked_fill(~batch_pos_mask, float('-inf'))
    pos_loss = torch.logsumexp(torch.cat([pos_input, zeros], dim=1), dim=1)
    return (neg_loss + pos_loss).sum() / n_valid.clamp(min=1)


class TestRealLossValidGroupDenominator(unittest.TestCase):
    def test_invalid_groups_dilute_gradient(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        B, K = 16, 4
        # 4 groups of K=4; groups 0-1 all-positive (invalid), 2-3 mixed (valid)
        adv = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, -1, 1],
                           device=device, dtype=torch.float32)
        g = adv.view(-1, K)
        pos, neg = g > 0, g <= 0
        valid = (pos.sum(1) != 0) & (neg.sum(1) != 0)
        self.assertEqual(int(valid.sum()), 2)
        self.assertEqual(g.size(0), 4)

        scores = torch.arange(B, device=device, dtype=torch.float32).view(-1, K) / 10
        bs, pn, nn = scores[valid], pos[valid], neg[valid]
        tau = 1.0

        bad = real_loss_denominator_total(g, bs, pn, nn, tau)
        good = real_loss_denominator_valid(g, bs, pn, nn, tau, valid.sum())
        # n_valid / n_total = 2/4 = 0.5: buggy loss is exactly half
        self.assertAlmostEqual((bad / good).item(), 0.5, places=5)

    def test_no_invalid_groups_unchanged(self):
        """When every group is valid, old and new implementations agree."""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        B, K = 16, 4
        adv = torch.tensor([1, -1, 1, -1] * 4, device=device, dtype=torch.float32)
        g = adv.view(-1, K)
        pos, neg = g > 0, g <= 0
        valid = (pos.sum(1) != 0) & (neg.sum(1) != 0)
        self.assertEqual(int(valid.sum()), g.size(0))

        scores = torch.arange(B, device=device, dtype=torch.float32).view(-1, K) / 10
        bad = real_loss_denominator_total(g, scores, pos, neg, 1.0)
        good = real_loss_denominator_valid(g, scores, pos, neg, 1.0, valid.sum())
        torch.testing.assert_close(bad, good)


if __name__ == '__main__':
    unittest.main()
