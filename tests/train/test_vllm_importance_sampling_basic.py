# Copyright (c) ModelScope Contributors. All rights reserved.
"""Basic tests for rollout importance sampling and off-policy diagnostics.

Exercises the production implementations in :mod:`swift.rl_core.rollout_correction`.
Reference: verl/verl/trainer/ppo/rollout_corr_helper.py
"""

import torch

from swift.rl_core.rollout_correction import (apply_rollout_importance_sampling, compute_is_correction_metrics,
                                              compute_rollout_offpolicy_metrics)


class TestVLLMImportanceSampling:
    """Test suite for rollout importance sampling weights."""

    def test_token_truncate_basic(self):
        vllm_log_ratio = torch.log(torch.tensor([[0.5, 1.5, 3.0, 5.0], [0.8, 1.2, 2.5, 4.0]]))
        completion_mask = torch.ones_like(vllm_log_ratio)

        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 2.0)

        assert is_weights.shape == vllm_log_ratio.shape
        assert torch.allclose(is_weights[0, 0], torch.tensor(0.5), atol=1e-5)
        assert torch.allclose(is_weights[0, 1], torch.tensor(1.5), atol=1e-5)
        assert torch.allclose(is_weights[0, 2], torch.tensor(2.0), atol=1e-5)
        assert torch.allclose(is_weights[0, 3], torch.tensor(2.0), atol=1e-5)

    def test_token_mask_basic(self):
        vllm_log_ratio = torch.log(torch.tensor([[0.5, 1.5, 3.0, 5.0]]))
        completion_mask = torch.ones_like(vllm_log_ratio)

        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_mask', 2.0)

        assert torch.allclose(is_weights[0, 0], torch.tensor(0.5), atol=1e-5)
        assert torch.allclose(is_weights[0, 1], torch.tensor(1.5), atol=1e-5)
        assert torch.allclose(is_weights[0, 2], torch.tensor(0.0), atol=1e-5)
        assert torch.allclose(is_weights[0, 3], torch.tensor(0.0), atol=1e-5)

    def test_sequence_truncate_basic(self):
        vllm_log_ratio = torch.log(torch.tensor([
            [3.0, 3.0, 3.0, 3.0],
            [1.0, 1.0, 1.0, 1.0],
        ]))
        completion_mask = torch.ones_like(vllm_log_ratio)

        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'sequence_truncate', 2.0)

        assert torch.allclose(is_weights[0, :], torch.tensor(2.0), atol=1e-5)
        assert torch.allclose(is_weights[1, :], torch.tensor(1.0), atol=1e-5)

    def test_sequence_mask_basic(self):
        vllm_log_ratio = torch.log(torch.tensor([
            [3.0, 3.0, 3.0, 3.0],
            [1.0, 1.0, 1.0, 1.0],
        ]))
        completion_mask = torch.ones_like(vllm_log_ratio)

        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'sequence_mask', 2.0)

        assert torch.allclose(is_weights[0, :], torch.tensor(0.0), atol=1e-5)
        assert torch.allclose(is_weights[1, :], torch.tensor(1.0), atol=1e-5)

    def test_threshold_sensitivity(self):
        vllm_log_ratio = torch.log(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
        completion_mask = torch.ones_like(vllm_log_ratio)

        is_weights_low = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 1.5)
        is_weights_high = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 3.5)

        truncated_low = (is_weights_low < torch.exp(vllm_log_ratio)).sum()
        truncated_high = (is_weights_high < torch.exp(vllm_log_ratio)).sum()
        assert truncated_low > truncated_high

    def test_completion_mask(self):
        vllm_log_ratio = torch.log(torch.tensor([[3.0, 3.0, 0.1, 0.1]]))
        completion_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'sequence_truncate', 2.0)

        assert torch.allclose(is_weights[0, :2], torch.tensor(2.0), atol=1e-5)

    def test_edge_cases(self):
        vllm_log_ratio = torch.log(torch.tensor([[0.5, 1.0, 1.5]]))
        completion_mask = torch.ones_like(vllm_log_ratio)
        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 2.0)
        assert torch.allclose(is_weights, torch.exp(vllm_log_ratio), atol=1e-5)

        vllm_log_ratio = torch.log(torch.tensor([[3.0, 4.0, 5.0]]))
        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 2.0)
        assert torch.allclose(is_weights, torch.tensor(2.0), atol=1e-5)

        vllm_log_ratio = torch.log(torch.tensor([[1.0, 2.0, 3.0]]))
        completion_mask = torch.zeros_like(vllm_log_ratio)
        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 2.0)
        assert is_weights.shape == vllm_log_ratio.shape
        assert torch.isfinite(is_weights).all()

    def test_safety_bound(self):
        vllm_log_ratio = torch.tensor([[100.0, -100.0, 0.0]])
        completion_mask = torch.ones_like(vllm_log_ratio)

        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 2.0)

        assert torch.isfinite(is_weights).all()
        assert is_weights[0, 0] <= 2.0
        assert is_weights[0, 1] > 0


class TestISCorrectionMetrics:
    """Test suite for IS correction metrics."""

    def test_ess_uniform_weights(self):
        vllm_log_ratio = torch.zeros((2, 4))
        completion_mask = torch.ones_like(vllm_log_ratio)
        is_weights = torch.ones_like(vllm_log_ratio)

        metrics = compute_is_correction_metrics(vllm_log_ratio, is_weights, completion_mask, 'token_truncate', 2.0)

        assert abs(metrics['ess'].item() - 1.0) < 0.01
        assert abs(metrics['is_weight_mean'].item() - 1.0) < 0.01
        assert metrics['clipped_frac'].item() == 0.0

    def test_ess_varied_weights(self):
        vllm_log_ratio = torch.log(torch.tensor([[0.5, 1.0, 1.5, 2.0]]))
        completion_mask = torch.ones_like(vllm_log_ratio)
        is_weights = torch.tensor([[0.5, 1.0, 1.5, 2.0]])

        metrics = compute_is_correction_metrics(vllm_log_ratio, is_weights, completion_mask, 'token_truncate', 2.0)

        assert 0.0 < metrics['ess'].item() < 1.0

    def test_clipped_frac_token_truncate(self):
        vllm_log_ratio = torch.log(torch.tensor([[0.5, 1.5, 3.0, 5.0]]))
        completion_mask = torch.ones_like(vllm_log_ratio)
        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_truncate', 2.0)

        metrics = compute_is_correction_metrics(vllm_log_ratio, is_weights, completion_mask, 'token_truncate', 2.0)

        assert abs(metrics['clipped_frac'].item() - 0.5) < 0.01

    def test_clipped_frac_token_mask(self):
        vllm_log_ratio = torch.log(torch.tensor([[0.5, 1.5, 3.0, 5.0]]))
        completion_mask = torch.ones_like(vllm_log_ratio)
        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'token_mask', 2.0)

        metrics = compute_is_correction_metrics(vllm_log_ratio, is_weights, completion_mask, 'token_mask', 2.0)

        assert abs(metrics['clipped_frac'].item() - 0.5) < 0.01

    def test_clipped_frac_sequence_level(self):
        vllm_log_ratio = torch.log(torch.tensor([[3.0, 3.0, 3.0, 3.0], [1.0, 1.0, 1.0, 1.0]]))
        completion_mask = torch.ones_like(vllm_log_ratio)
        is_weights = apply_rollout_importance_sampling(vllm_log_ratio, completion_mask, 'sequence_truncate', 2.0)

        metrics = compute_is_correction_metrics(vllm_log_ratio, is_weights, completion_mask, 'sequence_truncate', 2.0)

        assert abs(metrics['clipped_frac'].item() - 0.5) < 0.01


class TestOffpolicyMetrics:
    """Test suite for off-policy diagnostic metrics."""

    def test_kl_divergence_same_policy(self):
        per_token_logps = torch.tensor([[-1.0, -2.0, -1.5, -0.5]])
        rollout_per_token_logps = per_token_logps.clone()
        completion_mask = torch.ones_like(per_token_logps)

        metrics = compute_rollout_offpolicy_metrics(per_token_logps, rollout_per_token_logps, completion_mask)

        assert abs(metrics['kl'].item()) < 1e-6
        assert abs(metrics['k3_kl'].item()) < 1e-6
        assert abs(metrics['ppl_ratio'].item() - 1.0) < 1e-6

    def test_k3_kl_estimator(self):
        per_token_logps = torch.tensor([[-1.0, -2.0, -1.5, -0.5]])
        rollout_per_token_logps = torch.tensor([[-1.1, -1.9, -1.6, -0.4]])
        completion_mask = torch.ones_like(per_token_logps)

        metrics = compute_rollout_offpolicy_metrics(per_token_logps, rollout_per_token_logps, completion_mask)

        assert metrics['k3_kl'].item() >= 0.0

    def test_chi2_divergence(self):
        per_token_logps = torch.tensor([[-1.0, -2.0]])
        rollout_per_token_logps = torch.tensor([[-1.5, -1.5]])
        completion_mask = torch.ones_like(per_token_logps)

        metrics = compute_rollout_offpolicy_metrics(per_token_logps, rollout_per_token_logps, completion_mask)

        assert metrics['chi2_token'].item() >= -1.0
        assert metrics['chi2_seq'].item() >= -1.0
