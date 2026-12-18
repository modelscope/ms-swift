# Copyright (c) ModelScope Contributors. All rights reserved.
"""Offline CPU regression and integration tests for GRPO rollout correction.

Covers pure tensor primitives in :mod:`swift.rl_core.rollout_correction` as well
as end-to-end trainer wiring in :class:`swift.rlhf_trainers.grpo_trainer.GRPOTrainer`
without requiring GPUs or model weights.
"""
import math
import pytest
import torch
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from swift.rl_core.data import GRPOBatch
from swift.rl_core.rollout_correction import (apply_rollout_importance_sampling, compute_is_correction_metrics,
                                              compute_off_policy_sequence_mask, compute_real_loss,
                                              compute_rollout_offpolicy_metrics, compute_sequence_level_ratios,
                                              reduce_rollout_metrics)
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer


class _IdentityAccelerator:
    """Minimal accelerator stub for single-rank CPU trainer tests."""

    num_processes = 1
    is_main_process = False

    def gather_for_metrics(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


class _DummyModel:
    training = True


def _make_grpo_trainer_stub(**overrides) -> GRPOTrainer:
    """Build a minimal GRPOTrainer instance skipping heavy __init__ side effects."""
    trainer = GRPOTrainer.__new__(GRPOTrainer)
    defaults = {
        'model':
        _DummyModel(),
        'args':
        SimpleNamespace(
            log_entropy=False,
            top_entropy_quantile=1.0,
            delta=None,
            log_completions=False,
            report_to=[],
            gradient_accumulation_steps=1,
        ),
        'accelerator':
        _IdentityAccelerator(),
        'compute_entropy':
        False,
        'top_entropy_quantile':
        1.0,
        'overlong_filter':
        False,
        'beta':
        0.0,
        'kl_in_reward':
        False,
        'rollout_importance_sampling_mode':
        None,
        'rollout_importance_sampling_threshold':
        2.0,
        'log_rollout_offpolicy_metrics':
        False,
        'disable_rollout_importance_sampling':
        False,
        'importance_sampling_level':
        'token',
        '_has_teacher':
        False,
        'loss_type':
        'grpo',
        'epsilon_low':
        0.2,
        'epsilon_high':
        0.2,
        'tau_pos':
        1.0,
        'tau_neg':
        1.0,
        'real_tau':
        1.0,
        'num_generations':
        2,
        'max_completion_length':
        8,
        'off_policy_sequence_mask_delta':
        None,
        'sdar_loss_coef':
        0.0,
        'sdar_gate_beta':
        5.0,
        'chord_sft_iterator':
        None,
        '_metrics': {
            'train': defaultdict(list),
            'eval': defaultdict(list)
        },
        '_logs':
        defaultdict(list),
        '_rollout_logs': [],
    }
    defaults.update(overrides)
    for key, val in defaults.items():
        setattr(trainer, key, val)
    return trainer


class TestSequenceLevelRatios:

    @pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
    def test_log_space_avoids_low_precision_underflow(self, dtype):
        """FP16 exp(-20) underflows to 0.0; log-space averaging stays exact and finite."""
        log_ratio = torch.tensor([[-18.0, 18.0, 0.0, 0.0]], dtype=dtype)
        mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)

        ratios = compute_sequence_level_ratios(log_ratio, mask)

        assert ratios.dtype == dtype
        assert torch.isfinite(ratios).all()
        assert torch.allclose(ratios.float(), torch.tensor([1.0]), atol=1e-2)

    def test_sentinel_inf_and_nan_outside_mask_do_not_leak(self):
        log_ratio = torch.tensor([[math.log(2.0), math.log(8.0), float('-inf'), float('nan')]])
        mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)

        ratios = compute_sequence_level_ratios(log_ratio, mask)

        # Geometric mean of 2 and 8 is 4.
        assert torch.isfinite(ratios).all()
        assert torch.allclose(ratios, torch.tensor([4.0]), atol=1e-5)

    def test_empty_sequence_returns_unit_ratio(self):
        log_ratio = torch.tensor([[5.0, -5.0]])
        mask = torch.zeros_like(log_ratio, dtype=torch.bool)

        ratios = compute_sequence_level_ratios(log_ratio, mask)

        assert torch.allclose(ratios, torch.tensor([1.0]))


class TestApplyRolloutImportanceSampling:

    @pytest.mark.parametrize('mode', ['token_truncate', 'token_mask', 'sequence_truncate', 'sequence_mask'])
    def test_sentinels_outside_mask_never_produce_nan(self, mode):
        log_ratio = torch.tensor([
            [math.log(1.5), math.log(3.0), float('-inf'), float('nan')],
            [math.log(0.5), math.log(0.5), float('inf'), float('nan')],
        ])
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)

        weights = apply_rollout_importance_sampling(log_ratio, mask, mode=mode, threshold=2.0)

        assert torch.isfinite(weights).all()

    @pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
    def test_preserves_input_dtype(self, dtype):
        log_ratio = torch.tensor([[0.0, 0.5, -0.5]], dtype=dtype)
        mask = torch.ones_like(log_ratio, dtype=torch.bool)

        weights = apply_rollout_importance_sampling(log_ratio, mask, mode='sequence_mask', threshold=2.0)

        assert weights.dtype == dtype
        assert torch.isfinite(weights).all()

    @pytest.mark.parametrize('bad_threshold', [0.0, -1.5])
    def test_rejects_non_positive_threshold(self, bad_threshold):
        log_ratio = torch.zeros((1, 2))
        mask = torch.ones_like(log_ratio, dtype=torch.bool)

        with pytest.raises(ValueError, match='must be > 0'):
            apply_rollout_importance_sampling(log_ratio, mask, mode='token_truncate', threshold=bad_threshold)


class TestISCorrectionMetricsRegression:

    def test_ess_reflects_masked_zero_weights_in_token_mask_mode(self):
        """Regression: zero weights from token_mask must NOT be clamped up to 1/threshold."""
        # 2 kept tokens with weight 1.0, 2 masked tokens with weight 0.0 -> Kish ESS = 0.5.
        log_ratio = torch.log(torch.tensor([[1.0, 1.0, 5.0, 5.0]]))
        mask = torch.ones_like(log_ratio, dtype=torch.bool)
        is_weights = apply_rollout_importance_sampling(log_ratio, mask, mode='token_mask', threshold=2.0)

        metrics = compute_is_correction_metrics(log_ratio, is_weights, mask, mode='token_mask', threshold=2.0)

        assert torch.allclose(metrics['is_weight_mean'], torch.tensor(0.5), atol=1e-5)
        assert torch.allclose(metrics['ess'], torch.tensor(0.5), atol=1e-5)
        assert torch.allclose(metrics['clipped_frac'], torch.tensor(0.5), atol=1e-5)

    def test_ess_is_zero_when_all_tokens_masked_out(self):
        """Regression: all-zero weights must report ESS = 0.0, not 1.0."""
        log_ratio = torch.log(torch.tensor([[4.0, 5.0, 6.0]]))
        mask = torch.ones_like(log_ratio, dtype=torch.bool)
        is_weights = apply_rollout_importance_sampling(log_ratio, mask, mode='token_mask', threshold=2.0)

        metrics = compute_is_correction_metrics(log_ratio, is_weights, mask, mode='token_mask', threshold=2.0)

        assert metrics['is_weight_mean'].item() == 0.0
        assert metrics['ess'].item() == 0.0
        assert metrics['clipped_frac'].item() == 1.0

    def test_sequence_clipped_frac_excludes_empty_sequences(self):
        """Empty sequences (e.g. from overlong_filter) must not dilute sequence clipped_frac."""
        log_ratio = torch.log(torch.tensor([
            [3.0, 3.0, 3.0],
            [1.0, 1.0, 1.0],
        ]))
        mask = torch.tensor(
            [
                [1, 1, 1],
                [0, 0, 0],  # masked out by overlong_filter
            ],
            dtype=torch.bool)
        is_weights = apply_rollout_importance_sampling(log_ratio, mask, mode='sequence_mask', threshold=2.0)

        metrics = compute_is_correction_metrics(log_ratio, is_weights, mask, mode='sequence_mask', threshold=2.0)

        assert metrics['clipped_frac'].item() == 1.0

    def test_all_empty_completion_mask_returns_nan(self):
        log_ratio = torch.zeros((2, 3))
        mask = torch.zeros_like(log_ratio, dtype=torch.bool)
        is_weights = torch.ones_like(log_ratio)

        metrics = compute_is_correction_metrics(log_ratio, is_weights, mask, mode='token_truncate', threshold=2.0)

        assert all(torch.isnan(v).item() for v in metrics.values())


class TestOffpolicyMetricsRegression:

    def test_empty_sequences_excluded_from_sequence_metrics(self):
        """Adding an overlong-filtered empty sequence must not alter any off-policy metric."""
        train_valid = torch.tensor([[-1.2, -0.8, -1.0]])
        rollout_valid = torch.tensor([[-0.7, -0.5, -0.6]])
        mask_valid = torch.tensor([[1, 1, 1]], dtype=torch.bool)

        ref = compute_rollout_offpolicy_metrics(train_valid, rollout_valid, mask_valid)

        # Append a second sequence that was completely masked out (with extreme sentinel values).
        train_with_empty = torch.cat([train_valid, torch.tensor([[float('-inf'), float('nan'), -999.0]])], dim=0)
        rollout_with_empty = torch.cat([rollout_valid, torch.tensor([[float('nan'), float('-inf'), -1e10]])], dim=0)
        mask_with_empty = torch.cat([mask_valid, torch.zeros_like(mask_valid)], dim=0)

        actual = compute_rollout_offpolicy_metrics(train_with_empty, rollout_with_empty, mask_with_empty)

        assert set(actual) == set(ref)
        for key in ref:
            assert torch.isfinite(actual[key]).item(), f'{key} was not finite'
            assert torch.allclose(actual[key], ref[key], atol=1e-5), f'{key}: {actual[key]} != {ref[key]}'

    def test_sentinel_values_outside_completion_mask_are_isolated(self):
        train_lp = torch.tensor([[-1.0, -2.0, float('-inf'), float('nan')]])
        rollout_lp = torch.tensor([[-1.2, -1.8, float('nan'), float('-inf')]])
        mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)

        metrics = compute_rollout_offpolicy_metrics(train_lp, rollout_lp, mask)

        for key, val in metrics.items():
            assert torch.isfinite(val).item(), f'{key} became non-finite: {val}'

    def test_all_empty_mask_returns_nan_for_all_metrics(self):
        train_lp = torch.tensor([[-1.0, -2.0]])
        rollout_lp = torch.tensor([[-1.5, -1.5]])
        mask = torch.zeros_like(train_lp, dtype=torch.bool)

        metrics = compute_rollout_offpolicy_metrics(train_lp, rollout_lp, mask)

        assert len(metrics) == 13
        assert all(torch.isnan(v).item() for v in metrics.values())


class TestReduceRolloutMetrics:

    def test_ignores_all_nan_rank_including_extrema(self):
        """Regression: torch.max/torch.min propagate NaN; reduce_rollout_metrics ignores it."""
        keys = ['kl', 'log_ppl_diff_max', 'log_ppl_diff_min']
        gathered = torch.tensor([
            [0.2, 0.8, -0.3],
            [float('nan'), float('nan'), float('nan')],
            [0.4, 0.5, -0.7],
        ])

        reduced = reduce_rollout_metrics(gathered, keys)

        assert torch.allclose(reduced['kl'], torch.tensor(0.3), atol=1e-6)
        assert torch.allclose(reduced['log_ppl_diff_max'], torch.tensor(0.8), atol=1e-6)
        assert torch.allclose(reduced['log_ppl_diff_min'], torch.tensor(-0.7), atol=1e-6)

    def test_all_nan_ranks_return_nan(self):
        keys = ['kl', 'log_ppl_diff_max', 'log_ppl_diff_min']
        gathered = torch.full((2, 3), float('nan'))

        reduced = reduce_rollout_metrics(gathered, keys)

        assert all(torch.isnan(v).item() for v in reduced.values())


class TestOffPolicySequenceMask:

    def test_masks_only_negative_advantage_exceeding_delta(self):
        # seq 0: mean(old - cur) = 0.5 > 0.3, adv = -1.0 -> MASK (False)
        # seq 1: mean(old - cur) = 0.5 > 0.3, adv = +1.0 -> KEEP (True)
        # seq 2: mean(old - cur) = 0.1 <= 0.3, adv = -1.0 -> KEEP (True)
        # seq 3: mean(old - cur) = 0.5 > 0.3, adv = 0.0 -> KEEP (True)
        old_lp = torch.tensor([
            [-1.0, -1.0, float('-inf')],
            [-1.0, -1.0, float('nan')],
            [-1.0, -1.0, 0.0],
            [-1.0, -1.0, 0.0],
        ])
        cur_lp = torch.tensor([
            [-1.5, -1.5, float('nan')],
            [-1.5, -1.5, float('-inf')],
            [-1.1, -1.1, 0.0],
            [-1.5, -1.5, 0.0],
        ])
        mask = torch.tensor([
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 0],
        ], dtype=torch.bool)
        adv_1d = torch.tensor([-1.0, 1.0, -1.0, 0.0])
        adv_2d = adv_1d.unsqueeze(-1).expand_as(old_lp)

        keep_1d = compute_off_policy_sequence_mask(cur_lp, old_lp, mask, adv_1d, delta=0.3)
        keep_2d = compute_off_policy_sequence_mask(cur_lp, old_lp, mask, adv_2d, delta=0.3)

        expected = torch.tensor([False, True, True, True])
        assert torch.equal(keep_1d, expected)
        assert torch.equal(keep_2d, expected)

    def test_empty_sequence_not_falsely_masked_with_negative_delta(self):
        old_lp = torch.zeros((1, 2))
        cur_lp = torch.zeros((1, 2))
        mask = torch.zeros((1, 2), dtype=torch.bool)
        adv = torch.tensor([-1.0])

        keep = compute_off_policy_sequence_mask(cur_lp, old_lp, mask, adv, delta=-0.5)

        assert torch.equal(keep, torch.tensor([True]))


class TestRealLoss:

    def test_excludes_masked_empty_sequences_from_negative_set(self):
        """Regression: sequences dropped by overlong_filter must not enter REAL neg_mask."""
        # Group of 4: two positive active sequences + two masked-out sequences (adv would average to 0.0).
        log_ratio = torch.tensor([
            [0.4, 0.6, float('-inf')],
            [0.2, 0.8, float('nan')],
            [-1.0, -1.0, 0.0],
            [-1.0, -1.0, 0.0],
        ],
                                 requires_grad=True)
        advantages = torch.tensor([
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
            [-1.0, -1.0, 0.0],
            [-0.5, -0.5, 0.0],
        ])
        mask = torch.tensor(
            [
                [1, 1, 0],
                [1, 1, 0],
                [0, 0, 0],  # masked out
                [0, 0, 0],  # masked out
            ],
            dtype=torch.bool)

        loss = compute_real_loss(log_ratio, advantages, mask, num_generations=4, real_tau=1.0)

        assert loss.requires_grad
        assert torch.allclose(loss, torch.tensor(0.0))
        loss.backward()
        assert torch.isfinite(log_ratio.grad).all()
        assert torch.allclose(log_ratio.grad, torch.zeros_like(log_ratio))

    def test_masked_sequences_do_not_bias_mixed_group_loss(self):
        """Active pos/neg loss must match exact analytical logsumexp ignoring masked rows."""
        log_ratio = torch.tensor(
            [
                [0.6, 0.6, 0.0],  # pos active, score = 0.6
                [-0.4, -0.4, 0.0],  # neg active, score = -0.4
                [9.0, 9.0, 0.0],  # masked out
                [-9.0, -9.0, 0.0],  # masked out
            ],
            requires_grad=True)
        advantages = torch.tensor([1.0, -1.0, 1.0, -1.0]).unsqueeze(-1).expand_as(log_ratio)
        mask = torch.tensor([
            [1, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
            [0, 0, 0],
        ], dtype=torch.bool)

        loss = compute_real_loss(log_ratio, advantages, mask, num_generations=4, real_tau=0.5)
        expected = math.log(1.0 + math.exp(-0.4 / 0.5)) + math.log(1.0 + math.exp(-0.6 / 0.5))

        assert torch.allclose(loss, torch.tensor(expected), atol=1e-5)
        loss.backward()
        assert torch.isfinite(log_ratio.grad).all()
        # Masked sequences must receive zero gradient.
        assert torch.allclose(log_ratio.grad[2:], torch.zeros_like(log_ratio.grad[2:]))
        assert log_ratio.grad[0, 0] < 0  # encourages higher log_ratio for positive sample
        assert log_ratio.grad[1, 0] > 0  # discourages higher log_ratio for negative sample


class TestGRPOTrainerIntegration:

    def test_compute_loss_and_metrics_with_overlong_and_offpolicy_mask(self):
        trainer = _make_grpo_trainer_stub(
            overlong_filter=True,
            rollout_importance_sampling_mode='token_mask',
            rollout_importance_sampling_threshold=2.0,
            log_rollout_offpolicy_metrics=True,
            off_policy_sequence_mask_delta=0.25,
        )
        per_token_logps = torch.tensor(
            [
                [-1.0, -1.2, 0.0],  # valid, adv > 0
                [-2.0, -2.0, 0.0],  # valid, adv < 0, old - cur = 1.0 > 0.25 -> masked by off_policy_seq_mask
                [-1.5, -1.5, -1.5],  # truncated by overlong_filter
            ],
            requires_grad=True)
        old_logps = torch.tensor([
            [-1.0, -1.2, 0.0],
            [-1.0, -1.0, 0.0],
            [-1.5, -1.5, -1.5],
        ])
        rollout_logps = torch.tensor([
            [-1.0, -1.2, float('nan')],
            [-1.0, -1.0, float('-inf')],
            [-1.5, -1.5, -1.5],
        ])
        completion_mask = torch.tensor([
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 1],
        ], dtype=torch.bool)
        grpo_batch = GRPOBatch(
            completion_mask=completion_mask,
            truncated_mask=torch.tensor([False, False, True]),
            seq_lengths=torch.tensor([2, 2, 3]),
            old_per_token_logps=old_logps,
            rollout_per_token_logps=rollout_logps,
            advantages=torch.tensor([1.0, -1.0, 0.5]).unsqueeze(-1).expand_as(completion_mask),
        )

        with patch.object(trainer, '_get_per_token_logps_and_entropies', return_value=(per_token_logps, None)):
            loss, metrics_data = trainer._compute_loss_and_metrics(trainer.model, {}, grpo_batch)

        assert torch.isfinite(loss).item()
        rc = metrics_data['rollout_correction']
        assert all(torch.isfinite(v).item() for v in rc.values())
        assert torch.allclose(rc['kl'], torch.tensor(0.0), atol=1e-6)
        assert torch.allclose(rc['ess'], torch.tensor(1.0), atol=1e-5)
        # Only sequence 0 remains active after overlong_filter + off_policy_sequence_mask.
        assert metrics_data['completion_mask'][0].tolist() == [True, True, False]
        assert not metrics_data['completion_mask'][1].any().item()
        assert not metrics_data['completion_mask'][2].any().item()

    def test_chunked_metric_aggregation_preserves_rollout_correction(self):
        """Regression: _aggregate_and_update_metrics previously dropped rollout_correction."""
        trainer = _make_grpo_trainer_stub()
        chunk_1 = {
            'mode': 'train',
            'entropy': {},
            'completion_token_count': torch.tensor(4.0),
            'rollout_correction': {
                'kl': torch.tensor(0.2),
                'log_ppl_diff_max': torch.tensor(0.9),
                'log_ppl_diff_min': torch.tensor(-0.1),
                'ess': torch.tensor(0.8),
            },
        }
        chunk_2 = {
            'mode': 'train',
            'entropy': {},
            'completion_token_count': torch.tensor(1.0),
            'rollout_correction': {
                'kl': torch.tensor(float('nan')),
                'log_ppl_diff_max': torch.tensor(float('nan')),
                'log_ppl_diff_min': torch.tensor(float('nan')),
                'ess': torch.tensor(float('nan')),
            },
        }
        chunk_3 = {
            'mode': 'train',
            'entropy': {},
            'completion_token_count': torch.tensor(4.0),
            'rollout_correction': {
                'kl': torch.tensor(0.4),
                'log_ppl_diff_max': torch.tensor(0.5),
                'log_ppl_diff_min': torch.tensor(-0.6),
                'ess': torch.tensor(0.6),
            },
        }

        trainer._aggregate_and_update_metrics([(chunk_1, 2), (chunk_2, 2), (chunk_3, 2)], mode='train')

        train_metrics = trainer._metrics['train']
        assert torch.allclose(train_metrics['rollout_correction/kl'][0], torch.tensor(0.3), atol=1e-6)
        assert torch.allclose(train_metrics['rollout_correction/ess'][0], torch.tensor(0.7), atol=1e-6)
        assert torch.allclose(train_metrics['rollout_correction/log_ppl_diff_max'][0], torch.tensor(0.9), atol=1e-6)
        assert torch.allclose(train_metrics['rollout_correction/log_ppl_diff_min'][0], torch.tensor(-0.6), atol=1e-6)

    def test_trainer_backward_compat_sequence_ratio_wrapper(self):
        trainer = _make_grpo_trainer_stub()
        is_ratio = torch.tensor([[2.0, 8.0, float('nan')]])
        mask = torch.tensor([[1, 1, 0]], dtype=torch.bool)

        seq_ratios = trainer._compute_sequence_level_ratios(is_ratio, mask)

        assert torch.isfinite(seq_ratios).all()
        assert torch.allclose(seq_ratios, torch.tensor([4.0]), atol=1e-5)

    def test_log_ignores_nan_rollout_correction_steps(self):
        trainer = _make_grpo_trainer_stub()
        trainer._metrics['train']['rollout_correction/kl'] = [torch.tensor(0.2), torch.tensor(float('nan'))]
        trainer._metrics['train']['rollout_correction/ess'] = [torch.tensor(0.8), torch.tensor(float('nan'))]

        captured = {}

        def _fake_super_log(self, logs, *args, **kwargs):
            captured.update(logs)

        with patch('swift.rlhf_trainers.grpo_trainer.HFGRPOTrainer.log', _fake_super_log, create=True), \
                patch('swift.trainers.SwiftMixin.log', _fake_super_log):
            trainer.log({})

        assert abs(captured['rollout_correction/kl'] - 0.2) < 1e-6
        assert abs(captured['rollout_correction/ess'] - 0.8) < 1e-6

    def test_compute_loss_and_metrics_real_loss_with_overlong_filter(self):
        trainer = _make_grpo_trainer_stub(
            loss_type='real',
            overlong_filter=True,
            num_generations=4,
            real_tau=1.0,
        )
        per_token_logps = torch.tensor(
            [
                [-0.8, -0.6, 0.0],  # positive, active
                [-0.9, -0.7, 0.0],  # positive, active
                [-2.0, -2.0, -2.0],  # truncated by overlong_filter
                [-2.0, -2.0, -2.0],  # truncated by overlong_filter
            ],
            requires_grad=True)
        old_logps = torch.tensor([
            [-1.0, -1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, -1.0],
        ])
        completion_mask = torch.tensor([
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 1],
        ], dtype=torch.bool)
        grpo_batch = GRPOBatch(
            completion_mask=completion_mask,
            truncated_mask=torch.tensor([False, False, True, True]),
            seq_lengths=torch.tensor([2, 2, 3, 3]),
            old_per_token_logps=old_logps,
            advantages=torch.tensor([1.0, 0.5, -1.0, -0.5]).unsqueeze(-1).expand_as(completion_mask),
        )

        with patch.object(trainer, '_get_per_token_logps_and_entropies', return_value=(per_token_logps, None)):
            loss, _ = trainer._compute_loss_and_metrics(trainer.model, {}, grpo_batch)

        # No active negative sequences remain -> REAL loss is 0.0 (not biased by masked sequences).
        assert torch.allclose(loss, torch.tensor(0.0))
        loss.backward()
        assert torch.isfinite(per_token_logps.grad).all()
