# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU oracles for TRIAGE segmentation, gradients and optimizer-window normalization."""
import math
import pytest
import torch
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import astuple, fields
from types import SimpleNamespace
from unittest.mock import patch

from swift.arguments import RLHFArguments
from swift.dev.cli.legacy_coverage import (CLI_LEGACY_ONLY, RLHF_V4_ONLY_TRIAGE_FIELDS, build_legacy_contract,
                                           classified_fields)
from swift.rl_core.data import GRPOBatch
from swift.rlhf_trainers import (GRPOArgumentsMixin, GRPOConfig, GRPOTrainer, TriageConfig, compute_gate_weights,
                                 compute_repair_penalty, compute_repair_penalty_with_stats, compute_triage_loss,
                                 count_segments)
from swift.rlhf_trainers.triage import _segment_ids, reduce_triage_loss


def test_defaults_and_cli_contract():
    defaults = TriageConfig()
    assert astuple(defaults) == (64, -0.15, 0.3, -0.45, 0.1, -1.5, 2, 128, -0.03, 0.022360679775, 0.015)
    assert TriageConfig.from_args(GRPOArgumentsMixin()) == defaults
    custom = TriageConfig(4, -0.1, 1., -0.5, 1e-8, -2., 3, 5, 0., 0.2, 0.)
    options = {f'triage_{k}': v for k, v in vars(custom).items()}
    assert TriageConfig.from_args(GRPOArgumentsMixin(**options)) == custom
    names = {f.name for f in fields(GRPOArgumentsMixin) if f.name.startswith('triage_')}
    assert names == set(options) == set(RLHF_V4_ONLY_TRIAGE_FIELDS)
    assert names <= set(CLI_LEGACY_ONLY['rl']['unsupported_training']) <= classified_fields('rl')
    contracts, missing = build_legacy_contract('rl', names, [])
    assert not missing
    assert all(c.kind == 'unsupported' and c.reason and c.replacement for c in contracts.values())


@pytest.mark.parametrize('name', ['gate_segment_size', 'gate_tail_count', 'repair_segment_size'])
@pytest.mark.parametrize('value', [True, False, 1.5, 0, -1, '2'])
def test_invalid_counts(name, value):
    with pytest.raises(ValueError, match=name):
        TriageConfig(**{name: value})


@pytest.mark.parametrize('name', [f.name for f in fields(TriageConfig) if f.type is float])
@pytest.mark.parametrize('value', [math.nan, math.inf, -math.inf, True, False])
def test_invalid_floats(name, value):
    with pytest.raises(ValueError, match=name):
        TriageConfig(**{name: value})


@pytest.mark.parametrize('name,value', [('gate_mean_gap_threshold', 0.), ('gate_severe_gap_threshold', -0.15),
                                        ('gate_severe_gap_threshold', -0.1), ('gate_tail_gap_threshold', 0.),
                                        ('gate_severe_weight', 1e-9), ('gate_mean_gap_weight', 0.09),
                                        ('gate_mean_gap_weight', 1.01), ('repair_gap_threshold', 0.01),
                                        ('repair_huber_beta', 0.), ('repair_coef', -1.)])
def test_invalid_ranges(name, value):
    with pytest.raises(ValueError, match=name):
        TriageConfig(**{name: value})


@pytest.mark.parametrize('width,expected', [(0, 0), (3, 1), (4, 1), (5, 2)])
def test_segment_boundaries(width, expected):
    mask = torch.ones(2, width, dtype=torch.bool)
    mask[1] = False
    ids, size = _segment_ids(mask, 4)
    assert ids.dtype == torch.int64 and ids.shape == mask.shape and size == expected
    assert ids[0].tolist() == [0, 0, 0, 0, 1][:width]
    count = count_segments(mask, 4)
    assert count.ndim == 0 and count.dtype == torch.int64 and count == expected
    gap = torch.full(mask.shape, -0.25, requires_grad=True)
    weights, down = compute_gate_weights(gap, -torch.ones_like(gap), mask, TriageConfig())
    assert torch.equal(weights, torch.ones_like(gap)) and torch.equal(down, mask)
    penalty, stats = compute_repair_penalty_with_stats(gap, -gap, mask, TriageConfig(repair_segment_size=4))
    assert all(v.dtype == torch.int64 and v.ndim == 0 and v == expected for v in stats.values())
    assert torch.isfinite(torch.autograd.grad(penalty, gap)[0]).all()


def test_segments_preserve_multi_turn_holes():
    mask = torch.tensor([[0, 0, 1, 0, 0, 0, 1, 1], [1, 0, 1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    ids, size = _segment_ids(mask, 2)
    assert size == 4
    assert ids.tolist() == [[0, 0, 0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2, 3, 3]]
    assert count_segments(mask, 2) == 4
    gap = torch.full(mask.shape, -0.6)
    adv = torch.tensor([[0, 0, -1, 0, 0, 0, 2, -1], [1, 0, -1, 1, 0, 0, 0, 0]])
    config = TriageConfig(gate_segment_size=2, repair_segment_size=2)
    weights, down = compute_gate_weights(gap, adv, mask, config)
    assert down.nonzero().tolist() == [[0, 2]]
    torch.testing.assert_close(weights[0, mask[0]], torch.tensor([0.1, 1., 1.]) * (3 / 2.1))
    _, stats = compute_repair_penalty_with_stats(gap, adv, mask, config)
    assert stats == dict(valid_segments=4, positive_segments=2, active_segments=2)


@pytest.mark.parametrize('gaps,raw_weight', [([-0.3, 0.], 1.), ([-0.5, 0.1], 0.3), ([-0.9, 0.], 0.3), ([-1., 0.], 0.1),
                                             ([-1.5, 1.5], 1.), ([-2., 2.], 0.55), ([-2., -2., 4.], 0.1),
                                             ([-2., -2., -2., 6.], 0.1), ([-2., 1.4], 0.3), ([-2., -2., 3.1], 0.1)])
def test_gate_interpolation_and_direction(gaps, raw_weight):
    gap = torch.tensor([gaps] * 4, dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([[-1.], [1.], [0.], [-2.]], requires_grad=True)
    mask = torch.ones_like(gap, dtype=torch.bool)
    mask[3, 1:] = False
    weights, down = compute_gate_weights(gap, adv, mask, TriageConfig())
    assert not weights.requires_grad and weights.dtype == gap.dtype
    raw = torch.ones_like(gap)
    raw[0, :-1] = raw_weight
    raw[3, 0] = 0.1 if gaps[0] < -0.45 else 0.3
    assert torch.equal(down, raw < 1)
    target = torch.ones_like(gap)
    target[0] = raw[0] * len(gaps) / raw[0].sum()
    torch.testing.assert_close(weights, target, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close((weights * mask).sum(1), mask.sum(1).double())
    (weights * gap).sum().backward()
    torch.testing.assert_close(gap.grad, target)
    assert adv.grad is None


def test_tiny_tail_weight_fp32():
    gap = torch.tensor([[-2., -2., 4.], [-2., -2., -2.]])
    cfg = TriageConfig(gate_severe_weight=1e-8)
    weights, _ = compute_gate_weights(gap, -torch.ones_like(gap), torch.ones_like(gap), cfg)
    torch.testing.assert_close(weights, torch.tensor([[3e-8, 3e-8, 3.], [1., 1., 1.]]), atol=0, rtol=1e-6)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_gate_tail_threshold_precision(dtype):
    gap = torch.tensor([[-1.5, 1.5]], dtype=dtype)
    weights, down = compute_gate_weights(gap, -torch.ones_like(gap), torch.ones_like(gap),
                                         TriageConfig(gate_tail_gap_threshold=-1.4999))
    assert down.tolist() == [[True, False]]
    torch.testing.assert_close(weights, torch.tensor([[0.55, 1.]]) * (2 / 1.55))


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64, torch.bfloat16])
def test_repair_closed_form(dtype):
    cfg = TriageConfig(repair_segment_size=2, repair_gap_threshold=-0.125)
    gap = torch.tensor([[-0.5, -0.25, -0.125, -0.125, 0., -0.5, -0.75, -0.5, -0.5]], dtype=dtype, requires_grad=True)
    adv = torch.tensor([[2., -1., 1., 1., 1., -2., 1., -1., 1.]])
    mask = torch.ones_like(gap, dtype=torch.bool)
    mask[0, 5] = False
    penalty, stats = compute_repair_penalty_with_stats(gap, adv, mask, cfg)
    assert stats == dict(valid_segments=5, positive_segments=4, active_segments=2)
    assert penalty.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    expected_grad = torch.zeros_like(gap)
    expected = 0.
    for start, size, v in [(0, 2, 0.25), (8, 1, 0.375)]:
        root = math.hypot(1, v / cfg.repair_huber_beta)
        expected += cfg.repair_huber_beta**2 * (root - 1)
        expected_grad[0, start:start + size] = -v / root / size
    assert penalty.item() == pytest.approx(expected, rel=1e-12 if dtype == torch.float64 else 1e-6)
    torch.testing.assert_close(torch.autograd.grad(penalty, gap)[0], expected_grad, rtol=1e-6, atol=0)


@pytest.mark.parametrize('gap_value,advantage', [(-0.03, 1), (0., 1), (-1., 0), (-1., -1)])
def test_inactive_repair(gap_value, advantage):
    gap = torch.tensor([[gap_value]], requires_grad=True)
    penalty = compute_repair_penalty(gap, torch.full_like(gap, advantage), torch.ones_like(gap), TriageConfig())
    assert penalty.item() == 0 and torch.autograd.grad(penalty, gap)[0].item() == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_repair_asymptotes(dtype):
    cfg = TriageConfig(repair_gap_threshold=0.)
    beta = cfg.repair_huber_beta
    tol = 5e-7 if dtype == torch.float32 else 1e-7
    for v, expected, slope in [(beta * 1e-4, 0.5 * (beta * 1e-4)**2, beta * 1e-4), (1e6, beta * 1e6, beta)]:
        gap = torch.tensor([[-v]], dtype=dtype, requires_grad=True)
        penalty = compute_repair_penalty(gap, -gap, torch.ones_like(gap), cfg)
        assert penalty.item() == pytest.approx(expected, rel=tol, abs=0)
        grad = torch.autograd.grad(penalty, gap)[0].item()
        assert -beta * (1 + torch.finfo(dtype).eps) <= grad < 0 and grad == pytest.approx(-slope, rel=tol)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_sparse_reduction_with_nonfinite_padding(dtype):
    values = torch.tensor([[3., math.nan, math.inf, -math.inf]], dtype=dtype, requires_grad=True)
    mask = torch.tensor([[1., 0., 0., 0.]])
    gate = values / 3
    loss, metrics, valid = reduce_triage_loss(values, values, values, mask, TriageConfig(repair_coef=0.), gate, gate,
                                              torch.tensor(1), None, 2)
    assert loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert loss.item() == 6.
    assert torch.autograd.grad(loss, values)[0].tolist() == [[2., 0., 0., 0.]]
    assert valid.dtype == torch.int64 and valid.item() == 0
    assert all(not value.requires_grad for value in metrics.values())
    assert metrics == dict(
        gate_weight_mean=1., gate_downweighted_ratio=1., repair_penalty=0., repair_active_segment_ratio=0.)


@pytest.mark.parametrize('size', [0, -1, True, 1.5])
def test_invalid_process_count(size):
    x = torch.ones(1, 1)
    with pytest.raises(ValueError, match='num_processes'):
        compute_triage_loss(x, None, x, x, x, TriageConfig(), num_processes=size)


@pytest.mark.parametrize('pad', [math.nan, math.inf, -math.inf])
def test_nonfinite_padding(pad):

    def signals(fill):
        gap = torch.tensor([[fill, -1., 0., fill], [fill, -0.5, -0.3, fill]], requires_grad=True)
        adv = torch.tensor([[fill, -1., -1., fill], [fill, 2., 1., fill]])
        mask = torch.tensor([[0, 1, 1, 0]] * 2, dtype=torch.bool)
        cfg = TriageConfig()
        weights, down = compute_gate_weights(gap, adv, mask, cfg)
        penalty = compute_repair_penalty(gap, adv, mask, cfg)
        loss, _ = compute_triage_loss(gap, None, torch.zeros_like(gap), adv, mask, cfg)
        return weights, down, penalty, torch.autograd.grad(penalty, gap)[0], loss, torch.autograd.grad(loss, gap)[0]

    for result, baseline in zip(signals(pad), signals(0.)):
        assert torch.isfinite(result).all() and torch.equal(result, baseline)


def _trainer(config):
    trainer = object.__new__(GRPOTrainer)
    trainer.loss_type = 'triage'
    trainer.triage_config = config
    trainer.template = SimpleNamespace(padding_free=False)
    trainer.is_multimodal = trainer.dynamic_num_samples = False
    trainer.model = SimpleNamespace(training=True)
    trainer.accelerator = SimpleNamespace(
        num_processes=1, device='cpu', is_main_process=True, gather_for_metrics=lambda x: x)
    trainer.args = SimpleNamespace(
        delta=None,
        gradient_accumulation_steps=1,
        per_device_train_batch_size=2,
        gradient_checkpointing_kwargs={},
        report_to=[])
    trainer.model_accepts_loss_kwargs = trainer.compute_entropy = trainer.overlong_filter = False
    trainer.compute_loss_func = trainer.chord_sft_iterator = trainer.off_policy_sequence_mask_delta = None
    trainer.beta = trainer.sdar_loss_coef = 0.
    trainer.kl_in_reward = trainer._has_teacher = trainer.use_teacher_api = False
    trainer.importance_sampling_level = 'token'
    trainer.epsilon_low = trainer.epsilon_high = 0.2
    trainer.rollout_importance_sampling_mode = None
    trainer.log_rollout_offpolicy_metrics = trainer.disable_rollout_importance_sampling = False
    trainer._metrics = {'train': defaultdict(list)}
    trainer._get_per_token_logps_and_entropies = lambda model, inputs, batch, **kwargs: (inputs['input_ids'],
                                                                                         inputs.get('entropies'))
    return trainer


def _batch(gap, advantages, mask):
    return GRPOBatch(
        completion_mask=mask,
        truncated_mask=torch.zeros(len(gap), dtype=torch.bool),
        seq_lengths=mask.sum(1),
        old_per_token_logps=gap.detach().clone(),
        rollout_per_token_logps=torch.zeros_like(gap, requires_grad=True),
        advantages=advantages,
        num_items_in_batch=mask.sum())


def _window():
    gap = torch.tensor([[-1., 0., -0.1], [-0.5, -0.3, -0.2], [-0.1, 0.1, -0.5], [-1., 0., -1.], [-0.3, 0., 0.]],
                       requires_grad=True)
    mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    adv = torch.tensor([[-1., -2., 1.], [1., 1., 1.], [1., 1., -1.], [-1., -1., -1.], [1., 1., 1.]])
    batch = _batch(gap, adv, mask)
    batch.num_repair_segments = torch.tensor(7)
    return gap, batch


@pytest.mark.parametrize('dp_size,parts', [(1, [[0, 1], [2], [3, 4]]), (2, [[0, 1, 2], [3, 4]]),
                                           (2, [[0], [1, 2], [3], [4]])])
def test_update_normalization(dp_size, parts):
    gap, batch = _window()
    config = TriageConfig(gate_segment_size=2, repair_segment_size=2, repair_coef=1.)

    def loss(rows, ranks):
        return compute_triage_loss(
            gap[rows],
            batch.old_per_token_logps[rows],
            batch.rollout_per_token_logps[rows],
            batch.advantages[rows],
            batch.completion_mask[rows],
            config,
            num_items_in_batch=torch.tensor(10),
            num_repair_segments=torch.tensor(7),
            num_processes=ranks)[0]

    full = loss(slice(None), 1)
    split = sum(loss(rows, dp_size) for rows in parts) / dp_size
    torch.testing.assert_close(split, full, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(split, gap)[0], torch.autograd.grad(full, gap)[0], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('repair_coef', [0., 0.7])
def test_trainer_composition(repair_coef):
    config = TriageConfig(repair_coef=repair_coef)
    trainer = _trainer(config)
    trainer.args.delta = 1.5
    trainer.beta = 0.4
    trainer.rollout_importance_sampling_mode = 'token_truncate'
    trainer.rollout_importance_sampling_threshold = 1.2
    trainer.compute_entropy = True
    trainer.args.log_entropy = False
    trainer.args.top_entropy_quantile = trainer.top_entropy_quantile = 0.75
    gap = torch.tensor([[-1., 0.], [-0.5, -0.5]], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([[-1., -1.], [1., 1.]])
    batch = _batch(gap, adv, torch.ones_like(gap, dtype=torch.bool))
    batch.old_per_token_logps -= torch.tensor([[3., 0.5], [2., 1.]], dtype=gap.dtype).log()
    batch.ref_per_token_logps = gap.detach() + torch.tensor([[0.5, 0.1], [0.2, 0.]], dtype=gap.dtype)
    entropies = torch.tensor([[2., 3.], [4., 1.]])
    actual, data = trainer._compute_loss_and_metrics(None, {'input_ids': gap, 'entropies': entropies}, batch)
    kl = torch.tensor([[math.expm1(d) - d for d in row] for row in [[0.5, 0.1], [0.2, 0.]]], dtype=gap.dtype)
    correction = torch.tensor([[math.exp(-1) / 3, 1.2], [math.exp(-0.5) / 2, math.exp(-0.5)]], dtype=gap.dtype)
    gated = torch.tensor([[1.5 * 2 / 11, 0.8 * 20 / 11], [-1.2, 0.]], dtype=gap.dtype)
    b = config.repair_huber_beta
    repair = b**2 * (math.hypot(1, 0.47 / b) - 1) / 2
    expected = ((gated + 0.4 * kl) * correction).sum() / 4 + repair_coef * repair
    standalone, metrics = compute_triage_loss(
        gap,
        batch.old_per_token_logps,
        batch.rollout_per_token_logps,
        adv,
        batch.completion_mask,
        config,
        delta=1.5,
        rollout_is_weights=correction,
        entropy_mask=entropies > 1,
        per_token_kl=kl,
        beta=0.4)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(standalone, expected)
    assert data['triage']['repair_penalty'] == pytest.approx(repair if repair_coef else 0.)
    assert metrics['repair_active_segment_ratio'] == (0.5 if repair_coef else 0.)
    actual.backward()
    assert batch.rollout_per_token_logps.grad is None
    assert gap.grad[1, 1].item() == pytest.approx(-repair_coef * 0.47 / math.hypot(1, 0.47 / b) / 4)


def test_sdar_auxiliary_keeps_micro_batch_scaling():
    gap, batch = _window()
    trainer = _trainer(TriageConfig())
    trainer.args.gradient_accumulation_steps = 3
    inputs = {'input_ids': gap}
    policy, _ = trainer._compute_loss_and_metrics(None, inputs, batch)
    trainer.sdar_loss_coef = 0.2
    trainer.sdar_gate_beta = 2.
    batch.teacher_per_token_logps = gap.detach() + 0.5
    expected = policy + 0.2 * 0.5 / (1 + math.exp(-1))
    actual, _ = trainer._compute_loss_and_metrics(None, inputs, batch)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(trainer._compute_loss_chunked(None, inputs, batch), expected)


def test_filtered_sequences_excluded_from_repair():
    trainer = _trainer(TriageConfig(repair_segment_size=1))
    trainer.overlong_filter = True
    trainer.off_policy_sequence_mask_delta = 0.1
    gap = torch.full((2, 2), -1., requires_grad=True)
    batch = _batch(gap, torch.tensor([[1., 1.], [1., -3.]]), torch.ones_like(gap, dtype=torch.bool))
    batch.truncated_mask[0] = True
    loss, data = trainer._compute_loss_and_metrics(None, {'input_ids': gap}, batch)
    assert loss.item() == 0 and data['triage_valid_segments'] == 0
    assert all(v == 0 for v in data['triage'].values())
    assert not torch.autograd.grad(loss, gap)[0].any()


@pytest.mark.parametrize('level', ['sequence', 'sequence_token'])
def test_sequence_mask_keeps_other_gate_weights_and_gradients(level):
    cfg = TriageConfig(repair_segment_size=1, repair_coef=1.)
    trainer = _trainer(cfg)
    trainer.importance_sampling_level = level
    trainer.off_policy_sequence_mask_delta = 0.4
    trainer.beta = 0.2
    gap = torch.tensor([[-1., -0.5, math.nan], [-0.5, 0., math.inf], [-0.5, -0.5, -math.inf]],
                       dtype=torch.float64,
                       requires_grad=True)
    adv = torch.tensor([[1., -3., math.nan], [-1., -2., math.nan], [1., 1., math.nan]])
    batch = _batch(gap, adv, torch.isfinite(gap))
    batch.ref_per_token_logps = gap.detach()
    batch.rollout_per_token_logps = torch.where(batch.completion_mask, 0., math.nan)
    batch.num_repair_segments = torch.tensor(6, dtype=torch.bfloat16)
    batch.old_per_token_logps[1, :2] -= torch.tensor([1.25, 0.8], dtype=gap.dtype).log()
    loss, data = trainer._compute_loss_and_metrics(None, {'input_ids': gap}, batch)
    # The middle response keeps raw weights [0.3, 1] and a geometric mean ratio of 1.
    b = cfg.repair_huber_beta
    root = math.hypot(1., 0.47 / b)
    penalty = 2 * b**2 * (root - 1) / 6
    assert loss.item() == pytest.approx((46 / 13 - 2) / 6 + penalty, rel=1e-12)
    assert data['completion_mask'].sum(1).tolist() == [0, 2, 2]
    assert data['triage_valid_segments'] == 4
    assert data['triage'] == pytest.approx(
        dict(
            gate_downweighted_ratio=0.25, gate_weight_mean=1., repair_penalty=penalty, repair_active_segment_ratio=0.5))
    expected = torch.zeros_like(gap)
    expected[1, :2] = torch.tensor([23, 23] if level == 'sequence' else [6, 40], dtype=gap.dtype) / 13 / 6
    expected[2, :2] = (-1 - 0.47 / root) / 6
    torch.testing.assert_close(torch.autograd.grad(loss, gap)[0], expected, atol=1e-12, rtol=1e-12)


def test_trainer_config_from_args():
    trainer = _trainer(None)
    del trainer.triage_config
    trainer.args = GRPOArgumentsMixin(triage_repair_coef=0.)
    trainer.args.delta = None
    trainer.args.gradient_accumulation_steps = 1
    gap, batch = _window()
    _, data = trainer._compute_loss_and_metrics(None, {'input_ids': gap}, batch)
    assert data['triage']['repair_penalty'] == 0


def test_missing_rollout():
    gap, batch = _window()
    with patch('swift.rlhf_trainers.grpo_trainer.gather_object', return_value=[True, False]):
        with pytest.raises(ValueError, match='rollout_per_token_logps'):
            _trainer(TriageConfig())._compute_loss_and_metrics(None, {'input_ids': gap}, batch)
    batch.rollout_per_token_logps = None
    with pytest.raises(ValueError, match='rollout_per_token_logps'):
        _trainer(TriageConfig())._compute_loss_and_metrics(None, {'input_ids': gap}, batch)


@pytest.mark.parametrize('empty', [False, True])
def test_chunked_loss_metrics_and_gradients(empty):
    gap, batch = _window()
    trainer = _trainer(TriageConfig(gate_segment_size=2, repair_segment_size=2, repair_coef=0.7))
    trainer.args.gradient_accumulation_steps = 3
    if empty:
        batch.completion_mask.zero_()
        batch.num_items_in_batch.zero_()
        batch.num_repair_segments.zero_()
    inputs = {'input_ids': gap}
    full, data = trainer._compute_loss_and_metrics(None, inputs, batch)

    # The other rank needs four chunks, so this rank must run one dummy chunk.
    def gather(values):
        return values + [True] if isinstance(values[0], bool) else values + [7]

    with patch('swift.rlhf_trainers.grpo_trainer.gather_object', side_effect=gather):
        chunked = trainer._compute_loss_chunked(None, inputs, batch)
    torch.testing.assert_close(chunked, full, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(chunked, gap)[0], torch.autograd.grad(full, gap)[0], atol=1e-6, rtol=1e-5)
    b = trainer.triage_config.repair_huber_beta
    penalty = sum(b**2 * (math.hypot(1, v / b) - 1) for v in [0.07, 0.37, 0.07, 0.27]) / 7
    expected = dict(
        gate_downweighted_ratio=0.3, gate_weight_mean=1., repair_penalty=penalty, repair_active_segment_ratio=4 / 7)
    # Normalize raw Gate weights [0.1, 1, 1] and [1, 0.1] across each full response.
    policy = (3 * (0.1 + 2 - 1) / 2.1 - 2 + 2 * (-1 + 0.1) / 1.1 + 2 - 1) / 10
    assert full.item() == pytest.approx(0. if empty else 3 * (policy + 0.7 * penalty), abs=1e-6)
    assert set(data['triage']) == set(expected)
    for key, value in expected.items():
        assert data['triage'][key] == pytest.approx(0. if empty else value, rel=1e-6)
        assert trainer._metrics['train'][f'triage/{key}'] == pytest.approx([data['triage'][key]])


@pytest.mark.parametrize('coef,truncated', [(0., True), (1., True), (1., False)])
def test_batch_window_counts(monkeypatch, coef, truncated):
    trainer = _trainer(TriageConfig(repair_segment_size=2, repair_coef=coef))
    trainer.overlong_filter = True
    trainer._is_dynamic_self_distillation = False
    trainer._template_context = lambda template: nullcontext()
    trainer.split_by_mini_batches = lambda samples: [samples[:2], samples[2:]]
    gap, batch = _window()
    if truncated:
        batch.truncated_mask[0] = True
    else:
        batch.truncated_mask = None
    batch.num_repair_segments = None
    chunks = iter(trainer.get_chunked_inputs({'input_ids': gap}, batch, i, j) for i, j in [(0, 2), (2, 5)])
    module = 'swift.rlhf_trainers.grpo_trainer.'
    monkeypatch.setattr(module + 'collate_to_grpo_micro_batch', lambda *a, **kw: next(chunks))
    monkeypatch.setattr(module + 'encode_sample', lambda *a: {})
    monkeypatch.setattr(module + 'build_opsd_samples', lambda samples: False)
    monkeypatch.setattr(module + 'disable_gradient_checkpointing', lambda *a: nullcontext())
    monkeypatch.setattr(module + 'gather_object', lambda x: x + x)
    monkeypatch.setattr(module + 'gather', lambda x: torch.stack([x, x]))
    samples = [SimpleNamespace(rollout_infos={}, rollout_logprobs=[[0.]]) for _ in range(5)]
    samples[-1].rollout_logprobs = [[]]
    batches = trainer._prepare_batch_inputs(samples)
    assert trainer._metrics['train']['completions/clipped_ratio'] == [0.2 if truncated else 0.]
    assert batches[0]['grpo_batch'].rollout_per_token_logps is not None
    assert batches[1]['grpo_batch'].rollout_per_token_logps is None
    for item in batches:
        prepared = item['grpo_batch']
        assert prepared.num_items_in_batch == 20
        if coef:
            assert prepared.num_repair_segments == (10 if truncated else 14)
            assert prepared.num_repair_segments.dtype == torch.int64
        else:
            assert prepared.num_repair_segments is None
        if not truncated and prepared.rollout_per_token_logps is not None:
            loss, data = trainer._compute_loss_and_metrics(
                None, item['model_inputs'], prepared, defer_triage_metrics=True)
            assert torch.isfinite(loss) and torch.equal(data['completion_mask'], prepared.completion_mask)


def test_empty_batch_window():
    trainer = _trainer(TriageConfig())
    trainer.split_by_mini_batches = lambda samples: []
    assert trainer._prepare_batch_inputs([]) == []


def test_dynamic_chunk_gathers_only_real_rows(monkeypatch):
    gap, batch = _window()
    trainer = _trainer(TriageConfig(repair_segment_size=2))
    trainer.dynamic_num_samples = trainer.compute_entropy = trainer.args.log_entropy = True
    trainer.args.top_entropy_quantile = 1.
    trainer._logs = defaultdict(list)
    module = 'swift.rlhf_trainers.grpo_trainer.'

    def gather_rows(rows):
        if isinstance(rows[0], bool):
            return rows + [True]
        if isinstance(rows[0], int):
            return rows + [7]
        assert rows == [1., 2., 3., 4., 5.]
        return rows + [6.] * 7

    def gather_metrics(values):
        assert values.shape == (1, 4) and not values.requires_grad
        return torch.cat([values, torch.zeros_like(values)])

    monkeypatch.setattr(module + 'gather_object', gather_rows)
    monkeypatch.setattr(module + 'gather', gather_metrics)
    entropies = torch.arange(1., 6.).unsqueeze(1).expand_as(gap)
    trainer._compute_loss_chunked(None, {'input_ids': gap, 'entropies': entropies}, batch)
    assert trainer._logs['entropy'] == [1., 2., 3., 4., 5.] + [6.] * 7
    assert trainer._metrics['train']['entropy/mean'] == [57 / 12]
    assert trainer._metrics['train']['triage/gate_weight_mean'] == pytest.approx([0.5])


def test_dynamic_kl_reward_with_uneven_ranks(monkeypatch):
    trainer = _trainer(TriageConfig())
    trainer.dynamic_num_samples = trainer.kl_in_reward = True
    trainer.beta = 0.5
    trainer.reward_weights = torch.ones(1)
    trainer.reward_func_names = ['test']
    trainer.num_generations = 3
    trainer.advantage_estimator = 'grpo'
    trainer.scale_rewards = 'none'
    trainer._logs = {'rewards': defaultdict(list)}
    gap = torch.tensor([[-1., math.nan], [-2., math.nan]])
    batch = _batch(gap, torch.ones_like(gap), torch.isfinite(gap))
    batch.ref_per_token_logps = torch.full_like(gap, -2.)
    samples = [SimpleNamespace(prompt_id='p', request_id=rid) for rid in ['a', 'b']]
    remote = iter([[2.], ['p'], ['c']])
    monkeypatch.setattr('swift.rlhf_trainers.grpo_trainer.gather_object', lambda rows: rows + next(remote))
    adv = trainer._compute_advantages(samples, torch.ones(3, 1), [{'grpo_batch': batch}])
    torch.testing.assert_close(adv, torch.tensor([0., 0.5, -0.5]))


def test_argument_validation():
    with pytest.raises(ValueError, match='use_liger_kernel'):
        GRPOConfig(loss_type='triage', use_liger_kernel=True)
    args = object.__new__(RLHFArguments)
    args.loss_type = 'triage'
    args.use_vllm = True
    args.use_liger_kernel = False
    args._check_triage()
    args.use_vllm = False
    with patch('swift.arguments.rlhf_args.logger.warning') as warning:
        args._check_triage()
        assert 'rollout_per_token_logps' in warning.call_args.args[0]
    args.use_liger_kernel = True
    with pytest.raises(ValueError, match='use_liger_kernel'):
        args._check_triage()
    args.triage_repair_coef = -1
    with pytest.raises(ValueError, match='repair_coef'):
        args._check_triage()
    args.loss_type = 'grpo'
    args._check_triage()


def test_unsupported_vllm(monkeypatch):
    trainer = _trainer(TriageConfig())
    trainer.args.use_vllm = True
    trainer.args.loss_type = 'triage'
    module = 'swift.rlhf_trainers.rollout_mixin.'
    monkeypatch.setattr(module + 'check_vllm_version_ge', lambda version: False)
    monkeypatch.setattr(module + 'is_vllm_available', lambda: True)
    with pytest.raises(ValueError, match='0.10.2'):
        trainer._prepare_vllm()
