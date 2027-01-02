# Copyright (c) ModelScope Contributors. All rights reserved.
"""TRIAGE (arXiv:2610.07043) for padded [batch, tokens] log-probabilities and advantages."""

import math
import torch
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional, Tuple


@dataclass
class TriageConfig:
    gate_segment_size: int = 64
    gate_mean_gap_threshold: float = -0.15
    gate_mean_gap_weight: float = 0.3
    gate_severe_gap_threshold: float = -0.45
    gate_severe_weight: float = 0.1
    gate_tail_gap_threshold: float = -1.5
    gate_tail_count: int = 2
    repair_segment_size: int = 128
    repair_gap_threshold: float = -0.03
    repair_huber_beta: float = 0.022360679775
    repair_coef: float = 0.015

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int:
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f'triage_{field.name} must be a positive integer.')
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'triage_{field.name} must be finite.')
        if not self.gate_severe_gap_threshold < self.gate_mean_gap_threshold < 0:
            raise ValueError('Expected triage_gate_severe_gap_threshold < triage_gate_mean_gap_threshold < 0.')
        if self.gate_tail_gap_threshold >= 0:
            raise ValueError('triage_gate_tail_gap_threshold must be negative.')
        if not 1e-8 <= self.gate_severe_weight <= self.gate_mean_gap_weight <= 1:
            raise ValueError('Expected 1e-8 <= triage_gate_severe_weight <= triage_gate_mean_gap_weight <= 1.')
        if self.repair_gap_threshold > 0:
            raise ValueError('triage_repair_gap_threshold must be non-positive.')
        if self.repair_huber_beta <= 0:
            raise ValueError('triage_repair_huber_beta must be positive.')
        if self.repair_coef < 0:
            raise ValueError('triage_repair_coef must be non-negative.')

    @classmethod
    def from_args(cls, args: Any) -> 'TriageConfig':
        return cls(**{f.name: getattr(args, f'triage_{f.name}') for f in fields(cls)})


def _segment_ids(active: torch.Tensor, segment_size: int) -> Tuple[torch.Tensor, int]:
    """Anchor each row at its first active token. Internal masked positions still occupy space."""
    width = active.shape[1]
    if not width:
        return torch.empty_like(active, dtype=torch.int64), 0
    start = active.long().argmax(dim=1, keepdim=True)
    offsets = torch.arange(width, device=active.device) - start
    return offsets.clamp_min(0) // segment_size, (width + segment_size - 1) // segment_size


def _segment_sums(values: torch.Tensor, ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    return values.new_zeros((values.shape[0], num_segments)).scatter_add_(1, ids, values)


def count_segments(completion_mask: torch.Tensor, segment_size: int) -> torch.Tensor:
    """Count nonempty segments, including partial segments, across all responses."""
    active = completion_mask > 0
    ids, size = _segment_ids(active, segment_size)
    return (_segment_sums(active.long(), ids, size) > 0).sum()


def _segment_stats(delta: torch.Tensor, advantages: torch.Tensor, active: torch.Tensor,
                   segment_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ids, size = _segment_ids(active, segment_size)
    dtype = torch.float64 if delta.dtype == torch.float64 else torch.float32
    gaps = torch.where(active, delta.to(dtype), 0.0)
    scores = torch.where(active, advantages.detach().to(dtype), 0.0)
    counts = _segment_sums(active.to(dtype), ids, size)
    means = _segment_sums(gaps, ids, size) / counts.clamp_min(1)
    return ids, means, _segment_sums(scores, ids, size), counts


@torch.no_grad()
def compute_gate_weights(delta: torch.Tensor, advantages: torch.Tensor, completion_mask: torch.Tensor,
                         config: TriageConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return detached unit-mean response weights and the pre-normalization downweight mask."""
    active = completion_mask > 0
    if delta.dtype in (torch.float16, torch.bfloat16):
        delta = delta.float()
    ids, mean_gap, advantage_sum, _ = _segment_stats(delta, advantages, active, config.gate_segment_size)
    tail = active & (delta < config.gate_tail_gap_threshold)
    tail_count = _segment_sums(tail.to(mean_gap.dtype), ids, mean_gap.shape[1])
    tail_fraction = (tail_count / float(config.gate_tail_count)).clamp(max=1.0)
    # Interpolate without subtracting the severe weight from one, which loses tiny weights in fp32.
    tail_weight = (1.0 - tail_fraction) + config.gate_severe_weight * tail_fraction
    mean_weight = torch.ones_like(mean_gap).masked_fill_(mean_gap < config.gate_mean_gap_threshold,
                                                         config.gate_mean_gap_weight)
    mean_weight.masked_fill_(mean_gap < config.gate_severe_gap_threshold, config.gate_severe_weight)
    segment_weight = torch.where(advantage_sum < 0, torch.minimum(mean_weight, tail_weight), 1.0)
    raw = torch.where(active & (delta < 0), segment_weight.gather(1, ids), 1.0)
    mass = (raw * active).sum(dim=1, keepdim=True)
    scale = active.sum(dim=1, keepdim=True).to(mass.dtype) / mass.clamp_min(config.gate_severe_weight)
    return torch.where(active, raw * scale, 1.0), raw < 1.0


def compute_repair_penalty_with_stats(delta: torch.Tensor, advantages: torch.Tensor, completion_mask: torch.Tensor,
                                      config: TriageConfig) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Sum one-sided pseudo-Huber penalties and count valid, positive and violating segments."""
    if delta.shape[1] == 0:
        dtype = torch.float64 if delta.dtype == torch.float64 else torch.float32
        zero = delta.new_zeros((), dtype=torch.int64)
        return delta.sum().to(dtype) * 0.0, dict(valid_segments=zero, positive_segments=zero, active_segments=zero)
    _, mean_gap, advantage_sum, counts = _segment_stats(delta, advantages, completion_mask > 0,
                                                        config.repair_segment_size)
    beta = config.repair_huber_beta
    violation = torch.relu(config.repair_gap_threshold - mean_gap)
    # Rationalize hypot(v, beta) - beta to retain small violations without squaring large ones.
    root = torch.hypot(violation, torch.full_like(violation, beta))
    penalty = beta * violation * (violation / (root + beta))
    valid = counts > 0
    positive = valid & (advantage_sum > 0)
    return (penalty * positive).sum(), {
        'valid_segments': valid.sum(),
        'positive_segments': positive.sum(),
        'active_segments': (positive & (violation > 0)).sum(),
    }


def compute_repair_penalty(delta: torch.Tensor, advantages: torch.Tensor, completion_mask: torch.Tensor,
                           config: TriageConfig) -> torch.Tensor:
    """Return the unnormalized Repair sum before applying the coefficient."""
    return compute_repair_penalty_with_stats(delta, advantages, completion_mask, config)[0]


def reduce_triage_loss(per_token_loss, delta, advantages, completion_mask, config, gate_weights, downweighted,
                       num_items_in_batch, num_repair_segments, num_processes):
    """Reduce the gated, corrected token loss and Repair on the final mask using update-wide denominators."""
    if isinstance(num_processes, bool) or not isinstance(num_processes, int) or num_processes < 1:
        raise ValueError('num_processes must be a positive integer.')
    active = completion_mask > 0
    tokens = active.sum()
    dtype = torch.float64 if per_token_loss.dtype == torch.float64 else torch.float32
    token_loss = torch.where(active, per_token_loss, 0.0).sum(dtype=dtype)
    if num_items_in_batch is None:
        normalizer = tokens.to(token_loss).clamp_min(1)
    else:
        normalizer = num_items_in_batch.to(token_loss).clamp_min(1) / num_processes
    loss = token_loss / normalizer
    repair_loss = active_ratio = loss.new_zeros(())
    valid = tokens.new_zeros((), dtype=torch.int64)
    if config.repair_coef > 0:
        penalty, stats = compute_repair_penalty_with_stats(delta, advantages, completion_mask, config)
        valid = stats['valid_segments']
        active_ratio = stats['active_segments'].float() / valid.float().clamp_min(1)
        if num_repair_segments is None:
            repair_normalizer = valid.to(penalty).clamp_min(1)
        else:
            repair_normalizer = num_repair_segments.to(penalty).clamp_min(1) / num_processes
        repair_loss = penalty / repair_normalizer
        loss = loss + config.repair_coef * repair_loss
    gate_weights = torch.where(active, gate_weights.detach(), 0.0)
    downweighted = torch.where(active, downweighted.detach(), 0.0)
    metrics = {
        'gate_downweighted_ratio': downweighted.sum(dtype=dtype) / tokens.clamp_min(1),
        'gate_weight_mean': gate_weights.sum(dtype=dtype) / tokens.clamp_min(1),
        'repair_penalty': repair_loss.detach(),
        'repair_active_segment_ratio': active_ratio,
    }
    return loss, metrics, valid


def compute_triage_loss(per_token_logps: torch.Tensor,
                        old_per_token_logps: Optional[torch.Tensor],
                        rollout_per_token_logps: torch.Tensor,
                        advantages: torch.Tensor,
                        completion_mask: torch.Tensor,
                        config: TriageConfig,
                        *,
                        epsilon_low: float = 0.2,
                        epsilon_high: float = 0.2,
                        delta: Optional[float] = None,
                        rollout_is_weights: Optional[torch.Tensor] = None,
                        entropy_mask: Optional[torch.Tensor] = None,
                        per_token_kl: Optional[torch.Tensor] = None,
                        beta: float = 0.0,
                        num_items_in_batch: Optional[torch.Tensor] = None,
                        num_repair_segments: Optional[torch.Tensor] = None,
                        num_processes: int = 1) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compose token-level PPO and TRIAGE. Pass both global counts when splitting an update."""
    if rollout_per_token_logps is None:
        raise ValueError("loss_type='triage' requires rollout_per_token_logps.")
    active = completion_mask > 0
    if per_token_logps.dtype in (torch.float16, torch.bfloat16):
        per_token_logps = per_token_logps.float()
    old = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps
    ratio = torch.where(active, per_token_logps - old, 0.0).exp()
    clipped = ratio.clamp(1 - epsilon_low, 1 + epsilon_high)
    if delta is not None:
        ratio = ratio.clamp(max=delta)
    advantages = torch.where(active, advantages, 0.0)
    gap = per_token_logps - rollout_per_token_logps.detach()
    weights, downweighted = compute_gate_weights(gap, advantages, active, config)
    policy = -torch.minimum(ratio * advantages, clipped * advantages) * weights
    if entropy_mask is not None:
        policy = policy * torch.where(active, entropy_mask, 0.0)
    if per_token_kl is not None:
        policy = policy + beta * torch.where(active, per_token_kl, 0.0)
    if rollout_is_weights is not None:
        policy = policy * torch.where(active, rollout_is_weights, 0.0)
    loss, metrics, _ = reduce_triage_loss(policy, gap, advantages, active, config, weights, downweighted,
                                          num_items_in_batch, num_repair_segments, num_processes)
    return loss, metrics
