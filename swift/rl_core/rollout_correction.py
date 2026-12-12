# Copyright (c) ModelScope Contributors. All rights reserved.
"""Backend-neutral rollout off-policy correction and diagnostics for GRPO.

Pure tensor functions shared across HF, Megatron, and Megatron-Ray GRPO
trainers:

* Rollout importance sampling (``token_truncate``, ``token_mask``,
  ``sequence_truncate``, ``sequence_mask``).
* DeepSeek-V3.2 off-policy sequence masking
  (https://arxiv.org/abs/2512.02556).
* Off-policy diagnostic metrics (KL, K3 KL, perplexity, chi-squared
  divergence) and importance-sampling correction diagnostics (mean weight,
  effective sample size, clipped/masked fraction).

All reductions isolate non-completion tokens with ``masked_fill`` rather than
zero multiplication (so ``-inf``/``NaN`` sentinels outside ``completion_mask``
cannot propagate) and exclude sequences with zero active completion tokens
(e.g., sequences dropped by ``overlong_filter`` or off-policy masking) from
sequence-level averages, extrema, and fractions.
"""
import torch
from typing import Dict, Optional, Sequence

ROLLOUT_LOG_RATIO_SAFETY_BOUND: float = 20.0
_VALID_IS_MODES = ('token_truncate', 'token_mask', 'sequence_truncate', 'sequence_mask')

__all__ = [
    'ROLLOUT_LOG_RATIO_SAFETY_BOUND',
    'apply_rollout_importance_sampling',
    'compute_is_correction_metrics',
    'compute_off_policy_sequence_mask',
    'compute_real_loss',
    'compute_rollout_offpolicy_metrics',
    'compute_sequence_level_ratios',
    'reduce_rollout_metrics',
]


def _validate_threshold(threshold: float) -> None:
    if threshold <= 0:
        raise ValueError(f'rollout_importance_sampling_threshold must be > 0, got {threshold}')


def _masked_token_mean(values: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` over ``mask_bool`` tokens; returns ``NaN`` when empty."""
    safe = values.float().masked_fill(~mask_bool, 0.0)
    count = mask_bool.sum()
    nan = torch.full((), float('nan'), device=values.device, dtype=torch.float32)
    return torch.where(count > 0, safe.sum() / count.clamp(min=1), nan)


def _valid_seq_mean(seq_values: torch.Tensor, valid_seq: torch.Tensor) -> torch.Tensor:
    """Mean of per-sequence values over sequences with at least one valid token."""
    safe = seq_values.float().masked_fill(~valid_seq, 0.0)
    count = valid_seq.sum()
    nan = torch.full((), float('nan'), device=seq_values.device, dtype=torch.float32)
    return torch.where(count > 0, safe.sum() / count.clamp(min=1), nan)


def _valid_seq_max(seq_values: torch.Tensor, valid_seq: torch.Tensor) -> torch.Tensor:
    """Maximum of per-sequence values over valid sequences; ``NaN`` when none are valid."""
    filled = seq_values.float().masked_fill(~valid_seq, float('-inf'))
    nan = torch.full((), float('nan'), device=seq_values.device, dtype=torch.float32)
    return torch.where(valid_seq.any(), filled.max(), nan)


def _valid_seq_min(seq_values: torch.Tensor, valid_seq: torch.Tensor) -> torch.Tensor:
    """Minimum of per-sequence values over valid sequences; ``NaN`` when none are valid."""
    filled = seq_values.float().masked_fill(~valid_seq, float('inf'))
    nan = torch.full((), float('nan'), device=seq_values.device, dtype=torch.float32)
    return torch.where(valid_seq.any(), filled.min(), nan)


def compute_sequence_level_ratios(
    rollout_log_ratio: torch.Tensor,
    completion_mask: torch.Tensor,
    safety_bound: float = ROLLOUT_LOG_RATIO_SAFETY_BOUND,
) -> torch.Tensor:
    """Compute sequence-level IS ratios as geometric means directly in log-space.

    Computing ``exp(mean(clamp(log_ratio)))`` in FP32 avoids ``exp -> log``
    round-trip precision loss and FP16/BF16 underflow, while ``masked_fill``
    prevents ``-inf``/``NaN`` outside ``completion_mask`` from poisoning the
    per-sequence average.

    Args:
        rollout_log_ratio: Per-token log-ratio ``log(pi_train / pi_rollout)``,
            shape ``[B, T]``.
        completion_mask: Active completion token mask, shape ``[B, T]``.
        safety_bound: Symmetric clamp bound applied to per-token log-ratios.

    Returns:
        Sequence-level geometric-mean ratios of shape ``[B]`` in
        ``rollout_log_ratio.dtype``. Sequences with zero valid tokens yield ``1.0``.
    """
    mask_bool = completion_mask.bool()
    safe_log_ratio = rollout_log_ratio.float().masked_fill(~mask_bool, 0.0)
    safe_log_ratio = torch.clamp(safe_log_ratio, min=-safety_bound, max=safety_bound)
    seq_token_counts = mask_bool.sum(dim=-1)
    seq_log_ratios = safe_log_ratio.sum(dim=-1) / seq_token_counts.clamp(min=1)
    return torch.exp(seq_log_ratios).to(dtype=rollout_log_ratio.dtype)


def apply_rollout_importance_sampling(
    rollout_log_ratio: torch.Tensor,
    completion_mask: torch.Tensor,
    mode: Optional[str],
    threshold: float,
    safety_bound: float = ROLLOUT_LOG_RATIO_SAFETY_BOUND,
) -> torch.Tensor:
    """Compute rollout importance sampling weights for GRPO policy loss.

    Args:
        rollout_log_ratio: Per-token ``log(pi_train / pi_rollout)``, shape ``[B, T]``.
        completion_mask: Active completion token mask, shape ``[B, T]``.
        mode: One of ``'token_truncate'``, ``'token_mask'``, ``'sequence_truncate'``,
            ``'sequence_mask'``. Unrecognized modes fall back to unclamped ``is_ratio``.
        threshold: Upper truncation/masking threshold ``C > 0``.
        safety_bound: Symmetric clamp bound applied to per-token log-ratios.

    Returns:
        Importance sampling weights of shape ``[B, T]`` in ``rollout_log_ratio.dtype``.
    """
    if mode in _VALID_IS_MODES:
        _validate_threshold(threshold)

    mask_bool = completion_mask.bool()
    safe_log_ratio = rollout_log_ratio.float().masked_fill(~mask_bool, 0.0)
    safe_log_ratio = torch.clamp(safe_log_ratio, min=-safety_bound, max=safety_bound)
    is_ratio = torch.exp(safe_log_ratio)

    if mode == 'token_truncate':
        is_weights = torch.clamp(is_ratio, max=threshold)
    elif mode == 'token_mask':
        is_weights = torch.where(is_ratio <= threshold, is_ratio, torch.zeros_like(is_ratio))
    elif mode == 'sequence_truncate':
        seq_ratios = compute_sequence_level_ratios(safe_log_ratio, mask_bool, safety_bound=safety_bound)
        clipped_seq_ratios = torch.clamp(seq_ratios, max=threshold)
        is_weights = clipped_seq_ratios.unsqueeze(-1).expand_as(is_ratio)
    elif mode == 'sequence_mask':
        seq_ratios = compute_sequence_level_ratios(safe_log_ratio, mask_bool, safety_bound=safety_bound)
        seq_mask = (seq_ratios <= threshold).to(dtype=is_ratio.dtype)
        is_weights = is_ratio * seq_mask.unsqueeze(-1)
    else:
        is_weights = is_ratio

    return is_weights.to(dtype=rollout_log_ratio.dtype)


def compute_off_policy_sequence_mask(
    per_token_logps: torch.Tensor,
    old_policy_per_token_logps: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    """Compute DeepSeek-V3.2 off-policy sequence mask.

    Masks out sequences where BOTH:
    1. ``mean_{t in mask}(old_policy_logps - per_token_logps) > delta``
    2. ``advantage < 0``

    Args:
        per_token_logps: Current policy log-probs, shape ``[B, T]``.
        old_policy_per_token_logps: Rollout or old policy log-probs, shape ``[B, T]``.
        completion_mask: Active completion token mask, shape ``[B, T]``.
        advantages: Per-sequence ``[B]`` or per-token ``[B, T]`` advantages.
        delta: Threshold on sequence-mean log-prob deviation.

    Returns:
        Boolean tensor of shape ``[B]`` where ``True`` keeps the sequence and
        ``False`` masks it out.
    """
    mask_bool = completion_mask.bool()
    log_ratio = (old_policy_per_token_logps.float() - per_token_logps.float()).masked_fill(~mask_bool, 0.0)
    seq_token_counts = mask_bool.sum(dim=-1)
    seq_mean_log_ratio = log_ratio.sum(dim=-1) / seq_token_counts.clamp(min=1)

    if advantages.ndim == 2:
        safe_adv = advantages.float().masked_fill(~mask_bool, 0.0)
        seq_advantages = safe_adv.sum(dim=-1) / seq_token_counts.clamp(min=1)
    else:
        seq_advantages = advantages.float()

    exceeds_threshold = (seq_token_counts > 0) & (seq_mean_log_ratio > delta)
    negative_advantage = seq_advantages < 0
    should_mask = exceeds_threshold & negative_advantage
    return ~should_mask


def compute_rollout_offpolicy_metrics(
    per_token_logps: torch.Tensor,
    rollout_per_token_logps: torch.Tensor,
    completion_mask: torch.Tensor,
    safety_bound: float = ROLLOUT_LOG_RATIO_SAFETY_BOUND,
) -> Dict[str, torch.Tensor]:
    """Compute local off-policy diagnostic metrics between training and rollout policies.

    Returns scalar FP32 tensors (suitable for cross-rank gathering via ``nanmean`` /
    ``nanmax`` / ``nanmin``). Sequences with zero active completion tokens are
    excluded from all sequence-level averages and extrema; if the entire local
    batch has no active tokens, metrics evaluate to ``NaN`` so cross-rank
    nan-aware reductions skip the empty shard.
    """
    mask_bool = completion_mask.bool()
    seq_token_counts = mask_bool.sum(dim=-1)
    valid_seq = seq_token_counts > 0

    safe_train_lp = per_token_logps.float().masked_fill(~mask_bool, 0.0)
    safe_rollout_lp = rollout_per_token_logps.float().masked_fill(~mask_bool, 0.0)

    mean_log_prob_training = safe_train_lp.sum(dim=-1) / seq_token_counts.clamp(min=1)
    mean_log_prob_rollout = safe_rollout_lp.sum(dim=-1) / seq_token_counts.clamp(min=1)

    metrics: Dict[str, torch.Tensor] = {}
    metrics['training_ppl'] = _valid_seq_mean(torch.exp(-mean_log_prob_training), valid_seq)
    metrics['training_log_ppl'] = _valid_seq_mean(-mean_log_prob_training, valid_seq)

    # log_ratio = log(pi_training / pi_rollout) on active tokens, 0 elsewhere.
    log_ratio = safe_train_lp - safe_rollout_lp
    metrics['kl'] = _masked_token_mean(-log_ratio, mask_bool)

    log_ratio_safe = torch.clamp(log_ratio, min=-safety_bound, max=safety_bound)
    k3_kl_matrix = torch.clamp(torch.exp(log_ratio_safe) - log_ratio_safe - 1.0, min=-10.0, max=10.0)
    metrics['k3_kl'] = _masked_token_mean(k3_kl_matrix, mask_bool)

    metrics['rollout_ppl'] = _valid_seq_mean(torch.exp(-mean_log_prob_rollout), valid_seq)
    metrics['rollout_log_ppl'] = _valid_seq_mean(-mean_log_prob_rollout, valid_seq)

    log_ppl_diff = mean_log_prob_rollout - mean_log_prob_training
    metrics['log_ppl_diff'] = _valid_seq_mean(log_ppl_diff, valid_seq)
    metrics['log_ppl_abs_diff'] = _valid_seq_mean(log_ppl_diff.abs(), valid_seq)
    metrics['log_ppl_diff_max'] = _valid_seq_max(log_ppl_diff, valid_seq)
    metrics['log_ppl_diff_min'] = _valid_seq_min(log_ppl_diff, valid_seq)

    log_ppl_diff_safe = torch.clamp(log_ppl_diff, min=-safety_bound, max=safety_bound)
    metrics['ppl_ratio'] = _valid_seq_mean(torch.exp(log_ppl_diff_safe), valid_seq)

    rho_token = torch.exp(log_ratio_safe)
    metrics['chi2_token'] = _masked_token_mean(rho_token.square(), mask_bool) - 1.0

    log_ratio_mean = log_ratio.sum(dim=-1) / seq_token_counts.clamp(min=1)
    log_ratio_mean_safe = torch.clamp(log_ratio_mean, min=-safety_bound, max=safety_bound)
    rho_geo = torch.exp(log_ratio_mean_safe)
    metrics['chi2_seq'] = _valid_seq_mean(rho_geo.square(), valid_seq) - 1.0

    return metrics


def compute_is_correction_metrics(
    rollout_log_ratio: torch.Tensor,
    is_weights: torch.Tensor,
    completion_mask: torch.Tensor,
    mode: str,
    threshold: float,
    safety_bound: float = ROLLOUT_LOG_RATIO_SAFETY_BOUND,
) -> Dict[str, torch.Tensor]:
    """Compute local IS correction diagnostics (``is_weight_mean``, ``ess``, ``clipped_frac``).

    Normalized Kish ESS is computed as ``E[w]^2 / E[w^2]`` directly over active
    completion tokens (without clamping masked-out zero weights up to
    ``1 / threshold``), so masked tokens reduce ESS accurately and an all-masked
    batch reports ``ess = 0.0`` rather than ``1.0``.
    """
    _validate_threshold(threshold)

    mask_bool = completion_mask.bool()
    seq_token_counts = mask_bool.sum(dim=-1)
    valid_seq = seq_token_counts > 0
    has_tokens = mask_bool.any()

    safe_log_ratio = rollout_log_ratio.float().masked_fill(~mask_bool, 0.0)
    safe_log_ratio = torch.clamp(safe_log_ratio, min=-safety_bound, max=safety_bound)
    is_ratio = torch.exp(safe_log_ratio)

    safe_weights = is_weights.float().masked_fill(~mask_bool, 0.0).clamp(min=0.0)
    mean_is_weight = _masked_token_mean(safe_weights, mask_bool)
    mean_sq_weight = _masked_token_mean(safe_weights.square(), mask_bool)

    zero = torch.zeros((), device=rollout_log_ratio.device, dtype=torch.float32)
    nan = torch.full((), float('nan'), device=rollout_log_ratio.device, dtype=torch.float32)
    ess_valid = torch.where(mean_sq_weight > 0, mean_is_weight.square() / mean_sq_weight.clamp(min=1e-12), zero)
    ess = torch.where(has_tokens, ess_valid, nan)

    if mode in ('token_truncate', 'token_mask'):
        if mode == 'token_truncate':
            clipped_frac = _masked_token_mean((is_ratio > threshold).float(), mask_bool)
        else:
            clipped_frac = _masked_token_mean((safe_weights == 0).float(), mask_bool)
    else:
        seq_ratios = compute_sequence_level_ratios(safe_log_ratio, mask_bool, safety_bound=safety_bound)
        clipped_frac = _valid_seq_mean((seq_ratios > threshold).float(), valid_seq)

    return {
        'is_weight_mean': mean_is_weight,
        'ess': ess,
        'clipped_frac': clipped_frac,
    }


def reduce_rollout_metrics(
    gathered: torch.Tensor,
    keys: Sequence[str],
) -> Dict[str, torch.Tensor]:
    """Reduce rank- or chunk-stacked rollout correction metrics of shape ``[W, M]``.

    Averages are reduced with ``nanmean`` and ``log_ppl_diff_max`` /
    ``log_ppl_diff_min`` use NaN-ignoring extrema so an all-masked shard
    (whose local metrics are ``NaN``) never poisons global statistics.
    """
    if gathered.ndim == 1:
        gathered = gathered.unsqueeze(0)
    gathered_fp32 = gathered.float()
    reduced: Dict[str, torch.Tensor] = dict(zip(keys, gathered_fp32.nanmean(dim=0).unbind()))
    for idx, key in enumerate(keys):
        if key == 'log_ppl_diff_max':
            col = gathered_fp32[:, idx]
            reduced[key] = _valid_seq_max(col, ~torch.isnan(col))
        elif key == 'log_ppl_diff_min':
            col = gathered_fp32[:, idx]
            reduced[key] = _valid_seq_min(col, ~torch.isnan(col))
    return reduced


def compute_real_loss(
    log_ratio: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    num_generations: int,
    real_tau: float,
) -> torch.Tensor:
    """Compute REAL policy loss (https://arxiv.org/abs/2602.05630).

    Isolates non-completion tokens with ``masked_fill`` and excludes sequences
    whose ``completion_mask`` has zero active tokens (e.g., sequences dropped by
    ``overlong_filter`` or ``off_policy_sequence_mask``) from both positive and
    negative sets so masked-out sequences are never treated as negative samples.

    Args:
        log_ratio: Per-token ``per_token_logps - old_per_token_logps``, shape ``[B, T]``.
        advantages: Per-token ``[B, T]`` or per-sequence ``[B]`` advantages.
        completion_mask: Active completion token mask, shape ``[B, T]``.
        num_generations: Group size ``K``.
        real_tau: Temperature parameter ``tau``.

    Returns:
        Scalar REAL policy loss tensor (preserves autograd graph on ``log_ratio``).
    """
    mask_bool = completion_mask.bool()
    seq_token_counts = mask_bool.sum(dim=-1)
    seq_valid = seq_token_counts > 0

    safe_log_ratio = log_ratio.masked_fill(~mask_bool, 0.0)
    global_scores = safe_log_ratio.sum(dim=-1) / seq_token_counts.clamp(min=1)

    if advantages.ndim == 2:
        safe_adv = advantages.masked_fill(~mask_bool, 0.0)
        seq_advantages = safe_adv.sum(dim=-1) / seq_token_counts.clamp(min=1)
    else:
        seq_advantages = advantages

    group_scores = global_scores.view(-1, num_generations)
    group_rewards = seq_advantages.view(-1, num_generations)
    group_valid = seq_valid.view(-1, num_generations)

    pos_mask = (group_rewards > 0) & group_valid
    neg_mask = (group_rewards <= 0) & group_valid
    valid_mask = (pos_mask.sum(dim=1) != 0) & (neg_mask.sum(dim=1) != 0)

    if not valid_mask.any():
        return torch.tensor(0.0, device=global_scores.device, dtype=global_scores.dtype) * global_scores.mean()

    batch_scores = group_scores[valid_mask]
    batch_pos_mask = pos_mask[valid_mask]
    batch_neg_mask = neg_mask[valid_mask]

    scaled_scores = batch_scores / real_tau
    zeros = torch.zeros(batch_scores.size(0), 1, device=batch_scores.device, dtype=batch_scores.dtype)

    neg_input = scaled_scores.masked_fill(~batch_neg_mask, float('-inf'))
    neg_loss = torch.logsumexp(torch.cat([neg_input, zeros], dim=1), dim=1)

    pos_input = (-scaled_scores).masked_fill(~batch_pos_mask, float('-inf'))
    pos_loss = torch.logsumexp(torch.cat([pos_input, zeros], dim=1), dim=1)

    return (neg_loss + pos_loss).sum() / group_rewards.size(0)
