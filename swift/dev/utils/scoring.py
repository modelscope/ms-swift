# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
import numpy as np
import torch
from twinkle.processor import PrivilegedView, encode_privileged_feature, encode_privileged_view
from twinkle.processor.trajectory import response_positions
from twinkle.utils import collect  # noqa: F401 -- the recipes import it from here
from twinkle.utils.rl_tensor_utils import flatten_row_groups
from typing import Any, Dict, List, Optional, Sequence


def copy_inputs(features: Sequence[Any]) -> List[Any]:
    """Defensive-copy a forward's inputs: a forward in this process may pad / annotate them in place.

    Remotely the copies are of references, so the cost is small.
    """
    return [copy.deepcopy(feature) for feature in features]


def sequence_logps(logps: Any, features: List[dict]) -> torch.Tensor:
    """Reduce per-token forward logps ``[n, seq_len]`` to one summed sequence logp per feature.

    Rows are full-sequence and right-padded in submission order; each feature's response tokens are
    summed at ``response_positions`` (the same frame the loss mask uses).
    """
    # Materialise the LazyCollect Future first: torch.as_tensor would recurse into its 0-d scalar
    # leaves, where len() raises.
    logps = flatten_row_groups(collect(logps))
    try:
        values = torch.as_tensor(logps).detach().float()
    except ValueError:
        # The megatron backend sizes each row to that sample's own token count, so the rows are
        # ragged. Right-pad with 0: response_positions index inside a row, never past its end.
        rows = []
        for row in logps:
            row = torch.as_tensor(row).detach().float()
            if row.ndim != 1:
                raise ValueError(f'logps rows must be one-dimensional, got shape {tuple(row.shape)}') from None
            rows.append(row)
        values = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0.0)
    if values.dim() == 1:
        values = values.unsqueeze(0)
    if len(values) != len(features):
        raise RuntimeError(f'forward returned {len(values)} rows for {len(features)} features; '
                           'per-row alignment is impossible.')
    seq = []
    for row, feature in zip(values, features):
        positions = response_positions(feature)
        row = row.reshape(-1)
        seq.append(row[positions].sum() if positions else row.new_zeros(()))
    return torch.stack(seq)


def build_reward_weights(reward_weights: Optional[Sequence[float]], n_funcs: int) -> torch.Tensor:
    """Build/validate the per-function weight vector (``None`` -> all-ones).

    Raises:
        ValueError: ``len(reward_weights) != n_funcs``.
    """
    if reward_weights is None:
        return torch.ones(n_funcs, dtype=torch.float32)
    if len(reward_weights) != n_funcs:
        raise ValueError(f'reward_weights length {len(reward_weights)} != number of reward funcs {n_funcs}.')
    return torch.tensor(list(reward_weights), dtype=torch.float32)


def weighted_rewards(rewards_per_func: Any, reward_weights: Optional[List[float]]):
    """Combine the ``[N, n_scorers]`` matrix into one ``[N]`` weighted-sum reward per sample.

    The weights are ``reward_weights`` (``--orm_weights``), defaulting to all-ones so an unweighted channel is
    a plain sum; ``nansum`` keeps a judge's parse-failure ``nan`` from poisoning the total.
    """
    weight_tensor = build_reward_weights(reward_weights, rewards_per_func.shape[1]).to(
        device=rewards_per_func.device, dtype=rewards_per_func.dtype)
    return (rewards_per_func * weight_tensor.unsqueeze(0)).nansum(dim=1)


def accumulate_reward_metric(metric: Any, rewards_per_func: Any, completion_lengths: List[int], *,
                             scorer_names: List[str], reward_weights: Optional[List[float]]) -> None:
    """Feed one batch's rewards + completion lengths into a CompletionRewardMetric.

    Resets first so the metric reflects exactly the batch the upcoming optimizer step(s) train on.
    Per-scorer columns keep their resolved names; with no names only the weighted ``total`` is reported.
    """
    metric.reset()
    names = scorer_names
    rewards: Dict[str, List[float]] = {}
    for col in range(rewards_per_func.shape[1]):
        if col < len(names):
            rewards[names[col]] = [float(v) for v in rewards_per_func[:, col].tolist()]
    rewards['total'] = [float(v) for v in weighted_rewards(rewards_per_func, reward_weights).tolist()]
    metric.accumulate(rewards=rewards, completion_lengths=list(completion_lengths))


def brier_per_question(probs: 'torch.Tensor', target: 'torch.Tensor', mask: 'torch.Tensor') -> 'torch.Tensor':
    """Per-question Brier score over real option slots (row-wise; the batch form averages these)."""
    diff2 = (probs - target).pow(2) * mask
    n_real = mask.sum(dim=-1).clamp(min=1).to(diff2.dtype)
    return diff2.sum(dim=-1) / n_real


def brier_score(probs: 'torch.Tensor', target: 'torch.Tensor', mask: 'torch.Tensor') -> float:
    """Mean Brier score over real option slots (lower is better)."""
    return float(brier_per_question(probs, target, mask).mean())


def nll_per_question(logits: 'torch.Tensor', target: 'torch.Tensor', mask: 'torch.Tensor',
                     temperature: float) -> 'torch.Tensor':
    """Per-question NLL (cross-entropy) of ``softmax(logits / temperature)`` vs target, masked."""
    scaled = logits.float() / max(temperature, 1e-8)
    scaled = scaled.masked_fill(~mask, float('-inf'))
    log_probs = torch.log_softmax(scaled, dim=-1)
    log_probs = torch.nan_to_num(log_probs, nan=-1e4)
    loss = -(target * log_probs).sum(dim=-1)
    n_real = mask.sum(dim=-1).clamp(min=1).to(loss.dtype)
    return loss / n_real


def nll_score(logits: 'torch.Tensor', target: 'torch.Tensor', mask: 'torch.Tensor', temperature: float) -> float:
    """Mean NLL (cross-entropy) of ``softmax(logits / temperature)`` vs target, masked."""
    return float(nll_per_question(logits, target, mask, temperature).mean())


def ece_score(confidences: List[float], correct: List[bool], n_bins: int = 15) -> float:
    """Expected Calibration Error via uniform binning on [0, 1] (lower is better; ~0 = calibrated)."""
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray([1.0 if c else 0.0 for c in correct], dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(conf, bin_edges) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(conf)
    for b in range(n_bins):
        m = bin_idx == b
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(conf[m].mean()) - float(corr[m].mean()))
    return float(ece)


def _row_scores(row: torch.Tensor, positions: List[int], feature: Dict[str, Any]) -> List[float]:
    """One feature's response-token scores from its (possibly right-padded) full-sequence row.

    A response-only row already holds exactly ``len(positions)`` values and is returned as-is; a
    full-sequence row is indexed at the feature's own response positions. A row shorter than the
    feature cannot be aligned and raises rather than silently mis-scoring.
    """
    if row.numel() == len(positions):
        return row.tolist()
    labels = feature.get('labels')
    feature_length = len(labels) if labels is not None else 0
    if row.numel() < feature_length:
        raise RuntimeError(f'forward returned {row.numel()} values for a {feature_length}-token feature; '
                           'response-token alignment is impossible.')
    if (positions and positions[-1] - positions[0] + 1 == len(positions) and bool(np.all(np.diff(positions) == 1))):
        return row.narrow(0, positions[0], len(positions)).tolist()
    return row[positions].tolist()


def response_token_scores(outputs: Any,
                          features: List[Dict[str, Any]],
                          *,
                          output_key: str = 'logps') -> List[List[float]]:
    """Align one whole-batch forward return to one response-token score row per feature.

    ``outputs`` is the forward's return (pending handles resolved here); its ``output_key`` channel
    may hold a batch tensor or variable-length microbatches, including their JSON form.
    Full-sequence right-padded rows are indexed at each feature's response positions; rows already
    declared ``output_frame='response'`` pass through without reading a feature.
    """
    outputs = collect(outputs)
    values = outputs.get(output_key) if isinstance(outputs, dict) else outputs
    # The channel itself may be a stashed pending handle; materialise it before tensor conversion,
    # which would otherwise probe len() on the remote collected value.
    values = collect(values)
    if values is None:
        raise RuntimeError(f'the forward returned no {output_key!r} channel.')
    frames = outputs.get('field_frames') if isinstance(outputs, dict) else None
    if isinstance(frames, dict) and frames.get(output_key) == 'response':
        # The scoring ranks projected every row onto its own response positions, so these rows ARE
        # the per-feature scores. Nothing here opens a feature: under ray the features are references.
        rows = [collect(row) for row in values]
        if len(rows) != len(features):
            raise RuntimeError(f'forward returned {len(rows)} rows for {len(features)} features; '
                               'per-row alignment is impossible.')
        return [[float(value) for value in row] for row in rows]
    if not (isinstance(values, (list, tuple)) and values and isinstance(values[0],
                                                                        (list, tuple, np.ndarray, torch.Tensor))):
        values = [values]
    rows = []
    for batch in values:
        batch = collect(batch)
        batch = torch.as_tensor(batch).detach().float().cpu()
        rows.extend(batch.unbind(0) if batch.dim() > 1 else [batch])
    if len(rows) != len(features):
        raise RuntimeError(f'forward returned {len(rows)} rows for {len(features)} features; '
                           'per-row alignment is impossible.')
    return [
        _row_scores(row.reshape(-1), response_positions(feature), feature)
        for row, feature in zip(rows, features, strict=True)
    ]
