# Copyright (c) ModelScope Contributors. All rights reserved.
"""A6 (gap_20261129 L2 formula layer): RFT selection / dedup / shortfall semantics, CPU PR-tier.

Independent oracle: hand-written numpy/python per-group argmax / top-k / threshold counts,
never another path of the implementation. Exact integer counts (tol 0) and atol 1e-6 for
the fp32 distribution statistics.

Sub-checks:
  * A6.1 selection ratio: best_of_n keeps exactly 1 per group (ratio 1/N), top_k keeps
    min(k, N), threshold keeps the independent count of rewards >= cutoff;
  * A6.2 dedup / ordering: kept indices are UNIQUE (no row kept twice), each belongs to its
    own group, best-first within a group, ties resolve deterministically (stable sort),
    rft_max_samples_per_prompt caps every mode;
  * A6.3 shortfall: an unreachable threshold keeps NOTHING (empty list), a non-multiple row
    count is refused, and rft_kept_per_prompt mirrors the selector's per-prompt budget;
  * A6.4 distribution shift: after one rejection round the kept subset's reward/length
    distribution differs from the generated one by a measured statistic (selection shift).

Reverse control per sub-check: single data/parameter point perturbation, the SAME assertion
shown RED for the right reason, then restored GREEN. No product source edited, no injection.

Product code under test (live tree):
  swift/dev/recipe/rft/run_rft.py -- RFTSelector._select_keep / select (lines 177-208),
                                     rft_kept_per_prompt (lines 87-105)
"""

import numpy as np
import pytest

from swift.dev.config import RLConfig
from swift.dev.recipe.rft.run_rft import RFTSelector, rft_kept_per_prompt

TOL = 1e-6

MEASUREMENTS = []


def _record(tag, expected, measured, tol, reverse_measured=None, reverse_msg=None):
    MEASUREMENTS.append(
        {
            "tag": tag,
            "expected": float(expected),
            "measured": float(measured),
            "tol": tol,
            "reverse_measured": None if reverse_measured is None else float(reverse_measured),
            "reverse_red": reverse_msg,
        }
    )


def _close(measured, expected, tol, tag):
    assert abs(float(measured) - float(expected)) <= tol, (
        f"{tag} measured={float(measured):.9g} expected={float(expected):.9g} tol={tol:g}"
    )


def _red(fn, tag):
    try:
        fn()
    except AssertionError as exc:
        assert tag in str(exc), f"{tag}: red for the wrong reason: {exc}"
        return str(exc)
    raise AssertionError(f"{tag}: reverse control did NOT go red")


def _keep_oracle(rewards, n, mode, k=1, threshold=0.0, cap=None):
    """Hand-written per-group selection: stable best-first order, then the mode's cut."""
    kept = []
    for start in range(0, len(rewards), n):
        group = rewards[start : start + n]
        order = sorted(range(n), key=lambda i: group[i], reverse=True)  # stable, best-first
        if mode == "best_of_n":
            local = order[:1]
        elif mode == "top_k":
            local = order[: max(1, k)]
        else:
            local = [i for i in order if group[i] >= threshold]
        if cap is not None:
            local = local[:cap]
        kept.extend(start + i for i in local)
    return kept


# --- A6.1 selection ratio against independent counts ---------------------------------------------


def test_selection_ratio_three_modes():
    tag = "a6.selection_ratio"
    rng = np.random.default_rng(23)
    n, groups = 4, 8
    rewards = rng.uniform(-1.0, 1.0, size=n * groups).tolist()
    cases = [
        ("best_of_n", {}, groups),  # exactly 1 per group -> ratio 1/N
        ("top_k", {"rft_top_k": 2}, 2 * groups),
        ("top_k", {"rft_top_k": 9}, n * groups),  # k > N keeps all N
        ("threshold", {"rft_threshold": 0.0}, int(sum(r >= 0.0 for r in rewards))),
    ]
    for mode, extra, expected_count in cases:
        sel = RFTSelector(num_generations=n, rft_select=mode, **extra)
        kept = sel.select(len(rewards), rewards)
        oracle = _keep_oracle(rewards, n, mode, k=extra.get("rft_top_k", 1), threshold=extra.get("rft_threshold", 0.0))
        assert kept == oracle, f"{tag}.{mode}: kept {kept} != oracle {oracle}"
        assert len(kept) == expected_count, f"{tag}.{mode}: count {len(kept)} != {expected_count}"
        _record(f"{tag}.{mode}.{extra}", expected_count, len(kept), 0)
    # reverse control: single point -- raise the threshold above every reward -> the
    # "keeps the independent >= count" assertion must go RED for the right reason.
    sel_hi = RFTSelector(num_generations=n, rft_select="threshold", rft_threshold=2.0)
    kept_hi = sel_hi.select(len(rewards), rewards)
    msg = _red(lambda: _close(len(kept_hi), int(sum(r >= 0.0 for r in rewards)), 0, tag), tag)
    MEASUREMENTS[-1]["reverse_measured"] = float(len(kept_hi))
    MEASUREMENTS[-1]["reverse_red"] = msg


# --- A6.2 dedup / ordering / cap ------------------------------------------------------------------


def test_dedup_unique_indices_and_order():
    tag = "a6.dedup_order"
    n = 4
    # group 0 has a TIE for the maximum (indices 1 and 3): stable sort must keep index 1;
    # group 1 is all-equal: best_of_n keeps index 0 of the group.
    rewards = [0.2, 0.9, 0.5, 0.9, 0.3, 0.3, 0.3, 0.3]
    sel = RFTSelector(num_generations=n, rft_select="top_k", rft_top_k=3)
    kept = sel.select(len(rewards), rewards)
    assert len(kept) == len(set(kept)), f"{tag}: duplicate kept indices {kept}"
    assert kept == _keep_oracle(rewards, n, "top_k", k=3), f"{tag}: order != best-first oracle"
    # every kept index stays inside its own group block, best-first within the block
    for start in range(0, len(rewards), n):
        block = [i for i in kept if start <= i < start + n]
        assert block == sorted(block, key=lambda i: rewards[i], reverse=True), (
            f"{tag}: group {start} not best-first: {block}"
        )
    _record(tag, len(kept), len(set(kept)), 0)
    # best_of_n tie -> deterministic first-max index
    sel_b = RFTSelector(num_generations=n, rft_select="best_of_n")
    assert sel_b.select(len(rewards), rewards) == [1, 4], f"{tag}: tie not stable-first"
    _record(f"{tag}.tie", 1, sel_b.select(len(rewards), rewards)[0], 0)
    # cap applies to every mode
    sel_cap = RFTSelector(num_generations=n, rft_select="top_k", rft_top_k=3, rft_max_samples_per_prompt=1)
    kept_cap = sel_cap.select(len(rewards), rewards)
    assert kept_cap == _keep_oracle(rewards, n, "top_k", k=3, cap=1), f"{tag}: cap ignored"
    _record(f"{tag}.cap", 2, len(kept_cap), 0)
    # reverse control: single point -- duplicate one kept index (simulated dedup defect) ->
    # the uniqueness assertion must go RED for the right reason.
    broken = kept + [kept[0]]
    msg = _red(lambda: _close(len(broken), len(set(broken)), 0, tag), tag)
    MEASUREMENTS[-3]["reverse_measured"] = float(len(broken))
    MEASUREMENTS[-3]["reverse_red"] = msg


# --- A6.3 shortfall behaviour ----------------------------------------------------------------------


def test_shortfall_empty_and_refusal():
    tag = "a6.shortfall"
    n = 4
    rewards = [0.1, 0.2, 0.3, 0.4] * 3
    sel = RFTSelector(num_generations=n, rft_select="threshold", rft_threshold=1e9)
    kept = sel.select(len(rewards), rewards)
    assert kept == [], f"{tag}: unreachable threshold kept {kept}"
    _record(f"{tag}.empty", 0, len(kept), 0)
    with pytest.raises(RuntimeError, match="not a multiple of num_generations"):
        sel.select(len(rewards) + 1, rewards + [0.5])
    # budget mirror: rft_kept_per_prompt must equal the selector's per-prompt keep bound
    for mode, extra, expected in (
        ("best_of_n", {}, 1),
        ("top_k", {"rft_top_k": 2}, 2),
        ("top_k", {"rft_top_k": 9}, n),
        ("threshold", {}, n),
        ("best_of_n", {"rft_max_samples_per_prompt": 1}, 1),
    ):
        rl = RLConfig(rft_select=mode, **extra)
        got = rft_kept_per_prompt(rl, n)
        assert got == expected, f"{tag}.budget.{mode}: {got} != {expected}"
        sel_m = RFTSelector(num_generations=n, rft_select=mode, **extra)
        per_group = len(sel_m.select(n, [0.5] * n))
        assert per_group == got, f"{tag}.budget.{mode}: selector keeps {per_group}, budget {got}"
        _record(f"{tag}.budget.{mode}.{extra}", expected, got, 0)
    # reverse control: single point -- threshold 1e9 -> 0.0 keeps everything, so the
    # "empty selection" assertion must go RED for the right reason.
    sel_low = RFTSelector(num_generations=n, rft_select="threshold", rft_threshold=0.0)
    kept_low = sel_low.select(len(rewards), rewards)
    msg = _red(lambda: _close(len(kept_low), 0, 0, tag), tag)
    MEASUREMENTS[-6]["reverse_measured"] = float(len(kept_low))
    MEASUREMENTS[-6]["reverse_red"] = msg


# --- A6.4 one rejection round shifts the data distribution (measured statistic) --------------------


def test_one_round_distribution_shift():
    tag = "a6.distribution_shift"
    rng = np.random.default_rng(29)
    n, groups = 4, 64
    # higher-reward completions are shorter (a realistic rejection-sampling correlation)
    rewards = rng.uniform(0.0, 1.0, size=n * groups)
    lengths = (200 - 120 * rewards + rng.normal(0, 5, size=n * groups)).tolist()
    rewards = rewards.tolist()
    sel = RFTSelector(num_generations=n, rft_select="best_of_n")
    kept = sel.select(len(rewards), rewards)
    assert len(kept) == groups
    mean_all = float(np.mean(rewards))
    mean_kept = float(np.mean([rewards[i] for i in kept]))
    len_all = float(np.mean(lengths))
    len_kept = float(np.mean([lengths[i] for i in kept]))
    # independent oracle: per-group max reward mean (numpy argmax, first-max tie rule)
    r = np.asarray(rewards).reshape(groups, n)
    oracle_mean = float(r.max(axis=1).mean())
    _close(mean_kept, oracle_mean, TOL, tag)
    assert mean_kept - mean_all > 0.1, f"{tag}: reward shift not observable"
    assert len_all - len_kept > 20.0, f"{tag}: length shift not observable"
    _record(f"{tag}.reward", oracle_mean, mean_kept, TOL)
    _record(f"{tag}.length_shift", len_all, len_kept, TOL)
    # reverse control: single point -- threshold -1e9 keeps EVERY sample -> the shift
    # statistic collapses to 0 and the "shift observable" assertion must go RED.
    sel_all = RFTSelector(num_generations=n, rft_select="threshold", rft_threshold=-1e9)
    kept_all = sel_all.select(len(rewards), rewards)
    mean_kept_all = float(np.mean([rewards[i] for i in kept_all]))

    def _shift():
        assert mean_kept_all - mean_all > 0.1, f"{tag}: reward shift not observable"

    msg = _red(_shift, tag)
    MEASUREMENTS[-2]["reverse_measured"] = mean_kept_all
    MEASUREMENTS[-2]["reverse_red"] = msg
    # restore GREEN: the best_of_n selection above already passed; re-assert it
    kept2 = sel.select(len(rewards), rewards)
    _close(float(np.mean([rewards[i] for i in kept2])), oracle_mean, TOL, tag)
