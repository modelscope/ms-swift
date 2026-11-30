# Copyright (c) ModelScope Contributors. All rights reserved.
"""A3 (gap_20261129 L2 formula layer): advantage-estimator closed forms, CPU PR-tier.

Independent oracle: hand-written numpy/python recursion and group statistics (Bessel-corrected
std written out by hand), never another path of the implementation. Tolerances fixed BEFORE
measuring: atol 1e-6 for the fp32 group/GAE math (values O(1), short reductions).

Sub-checks:
  * GRPO group mean/std closed form incl. the std=0 degenerate group and num_generations=1;
  * GAE hand-computed length-3 recursion under two (gamma, lambda) settings + terminal-scalar form;
  * needs_critic <-> GAE consistency through the real swift.dev assembly path.
Single-point reverse control per sub-check; data/config-level only, no code injection.

Product code under test (live tree):
  twinkle/src/twinkle/advantage/grpo.py      -- GRPOAdvantage._per_sequence
  twinkle/src/twinkle/advantage/_utils.py    -- nanstd (Bessel)
  twinkle/src/twinkle/advantage/gae.py       -- GAEAdvantage.token_advantages
  swift/dev/recipe/policy/assembly.py        -- needs_critic / build_advantage
  swift/dev/config/process.py                -- normalize_advantage_estimator
"""

import numpy as np
import pytest
import torch
from twinkle.advantage import GAEAdvantage, GRPOAdvantage

from swift.dev.config import RewardConfig, RLConfig
from swift.dev.recipe.policy.assembly import build_advantage, needs_critic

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


def _group_adv_oracle(rewards, num_generations, scale):
    """Hand-written closed form: per-group mean, Bessel-corrected std, +1e-8 denominator."""
    r = np.asarray(rewards, dtype=np.float32).reshape(-1, num_generations)
    mean = r.mean(axis=1, keepdims=True)
    adv = r - mean
    if scale == "group":
        var = ((r - mean) ** 2).sum(axis=1, keepdims=True) / (num_generations - 1)
        adv = adv / (np.sqrt(var) + np.float32(1e-8))
    elif scale == "batch":
        flat = np.asarray(rewards, dtype=np.float32)
        var = ((flat - flat.mean()) ** 2).sum() / (flat.size - 1)
        adv = adv / (np.sqrt(var) + np.float32(1e-8))
    return adv.reshape(-1)


# --- A3.1 GRPO group mean/std closed form -------------------------------------------------------


def test_grpo_group_closed_form():
    rewards = [1.0, 2.0, 3.0, 4.0, 0.0, 2.0, 1.0, 3.0]
    est = GRPOAdvantage()
    tag = "a3.grpo_group_closed_form"
    for scale in ("group", "batch", "none"):
        expected = _group_adv_oracle(rewards, 4, scale)
        out = est._per_sequence(torch.tensor(rewards), num_generations=4, scale=scale).numpy()
        for i, (o, e) in enumerate(zip(out, expected)):
            _close(o, e, TOL, f"{tag}.{scale}[{i}]")
        _record(f"{tag}.{scale}", expected[-1], out[-1], TOL)
    # reverse control: a population-std (ddof=0) oracle must NOT match the group product
    r = np.asarray(rewards[:4], dtype=np.float32)
    ddof0 = (r - r.mean()) / (r.std() + np.float32(1e-8))  # numpy .std() is ddof=0
    out = est._per_sequence(torch.tensor(rewards[:4]), num_generations=4, scale="group").numpy()
    msg = _red(lambda: _close(out[0], ddof0[0], TOL, tag), tag)
    MEASUREMENTS[-3]["reverse_measured"] = float(out[0])
    MEASUREMENTS[-3]["reverse_red"] = msg


# --- A3.2 GRPO std=0 degenerate group => exactly zero advantages --------------------------------


def test_grpo_degenerate_zero_std():
    est = GRPOAdvantage()
    tag = "a3.grpo_zero_std"
    out = est._per_sequence(torch.tensor([2.0, 2.0, 2.0, 2.0]), num_generations=4, scale="group")
    assert torch.equal(out, torch.zeros(4)), f"{tag} degenerate group not exactly zero: {out}"
    _record(tag, 0.0, out.abs().max().item(), TOL)
    # mixed batch: degenerate group stays zero while the neighbouring group keeps its closed form
    mixed = est._per_sequence(
        torch.tensor([2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 3.0, 4.0]), num_generations=4, scale="group"
    ).numpy()
    assert np.all(mixed[:4] == 0.0), f"{tag} degenerate half not zero: {mixed}"
    expected = _group_adv_oracle([1.0, 2.0, 3.0, 4.0], 4, "group")
    for o, e in zip(mixed[4:], expected):
        _close(o, e, TOL, tag)
    # reverse control: perturb ONE reward by +1 -> group no longer degenerate -> RED
    perturbed = est._per_sequence(torch.tensor([3.0, 2.0, 2.0, 2.0]), num_generations=4, scale="group")
    try:
        for v in perturbed:
            _close(v.item(), 0.0, TOL, tag)
    except AssertionError as exc:
        msg = str(exc)
    else:
        raise AssertionError(f"{tag}: reverse control did NOT go red")
    MEASUREMENTS[-1]["reverse_measured"] = float(perturbed[0])
    MEASUREMENTS[-1]["reverse_red"] = msg


def test_grpo_single_generation_zero():
    est = GRPOAdvantage()
    with pytest.warns(UserWarning, match="identically zero"):
        out = est._per_sequence(torch.tensor([5.0, -3.0]), num_generations=1, scale="group")
    assert torch.equal(out, torch.zeros(2))


# --- A3.3 GAE hand-computed length-3 recursion, two (gamma, lambda) settings --------------------


def _gae_hand_oracle(rewards, values, gamma, lam):
    """Textbook GAE: delta_t = r_t + gamma*V_{t+1} - V_t (V_T = 0);
    A_t = delta_t + gamma*lam*A_{t+1}; returns = A + V. Pure python floats."""
    n = len(values)
    adv = [0.0] * n
    last = 0.0
    for t in range(n - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, [a + v for a, v in zip(adv, values)]


def test_gae_hand_recursion_two_settings():
    rewards = [0.2, -0.1, 1.0]
    values = [0.1, 0.2, 0.3]
    tag = "a3.gae_hand_recursion"
    for gamma, lam in ((0.9, 0.8), (1.0, 0.5)):
        est = GAEAdvantage(gamma=gamma, gae_lambda=lam, normalize=False, kl_kind="k1")
        adv, ret = est.token_advantages([rewards], [values])
        exp_adv, exp_ret = _gae_hand_oracle(rewards, values, gamma, lam)
        for t in range(3):
            _close(adv[0][t], exp_adv[t], TOL, f"{tag}.g{gamma}.l{lam}.adv{t}")
            _close(ret[0][t], exp_ret[t], TOL, f"{tag}.g{gamma}.l{lam}.ret{t}")
        _record(f"{tag}.g{gamma}.l{lam}", exp_adv[0], adv[0][0], TOL)
    # reverse control: change ONLY lambda (0.8 -> 0.5) in the product; the (0.9, 0.8) oracle RED
    est_l05 = GAEAdvantage(gamma=0.9, gae_lambda=0.5, normalize=False, kl_kind="k1")
    adv_l05, _ = est_l05.token_advantages([rewards], [values])
    exp_adv_08, _ = _gae_hand_oracle(rewards, values, 0.9, 0.8)
    msg = _red(lambda: _close(adv_l05[0][0], exp_adv_08[0], TOL, tag), tag)
    MEASUREMENTS[-2]["reverse_measured"] = adv_l05[0][0]
    MEASUREMENTS[-2]["reverse_red"] = msg


def test_gae_terminal_scalar_form():
    values = [0.1, 0.2, 0.3]
    est = GAEAdvantage(gamma=0.9, gae_lambda=0.8, normalize=False, kl_kind="k1")
    adv_scalar, ret_scalar = est.token_advantages([1.0], [values])
    exp_adv, exp_ret = _gae_hand_oracle([0.0, 0.0, 1.0], values, 0.9, 0.8)
    for t in range(3):
        _close(adv_scalar[0][t], exp_adv[t], TOL, "a3.gae_terminal.adv")
        _close(ret_scalar[0][t], exp_ret[t], TOL, "a3.gae_terminal.ret")
    _record("a3.gae_terminal", exp_adv[0], adv_scalar[0][0], TOL)


# --- A3.4 needs_critic <-> GAE consistency through the real assembly path -----------------------


def test_needs_critic_consistent_with_gae():
    tag = "a3.needs_critic"
    reward = RewardConfig()
    cases = [
        (RLConfig(rl_type="ppo"), True, "GAEAdvantage"),
        (RLConfig(rl_type="grpo"), False, "GRPOAdvantage"),
        (RLConfig(rl_type="dpo"), False, None),
        (RLConfig(rl_type="grpo", advantage_estimator="gae"), True, "GAEAdvantage"),
        (RLConfig(rl_type="ppo", advantage_estimator="grpo"), False, "GRPOAdvantage"),
        # Asking PPO for the off-policy metrics selects PolicyGAE with NO teacher: the estimator must
        # not read the default teacher_kl_coef as a configured teacher signal (D2).
        (RLConfig(rl_type="ppo", log_rollout_offpolicy_metrics=True), True, "PolicyGAE"),
    ]
    for rl, expected, adv_cls in cases:
        got = needs_critic(rl)
        assert got == expected, f"{tag} {rl.rl_type}/{rl.advantage_estimator}: {got} != {expected}"
        _record(f"{tag}.{rl.rl_type}.{rl.advantage_estimator}", float(expected), float(got), 0.0)
        if adv_cls is not None:
            adv = build_advantage(rl, reward, use_prm=False, has_teacher=False)
            assert type(adv).__name__ == adv_cls, (
                f"{tag} build_advantage returned {type(adv).__name__}, expected {adv_cls}"
            )
            assert isinstance(adv, GAEAdvantage) == expected, f"{tag} GAE/critic mismatch"
    # reverse control: flip ONLY advantage_estimator on the ppo config -> needs_critic RED
    rl = RLConfig(rl_type="ppo")
    assert needs_critic(rl) is True
    rl.advantage_estimator = "grpo"
    try:
        assert needs_critic(rl) is True, f"{tag} flipped estimator still claims critic"
    except AssertionError as exc:
        msg = str(exc)
    else:
        raise AssertionError(f"{tag}: reverse control did NOT go red")
    MEASUREMENTS[-5]["reverse_measured"] = 0.0
    MEASUREMENTS[-5]["reverse_red"] = msg
