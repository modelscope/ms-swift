# Copyright (c) ModelScope Contributors. All rights reserved.
"""A5 (gap_20261129 L2 formula layer): REAL degenerate groups / permutation invariance, CPU PR-tier.

Independent oracle: hand-written python/numpy closed form of the REAL soft constraint
(log(1 + sum exp(s_neg/tau)) + log(1 + sum exp(-s_pos/tau)), summed over VALID groups and
divided by the TOTAL group count) plus the standalone k3 KL token-mean. Tolerance fixed
BEFORE measuring: atol 1e-6 (fp32, O(1) scores).

Sub-checks:
  * A5.1 an all-positive / all-negative / all-zero group degenerates to EXACTLY 0.0 yet the
    loss stays a tensor with requires_grad / grad_fn (a detached constant is a defect);
    backward reaches logps with an exactly-zero gradient;
  * A5.2 mixed-group closed form incl. the degenerate-group denominator and the beta KL term;
  * A5.3 permutation of group members (and of group order) leaves the objective invariant,
    and the gradient permutes with the rows;
  * A5.4 real_tau enters the closed form (0.5 vs 0.25).

Reverse control per sub-check: single data/parameter point perturbation, the SAME assertion
shown RED for the right reason, then restored GREEN. No product source edited, no injection.

Product code under test (live tree):
  twinkle/src/twinkle/loss/grpo.py -- REALLoss._reduce_loss (lines 1177-1236)
"""

import math

import numpy as np
import torch
from twinkle.loss.grpo import REALLoss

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


def _batch(logps, old_logps, adv_rows, n_resp=3):
    """[B, 1+n_resp] labels/logps with one masked prompt position; per-row constant advantage."""
    b = logps.shape[0]
    labels = torch.full((b, 1 + n_resp), -100, dtype=torch.long)
    labels[:, 1:] = torch.arange(1, 1 + n_resp).unsqueeze(0).expand(b, n_resp)
    mask = (labels != -100).float()
    advantages = torch.tensor(adv_rows, dtype=torch.float32).unsqueeze(1) * mask
    return labels, advantages


def _real_oracle(logps, old_logps, adv_rows, tau, num_generations, beta=0.0, ref_logps=None):
    """Hand-written REAL closed form (pure python math, no torch ops)."""
    lp = logps.detach().numpy().astype(np.float64)
    olp = old_logps.detach().numpy().astype(np.float64)
    scores = (lp - olp)[:, 1:].mean(axis=1)  # response positions only
    adv = np.asarray(adv_rows, dtype=np.float64)
    n_groups = len(scores) // num_generations
    total = 0.0
    for g in range(n_groups):
        s = scores[g * num_generations : (g + 1) * num_generations]
        a = adv[g * num_generations : (g + 1) * num_generations]
        pos = s[a > 0]
        neg = s[a <= 0]
        if len(pos) == 0 or len(neg) == 0:
            continue  # degenerate group contributes 0 but stays in the denominator
        neg_loss = math.log(1.0 + sum(math.exp(float(x) / tau) for x in neg))
        pos_loss = math.log(1.0 + sum(math.exp(-float(x) / tau) for x in pos))
        total += neg_loss + pos_loss
    loss = total / n_groups
    if beta != 0.0 and ref_logps is not None:
        rlp = ref_logps.detach().numpy().astype(np.float64)
        d = rlp[:, 1:] - lp[:, 1:]
        k3 = np.exp(d) - d - 1.0
        loss += beta * float(k3.mean())
    return loss


def _call(loss_fn, logps, old_logps, adv_rows, ref_logps=None):
    labels, advantages = _batch(logps, old_logps, adv_rows)
    return loss_fn(
        {"labels": labels}, {"logps": logps}, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages
    )


# --- A5.1 degenerate groups: exactly zero, still connected to autograd --------------------------


def test_degenerate_group_zero_but_connected():
    tag = "a5.degenerate_zero_connected"
    torch.manual_seed(7)
    old_logps = torch.randn(4, 4)
    for name, adv_rows in (
        ("all_positive", [1.0, 0.5, 2.0, 0.1]),
        ("all_negative", [-1.0, -0.5, -2.0, -0.1]),
        ("all_zero", [0.0, 0.0, 0.0, 0.0]),
    ):
        logps = (old_logps + 0.3).clone().requires_grad_(True)
        loss_fn = REALLoss(real_tau=0.5, num_generations=4)
        out = _call(loss_fn, logps, old_logps, adv_rows)
        loss = out["loss"]
        assert float(loss.item()) == 0.0, f"{tag}.{name}: loss not exactly 0: {loss.item()}"
        assert loss.requires_grad, f"{tag}.{name}: loss lost requires_grad (detached constant)"
        assert loss.grad_fn is not None, f"{tag}.{name}: loss has no grad_fn (detached constant)"
        loss.backward()
        assert logps.grad is not None, f"{tag}.{name}: backward never reached logps"
        assert float(logps.grad.abs().max()) == 0.0, f"{tag}.{name}: degenerate grad not zero"
        _record(f"{tag}.{name}", 0.0, loss.item(), TOL)
    # reverse control: flip ONE advantage sign (single point) -> the group carries contrast ->
    # the "exactly zero" assertion must go RED for the right reason.
    logps_r = (old_logps + 0.3).clone().requires_grad_(True)
    out_r = _call(REALLoss(real_tau=0.5, num_generations=4), logps_r, old_logps, [1.0, 0.5, 2.0, -0.1])
    msg = _red(lambda: _close(out_r["loss"].item(), 0.0, 0.0, tag), tag)
    assert out_r["loss"].item() > 0.0
    MEASUREMENTS[-1]["reverse_measured"] = float(out_r["loss"].item())
    MEASUREMENTS[-1]["reverse_red"] = msg
    # restore GREEN: the untouched all-positive case above already passed; re-assert it
    logps_g = (old_logps + 0.3).clone().requires_grad_(True)
    out_g = _call(REALLoss(real_tau=0.5, num_generations=4), logps_g, old_logps, [1.0, 0.5, 2.0, 0.1])
    _close(out_g["loss"].item(), 0.0, 0.0, tag)


# --- A5.2 mixed-group closed form, degenerate denominator, beta KL ------------------------------


def test_real_mixed_closed_form():
    tag = "a5.real_closed_form"
    torch.manual_seed(11)
    old_logps = torch.randn(8, 4)
    logps = (old_logps + torch.randn(8, 4) * 0.4).clone().requires_grad_(True)
    # group 0 mixed; group 1 all-positive (degenerate) -> denominator stays 2
    adv_rows = [1.0, -0.5, 0.7, -1.2, 0.3, 0.9, 0.2, 0.4]
    ref_logps = old_logps - 0.1
    for beta in (0.0, 0.1):
        loss_fn = REALLoss(real_tau=0.5, num_generations=4, beta=beta)
        out = _call(loss_fn, logps, old_logps, adv_rows, ref_logps=ref_logps if beta else None)
        expected = _real_oracle(logps, old_logps, adv_rows, 0.5, 4, beta=beta, ref_logps=ref_logps if beta else None)
        _close(out["loss"].item(), expected, TOL, f"{tag}.beta{beta}")
        _record(f"{tag}.beta{beta}", expected, out["loss"].item(), TOL)
    # reverse control: single point -- product tau 0.5 -> 0.25 while the oracle stays at 0.5 -> RED
    out_bad = _call(REALLoss(real_tau=0.25, num_generations=4), logps, old_logps, adv_rows)
    exp05 = _real_oracle(logps, old_logps, adv_rows, 0.5, 4)
    msg = _red(lambda: _close(out_bad["loss"].item(), exp05, TOL, tag), tag)
    MEASUREMENTS[-1]["reverse_measured"] = float(out_bad["loss"].item())
    MEASUREMENTS[-1]["reverse_red"] = msg


# --- A5.3 group-permutation invariance -----------------------------------------------------------


def test_real_group_permutation_invariance():
    tag = "a5.real_permutation_invariance"
    torch.manual_seed(13)
    old_logps = torch.randn(8, 4)
    logps0 = old_logps + torch.randn(8, 4) * 0.4
    adv_rows = [1.0, -0.5, 0.7, -1.2, 0.3, -0.9, 0.2, -0.4]
    # permute members WITHIN each group (group order kept)
    perm = [2, 0, 3, 1, 7, 5, 4, 6]
    loss_fn = REALLoss(real_tau=0.5, num_generations=4)
    base = logps0.clone().requires_grad_(True)
    out0 = _call(loss_fn, base, old_logps, adv_rows)
    out0["loss"].backward()
    permuted = logps0[perm].clone().requires_grad_(True)
    out1 = _call(loss_fn, permuted, old_logps[perm], [adv_rows[i] for i in perm])
    out1["loss"].backward()
    _close(out1["loss"].item(), out0["loss"].item(), TOL, tag)
    # gradients permute with the rows (chain rule through the same objective)
    _close(float((permuted.grad - base.grad[perm]).abs().max()), 0.0, TOL, f"{tag}.grad")
    _record(tag, out0["loss"].item(), out1["loss"].item(), TOL)
    # also swap the two groups' ORDER (whole-group permutation)
    perm_g = [6, 4, 7, 5, 2, 0, 3, 1]
    out_g = _call(loss_fn, logps0[perm_g].clone(), old_logps[perm_g], [adv_rows[i] for i in perm_g])
    _close(out_g["loss"].item(), out0["loss"].item(), TOL, f"{tag}.group_order")
    _record(f"{tag}.group_order", out0["loss"].item(), out_g["loss"].item(), TOL)
    # reverse control: perturb ONE logps entry by +0.3 (single point) -> invariance RED
    broken = logps0.clone()
    broken[0, 1] += 0.3
    out2 = _call(loss_fn, broken, old_logps, adv_rows)
    msg = _red(lambda: _close(out2["loss"].item(), out0["loss"].item(), TOL, tag), tag)
    MEASUREMENTS[-1]["reverse_measured"] = float(out2["loss"].item())
    MEASUREMENTS[-1]["reverse_red"] = msg
    # restore GREEN: re-run the unperturbed within-group permutation
    out3 = _call(loss_fn, logps0[perm].clone(), old_logps[perm], [adv_rows[i] for i in perm])
    _close(out3["loss"].item(), out0["loss"].item(), TOL, tag)


# --- A5.4 real_tau enters the closed form ---------------------------------------------------------


def test_real_tau_closed_form_two_settings():
    tag = "a5.real_tau"
    torch.manual_seed(17)
    old_logps = torch.randn(4, 4)
    logps = (old_logps + torch.randn(4, 4) * 0.5).clone().requires_grad_(True)
    adv_rows = [1.0, -0.5, 0.7, -1.2]
    for tau in (0.5, 0.25):
        out = _call(REALLoss(real_tau=tau, num_generations=4), logps, old_logps, adv_rows)
        expected = _real_oracle(logps, old_logps, adv_rows, tau, 4)
        _close(out["loss"].item(), expected, TOL, f"{tag}.tau{tau}")
        _record(f"{tag}.tau{tau}", expected, out["loss"].item(), TOL)
    # the two temperatures must actually differ on this construction (knob is alive)
    assert abs(MEASUREMENTS[-1]["measured"] - MEASUREMENTS[-2]["measured"]) > 1e-4, (
        f"{tag}: real_tau did not change the loss"
    )
