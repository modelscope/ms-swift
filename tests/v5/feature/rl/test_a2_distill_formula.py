# Copyright (c) ModelScope Contributors. All rights reserved.
"""A2 (gap_20261129 L2 formula layer): GKD/OPSD/MOPD closed-form oracles, CPU PR-tier.

Independent oracle: plain numpy fp32 softmax/KL/k3 math written from the definitions, never
another path of the implementation under test. Tolerances fixed BEFORE measuring:
  * identical-distribution zero: atol 1e-6
  * KL / mixture closed forms on O(0.1-1) losses: atol 1e-5
  * OPSD k3 on-policy sampling band: 5 * sqrt(Var_k3 / N) + 1e-6, with Var_k3 the CLOSED-FORM
    variance of the k3 estimator under the student distribution (declared before running).
Single-point reverse control per sub-check; data-level only, no code injection.

Product code under test (live tree):
  twinkle/src/twinkle/loss/gkd.py  -- GKDLoss (chunked beta-JSD, forward/reverse KL, temperature)
  twinkle/src/twinkle/loss/opsd.py -- OPSDLoss (sampled-token k3 surrogate)
  twinkle/src/twinkle/loss/mopd.py -- MOPDLoss (weighted probability mixture + weight normalization)
"""

import math

import numpy as np
import pytest
import torch
from twinkle.loss import GKDLoss, MOPDLoss, OPSDLoss

TOL_ZERO = 1e-6
TOL = 1e-5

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


# --- independent fp32 numpy oracle primitives --------------------------------------------------


def _softmax_np(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def _log_softmax_np(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return ((x - m) - np.log(e.sum(axis=-1, keepdims=True))).astype(np.float32)


def _kl_np(p, log_p, log_q):
    """KL(P||Q) per row: sum_v p_v (log p_v - log q_v)."""
    return (p * (log_p - log_q)).sum(axis=-1)


def _case(batch=2, seq=5, vocab=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    student = torch.randn(batch, seq, vocab, generator=g, dtype=torch.float32)
    teacher = torch.randn(batch, seq, vocab, generator=torch.Generator().manual_seed(seed + 11), dtype=torch.float32)
    labels = torch.full((batch, seq), -100, dtype=torch.long)
    labels[:, 2:] = torch.randint(0, vocab, (batch, seq - 2), generator=g)
    return student, teacher, labels


def _valid_rows(x, labels):
    return x[labels.numpy() != -100]


def _gkd_oracle(student, teacher, labels, beta, temperature=1.0):
    """Mean over valid tokens of beta*KL(T||M) + (1-beta)*KL(S||M), M = beta*T + (1-beta)*S;
    beta=0 -> KL(T||S); beta=1 -> KL(S||T). All fp32 numpy, distributions at logits/temperature."""
    s = _valid_rows(student.numpy(), labels) / np.float32(temperature)
    t = _valid_rows(teacher.numpy(), labels) / np.float32(temperature)
    ls, lt = _log_softmax_np(s), _log_softmax_np(t)
    ps, pt = _softmax_np(s), _softmax_np(t)
    if beta == 0.0:
        return float(_kl_np(pt, lt, ls).mean())
    if beta == 1.0:
        return float(_kl_np(ps, ls, lt).mean())
    m = (np.float32(beta) * pt + np.float32(1 - beta) * ps).astype(np.float32)
    lm = np.log(m)
    return float((np.float32(beta) * _kl_np(pt, lt, lm) + np.float32(1 - beta) * _kl_np(ps, ls, lm)).mean())


# --- A2.1 GKD teacher == student => 0 for every beta -------------------------------------------


def test_gkd_identical_zero_all_betas():
    student, _, labels = _case()
    tag = "a2.gkd_identical_zero"
    for beta in (0.0, 1.0, 0.5, 0.3):
        out = GKDLoss(beta=beta)({"labels": labels}, {"logits": student}, teacher_logits=student.clone())["loss"].item()
        _close(out, 0.0, TOL_ZERO, tag)
    # reverse control: perturb ONE valid teacher token's logits by +0.5 -> loss > 0 -> RED
    teacher_bad = student.clone()
    teacher_bad[0, 2, 0] += 0.5
    bad = GKDLoss(beta=0.5)({"labels": labels}, {"logits": student}, teacher_logits=teacher_bad)["loss"].item()
    msg = _red(lambda: _close(bad, 0.0, TOL_ZERO, tag), tag)
    _record(tag, 0.0, out, TOL_ZERO, bad, msg)


# --- A2.2 GKD forward / reverse KL closed form --------------------------------------------------


def test_gkd_forward_reverse_kl_oracle():
    student, teacher, labels = _case()
    tag = "a2.gkd_kl_oracle"
    for beta in (0.0, 1.0, 0.5, 0.3):
        expected = _gkd_oracle(student, teacher, labels, beta)
        out = GKDLoss(beta=beta)({"labels": labels}, {"logits": student}, teacher_logits=teacher)["loss"].item()
        _close(out, expected, TOL, f"{tag}.beta{beta}")
        _record(f"{tag}.beta{beta}", expected, out, TOL)
    # reverse control: beta=0 product must NOT match the REVERSE-KL oracle (directions differ)
    fwd = GKDLoss(beta=0.0)({"labels": labels}, {"logits": student}, teacher_logits=teacher)["loss"].item()
    rev_oracle = _gkd_oracle(student, teacher, labels, 1.0)
    msg = _red(lambda: _close(fwd, rev_oracle, TOL, tag), tag)
    MEASUREMENTS[-1]["reverse_measured"] = fwd
    MEASUREMENTS[-1]["reverse_red"] = msg


# --- A2.3 GKD temperature scaling: softmax(logits/T), no extra T^2 rescale ----------------------


def test_gkd_temperature_scaling():
    student, teacher, labels = _case()
    tag = "a2.gkd_temperature"
    for beta in (0.0, 1.0, 0.5):
        expected_t2 = _gkd_oracle(student, teacher, labels, beta, temperature=2.0)
        out_t2 = GKDLoss(beta=beta, temperature=2.0)({"labels": labels}, {"logits": student}, teacher_logits=teacher)[
            "loss"
        ].item()
        _close(out_t2, expected_t2, TOL, f"{tag}.beta{beta}")
        _record(f"{tag}.beta{beta}", expected_t2, out_t2, TOL)
    # reverse control: T=1 oracle vs the T=2 product (single point: the temperature) -> RED
    expected_t1 = _gkd_oracle(student, teacher, labels, 0.0, temperature=1.0)
    out_t2 = GKDLoss(beta=0.0, temperature=2.0)({"labels": labels}, {"logits": student}, teacher_logits=teacher)[
        "loss"
    ].item()
    msg = _red(lambda: _close(out_t2, expected_t1, TOL, tag), tag)
    MEASUREMENTS[-1]["reverse_measured"] = out_t2
    MEASUREMENTS[-1]["reverse_red"] = msg


# --- A2.4 OPSD teacher == student => 0; gradient pulls student toward teacher -------------------


def test_opsd_identical_zero_and_grad_direction():
    student, _, labels = _case()
    lp = torch.log_softmax(student, dim=-1)
    pol = lp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (labels != -100)
    mask = labels != -100
    teacher_rows = [[float(v) for v in pol[i][mask[i]]] for i in range(pol.shape[0])]
    tag = "a2.opsd_identical_zero"
    out = OPSDLoss()({"labels": labels}, {"logps": pol}, teacher_logps=teacher_rows)["loss"].item()
    _close(out, 0.0, TOL_ZERO, tag)
    # reverse control: shift ONE teacher channel token by +0.3 -> loss > 0 -> RED
    teacher_bad = [row[:] for row in teacher_rows]
    teacher_bad[0][0] += 0.3
    bad = OPSDLoss()({"labels": labels}, {"logps": pol}, teacher_logps=teacher_bad)["loss"].item()
    msg = _red(lambda: _close(bad, 0.0, TOL_ZERO, tag), tag)
    _record(tag, 0.0, out, TOL_ZERO, bad, msg)

    # gradient direction: d(exp(r)-r-1)/d(student_logp) = 1 - exp(r), r = teacher - student.
    tag_g = "a2.opsd_grad_direction"
    for teacher_lp, sign in ((-0.7, -1.0), (-1.9, 1.0)):
        s = torch.tensor([[-1.2]], requires_grad=True)
        loss = OPSDLoss()(
            {"labels": torch.zeros(1, 1, dtype=torch.long)}, {"logps": s}, teacher_logps=torch.tensor([[teacher_lp]])
        )["loss"]
        loss.backward()
        expected_grad = 1.0 - math.exp(teacher_lp - (-1.2))
        _close(s.grad.item(), expected_grad, TOL, tag_g)
        assert s.grad.item() * sign > 0, f"{tag_g} wrong pull direction"
        _record(tag_g, expected_grad, s.grad.item(), TOL)


# --- A2.5 OPSD k3 == true-KL sample estimate under on-policy sampling (5-sigma band) ------------


def test_opsd_k3_onpolicy_band():
    torch.manual_seed(0)
    s_logits = np.array([0.5, 1.0, -0.5, 0.2], dtype=np.float32)
    t_logits = np.array([1.2, -0.3, 0.4, 0.0], dtype=np.float32)
    ps, pt = _softmax_np(s_logits), _softmax_np(t_logits)
    ls, lt = _log_softmax_np(s_logits), _log_softmax_np(t_logits)
    # closed-form truth and estimator variance (float64 statistics for the band only)
    kl_true = float(_kl_np(ps, ls, lt))
    k3_per_token = np.exp((lt - ls).astype(np.float64)) - (lt - ls).astype(np.float64) - 1.0
    var_k3 = float((ps.astype(np.float64) * k3_per_token**2).sum() - kl_true**2)
    n = 200_000
    band = 5.0 * math.sqrt(var_k3 / n) + 1e-6
    tag = "a2.opsd_k3_onpolicy"

    def sampled_mean(sample_probs):
        idx = torch.multinomial(torch.tensor(sample_probs), n, replacement=True)
        student_lp = torch.tensor(ls)[idx].view(1, n)
        teacher_lp = torch.tensor(lt)[idx].view(1, n)
        labels = torch.zeros(1, n, dtype=torch.long)
        return OPSDLoss()({"labels": labels}, {"logps": student_lp}, teacher_logps=teacher_lp)["loss"].item()

    on_policy = sampled_mean(ps)  # tokens drawn from the STUDENT distribution
    _close(on_policy, kl_true, band, tag)
    # reverse control: draw the tokens from the TEACHER instead (off-policy, single point) ->
    # k3 then estimates a chi-square-tilted quantity, outside the declared band -> RED
    off_policy = sampled_mean(pt)
    msg = _red(lambda: _close(off_policy, kl_true, band, tag), tag)
    _record(tag, kl_true, on_policy, band, off_policy, msg)


# --- A2.6 MOPD weight normalization + weighted probability mixture closed form ------------------


def _mopd_case():
    student, _, labels = _case(batch=2, seq=4)
    labels[:, :1] = -100
    labels[:, 1:] = torch.randint(0, 8, (2, 3), generator=torch.Generator().manual_seed(1))
    lp = torch.log_softmax(student, dim=-1)
    pol = lp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (labels != -100)
    lp_np = _log_softmax_np(student.numpy())
    lab = labels.numpy()
    s_tok = np.array(
        [[lp_np[i, j, lab[i, j]] for j in range(lab.shape[1]) if lab[i, j] != -100] for i in range(2)], dtype=np.float32
    )
    # two disagreeing teachers, response-only per-sample channels
    t1 = [[-0.9, -1.4, -0.7], [-1.1, -0.8, -1.6]]
    t2 = [[-2.4, -0.6, -2.2], [-0.5, -2.3, -0.9]]
    return student, labels, pol, s_tok, t1, t2


def _mopd_oracle(s_tok, channels, weights):
    w = np.asarray(weights, dtype=np.float32)
    w = w / w.sum()
    t = np.asarray(channels, dtype=np.float32)  # [K, B, n]
    mix = np.log((w[:, None, None] * np.exp(t)).sum(axis=0))
    r = (mix - s_tok).astype(np.float32)
    return float((np.exp(r) - r - np.float32(1.0)).mean())


def test_mopd_weight_normalization_and_mixture():
    _, labels, pol, s_tok, t1, t2 = _mopd_case()
    tag = "a2.mopd_mixture"
    channels = [t1, t2]
    # unnormalized [2, 6] == normalized [0.25, 0.75] == closed-form mixture log(w1 p1 + w2 p2)
    expected = _mopd_oracle(s_tok, channels, [0.25, 0.75])
    out_26 = MOPDLoss()({"labels": labels}, {"logps": pol}, teacher_logps=channels, teacher_weights=[2.0, 6.0])[
        "loss"
    ].item()
    out_norm = MOPDLoss()({"labels": labels}, {"logps": pol}, teacher_logps=channels, teacher_weights=[0.25, 0.75])[
        "loss"
    ].item()
    _close(out_26, expected, TOL, tag)
    _close(out_norm, expected, TOL, tag)
    _record(tag, expected, out_26, TOL)
    # None -> uniform 1/K
    tag_u = "a2.mopd_uniform"
    expected_u = _mopd_oracle(s_tok, channels, [0.5, 0.5])
    out_u = MOPDLoss()({"labels": labels}, {"logps": pol}, teacher_logps=channels)["loss"].item()
    _close(out_u, expected_u, TOL, tag_u)
    _record(tag_u, expected_u, out_u, TOL)
    # K=1, w=[1] degenerates to the single-teacher closed form (log(1*p) = log p)
    tag_k1 = "a2.mopd_k1_degenerate"
    expected_k1 = _mopd_oracle(s_tok, [t1], [1.0])
    out_k1 = MOPDLoss()({"labels": labels}, {"logps": pol}, teacher_logps=[t1], teacher_weights=[1.0])["loss"].item()
    _close(out_k1, expected_k1, TOL, tag_k1)
    _record(tag_k1, expected_k1, out_k1, TOL)
    # reverse control: the GEOMETRIC mean (sum_k w_k log p_k) must NOT match the mixture product
    w = np.array([0.25, 0.75], dtype=np.float32)
    t = np.asarray(channels, dtype=np.float32)
    geo = (w[:, None, None] * t).sum(axis=0)
    r = (geo - s_tok).astype(np.float32)
    geo_oracle = float((np.exp(r) - r - np.float32(1.0)).mean())
    msg = _red(lambda: _close(out_26, geo_oracle, TOL, tag), tag)
    MEASUREMENTS[-3]["reverse_measured"] = out_26
    MEASUREMENTS[-3]["reverse_red"] = msg


def test_mopd_weight_validation():
    _, labels, pol, _, t1, t2 = _mopd_case()
    channels = [t1, t2]
    for weights in ([-1.0, 2.0], [0.0, 0.0], [1.0]):
        with pytest.raises(ValueError):
            MOPDLoss()({"labels": labels}, {"logps": pol}, teacher_logps=channels, teacher_weights=weights)
