# Copyright (c) ModelScope Contributors. All rights reserved.
"""Every expectation is an independent hand-written numpy fp32 oracle (softmax/KL/k3 from the
definitions); each sub-check carries a single-point, data-level reverse control."""

import math
import numpy as np
import pytest
import torch

from twinkle.loss import GKDLoss, OPSDLoss

TOL_ZERO = 1e-6
TOL = 1e-5

MEASUREMENTS = []


def _record(tag, expected, measured, tol, reverse_measured=None, reverse_msg=None):
    MEASUREMENTS.append({
        'tag': tag,
        'expected': float(expected),
        'measured': float(measured),
        'tol': tol,
        'reverse_measured': None if reverse_measured is None else float(reverse_measured),
        'reverse_red': reverse_msg,
    })


def _close(measured, expected, tol, tag):
    assert abs(float(measured) - float(expected)) <= tol, (
        f'{tag} measured={float(measured):.9g} expected={float(expected):.9g} tol={tol:g}')


def _red(fn, tag):
    try:
        fn()
    except AssertionError as exc:
        assert tag in str(exc), f'{tag}: red for the wrong reason: {exc}'
        return str(exc)
    raise AssertionError(f'{tag}: reverse control did NOT go red')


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


def _gkd_topk_oracle(student, teacher, labels, k, beta, temperature=1.0):
    s = _valid_rows(student.numpy(), labels)
    t = _valid_rows(teacher.numpy(), labels)
    indices = np.argsort(-t, axis=-1)[:, :k]
    teacher_lp = _log_softmax_np(t)
    teacher_lp = np.take_along_axis(teacher_lp, indices, axis=-1) / np.float32(temperature)
    s = np.take_along_axis(s, indices, axis=-1) / np.float32(temperature)
    ls, lt = _log_softmax_np(s), _log_softmax_np(teacher_lp)
    ps, pt = _softmax_np(s), _softmax_np(teacher_lp)
    if beta == 0.0:
        return float(_kl_np(pt, lt, ls).mean())
    if beta == 1.0:
        return float(_kl_np(ps, ls, lt).mean())
    m = (np.float32(beta) * pt + np.float32(1 - beta) * ps).astype(np.float32)
    lm = np.log(m)
    return float((np.float32(beta) * _kl_np(pt, lt, lm) + np.float32(1 - beta) * _kl_np(ps, ls, lm)).mean())


# --- GKD teacher == student => 0 for every beta -------------------------------------------------


def test_gkd_identical_zero_all_betas():
    student, _, labels = _case()
    tag = 'a2.gkd_identical_zero'
    for beta in (0.0, 1.0, 0.5, 0.3):
        out = GKDLoss(beta=beta)({'labels': labels}, {'logits': student}, teacher_logits=student.clone())['loss'].item()
        _close(out, 0.0, TOL_ZERO, tag)
    # reverse control: perturb ONE valid teacher token's logits by +0.5 -> loss > 0 -> RED
    teacher_bad = student.clone()
    teacher_bad[0, 2, 0] += 0.5
    bad = GKDLoss(beta=0.5)({'labels': labels}, {'logits': student}, teacher_logits=teacher_bad)['loss'].item()
    msg = _red(lambda: _close(bad, 0.0, TOL_ZERO, tag), tag)
    _record(tag, 0.0, out, TOL_ZERO, bad, msg)


# --- GKD forward / reverse KL closed form --------------------------------------------------------


def test_gkd_forward_reverse_kl_oracle():
    student, teacher, labels = _case()
    tag = 'a2.gkd_kl_oracle'
    for beta in (0.0, 1.0, 0.5, 0.3):
        expected = _gkd_oracle(student, teacher, labels, beta)
        out = GKDLoss(beta=beta)({'labels': labels}, {'logits': student}, teacher_logits=teacher)['loss'].item()
        _close(out, expected, TOL, f'{tag}.beta{beta}')
        _record(f'{tag}.beta{beta}', expected, out, TOL)
    # reverse control: beta=0 product must NOT match the REVERSE-KL oracle (directions differ)
    fwd = GKDLoss(beta=0.0)({'labels': labels}, {'logits': student}, teacher_logits=teacher)['loss'].item()
    rev_oracle = _gkd_oracle(student, teacher, labels, 1.0)
    msg = _red(lambda: _close(fwd, rev_oracle, TOL, tag), tag)
    MEASUREMENTS[-1]['reverse_measured'] = fwd
    MEASUREMENTS[-1]['reverse_red'] = msg


# --- GKD temperature scaling: softmax(logits/T), no extra T^2 rescale ----------------------------


def test_gkd_temperature_scaling():
    student, teacher, labels = _case()
    tag = 'a2.gkd_temperature'
    for beta in (0.0, 1.0, 0.5):
        expected_t2 = _gkd_oracle(student, teacher, labels, beta, temperature=2.0)
        out_t2 = GKDLoss(
            beta=beta, temperature=2.0)({
                'labels': labels
            }, {
                'logits': student
            }, teacher_logits=teacher)['loss'].item()
        _close(out_t2, expected_t2, TOL, f'{tag}.beta{beta}')
        _record(f'{tag}.beta{beta}', expected_t2, out_t2, TOL)
    # reverse control: T=1 oracle vs the T=2 product (single point: the temperature) -> RED
    expected_t1 = _gkd_oracle(student, teacher, labels, 0.0, temperature=1.0)
    out_t2 = GKDLoss(
        beta=0.0, temperature=2.0)({
            'labels': labels
        }, {
            'logits': student
        }, teacher_logits=teacher)['loss'].item()
    msg = _red(lambda: _close(out_t2, expected_t1, TOL, tag), tag)
    MEASUREMENTS[-1]['reverse_measured'] = out_t2
    MEASUREMENTS[-1]['reverse_red'] = msg


def test_gkd_response_framed_full_vocab_matches_tensor_and_numpy_oracle():
    student, teacher, labels = _case()
    mask = labels != -100
    rows = [teacher[index][mask[index]] for index in range(teacher.shape[0])]
    for beta in (0.0, 0.5, 1.0):
        expected = _gkd_oracle(student, teacher, labels, beta, temperature=2.0)
        listed = GKDLoss(
            beta=beta, temperature=2.0)({
                'labels': labels
            }, {
                'logits': student
            }, teacher_logits=rows)['loss'].item()
        dense = GKDLoss(
            beta=beta, temperature=2.0)({
                'labels': labels
            }, {
                'logits': student
            }, teacher_logits=teacher)['loss'].item()
        _close(listed, expected, TOL, f'a2.gkd_response_full.beta{beta}')
        _close(listed, dense, TOL, f'a2.gkd_response_dense_parity.beta{beta}')
        _record(f'a2.gkd_response_full.beta{beta}', expected, listed, TOL)
    short = [row[:-1] for row in rows]
    with pytest.raises(ValueError, match='do not cover exactly'):
        GKDLoss()({'labels': labels}, {'logits': student}, teacher_logits=short)


def test_gkd_response_frame_excludes_demonstration_tokens():
    student, teacher, labels = _case(batch=1, seq=5)
    completion = torch.tensor([[0, 0, 1, 1, 0]])
    response = (labels != -100) & (completion != 0)
    effective_labels = labels.masked_fill(completion == 0, -100)
    rows = [teacher[index][response[index]] for index in range(teacher.shape[0])]
    expected = _gkd_oracle(student, teacher, effective_labels, beta=0.5, temperature=2.0)
    measured = GKDLoss(
        beta=0.5, temperature=2.0)({
            'labels': labels,
            'completion_mask': completion
        }, {
            'logits': student
        },
                                   teacher_logits=rows)['loss'].item()
    _close(measured, expected, TOL, 'a2.gkd_response_demonstration_mask')

    values, indices = torch.log_softmax(teacher, dim=-1).topk(3, dim=-1)
    topk_rows = [values[index][response[index]] for index in range(values.shape[0])]
    index_rows = [indices[index][response[index]] for index in range(indices.shape[0])]
    expected_topk = _gkd_topk_oracle(student, teacher, effective_labels, 3, beta=0.5, temperature=2.0)
    measured_topk = GKDLoss(
        beta=0.5, temperature=2.0)({
            'labels': labels,
            'completion_mask': completion
        }, {
            'logits': student
        },
                                   teacher_topk_logprobs=topk_rows,
                                   teacher_topk_indices=index_rows)['loss'].item()
    _close(measured_topk, expected_topk, TOL, 'a2.gkd_response_topk_demonstration_mask')


def test_gkd_response_framed_topk_matches_numpy_oracle():
    student, teacher, labels = _case()
    k = 3
    teacher_lp = torch.log_softmax(teacher, dim=-1)
    values, indices = teacher_lp.topk(k, dim=-1)
    mask = labels != -100
    rows = [values[index][mask[index]] for index in range(values.shape[0])]
    index_rows = [indices[index][mask[index]] for index in range(indices.shape[0])]
    for beta in (0.0, 0.5, 1.0):
        expected = _gkd_topk_oracle(student, teacher, labels, k, beta, temperature=2.0)
        listed = GKDLoss(
            beta=beta, temperature=2.0)({
                'labels': labels
            }, {
                'logits': student
            },
                                        teacher_topk_logprobs=rows,
                                        teacher_topk_indices=index_rows)['loss'].item()
        _close(listed, expected, TOL, f'a2.gkd_response_topk.beta{beta}')
        _record(f'a2.gkd_response_topk.beta{beta}', expected, listed, TOL)
    short = [row[:-1] for row in rows]
    short_indices = [row[:-1] for row in index_rows]
    with pytest.raises(ValueError, match='do not cover exactly'):
        GKDLoss()({
            'labels': labels
        }, {
            'logits': student
        },
                  teacher_topk_logprobs=short,
                  teacher_topk_indices=short_indices)


@pytest.mark.parametrize('student_width,teacher_width', [(6, 8), (8, 6)])
def test_gkd_vocab_width_mismatch_copies_the_wider_tail_like_v4(student_width, teacher_width):
    student, teacher, labels = _case(vocab=8)
    student = student[..., :student_width]
    teacher = teacher[..., :teacher_width]
    width = max(student_width, teacher_width)
    expanded_student = torch.zeros((*student.shape[:2], width))
    expanded_teacher = torch.zeros((*teacher.shape[:2], width))
    expanded_student[..., :student_width] = student
    expanded_teacher[..., :teacher_width] = teacher
    if student_width < teacher_width:
        expanded_student[..., student_width:] = teacher[..., student_width:]
    else:
        expanded_teacher[..., teacher_width:] = student[..., teacher_width:]
    expected = _gkd_oracle(expanded_student, expanded_teacher, labels, beta=0.5, temperature=2.0)
    measured = GKDLoss(
        beta=0.5, temperature=2.0)({
            'labels': labels
        }, {
            'logits': student
        }, teacher_logits=teacher)['loss'].item()
    _close(measured, expected, TOL, f'a2.gkd_vocab_{student_width}_{teacher_width}')
    mask = labels != -100
    rows = [teacher[index][mask[index]] for index in range(teacher.shape[0])]
    listed = GKDLoss(
        beta=0.5, temperature=2.0)({
            'labels': labels
        }, {
            'logits': student
        }, teacher_logits=rows)['loss'].item()
    _close(listed, expected, TOL, f'a2.gkd_response_vocab_{student_width}_{teacher_width}')


# --- OPSD teacher == student => 0; gradient pulls student toward teacher -------------------------


def test_opsd_identical_zero_and_grad_direction():
    student, _, labels = _case()
    lp = torch.log_softmax(student, dim=-1)
    pol = lp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (labels != -100)
    mask = labels != -100
    teacher_rows = [[float(v) for v in pol[i][mask[i]]] for i in range(pol.shape[0])]
    tag = 'a2.opsd_identical_zero'
    out = OPSDLoss()({'labels': labels}, {'logps': pol}, teacher_logps=teacher_rows)['loss'].item()
    _close(out, 0.0, TOL_ZERO, tag)
    # reverse control: shift ONE teacher channel token by +0.3 -> loss > 0 -> RED
    teacher_bad = [row[:] for row in teacher_rows]
    teacher_bad[0][0] += 0.3
    bad = OPSDLoss()({'labels': labels}, {'logps': pol}, teacher_logps=teacher_bad)['loss'].item()
    msg = _red(lambda: _close(bad, 0.0, TOL_ZERO, tag), tag)
    _record(tag, 0.0, out, TOL_ZERO, bad, msg)

    # gradient direction: d(exp(r)-r-1)/d(student_logp) = 1 - exp(r), r = teacher - student.
    tag_g = 'a2.opsd_grad_direction'
    for teacher_lp, sign in ((-0.7, -1.0), (-1.9, 1.0)):
        s = torch.tensor([[-1.2]], requires_grad=True)
        loss = OPSDLoss()({
            'labels': torch.zeros(1, 1, dtype=torch.long)
        }, {
            'logps': s
        },
                          teacher_logps=torch.tensor([[teacher_lp]]))['loss']
        loss.backward()
        expected_grad = 1.0 - math.exp(teacher_lp - (-1.2))
        _close(s.grad.item(), expected_grad, TOL, tag_g)
        assert s.grad.item() * sign > 0, f'{tag_g} wrong pull direction'
        _record(tag_g, expected_grad, s.grad.item(), TOL)


# --- OPSD k3 == true-KL sample estimate under on-policy sampling (5-sigma band) ------------------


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
    tag = 'a2.opsd_k3_onpolicy'

    def sampled_mean(sample_probs):
        idx = torch.multinomial(torch.tensor(sample_probs), n, replacement=True)
        student_lp = torch.tensor(ls)[idx].view(1, n)
        teacher_lp = torch.tensor(lt)[idx].view(1, n)
        labels = torch.zeros(1, n, dtype=torch.long)
        return OPSDLoss()({'labels': labels}, {'logps': student_lp}, teacher_logps=teacher_lp)['loss'].item()

    on_policy = sampled_mean(ps)  # tokens drawn from the STUDENT distribution
    _close(on_policy, kl_true, band, tag)
    # reverse control: draw the tokens from the TEACHER instead (off-policy, single point) ->
    # k3 then estimates a chi-square-tilted quantity, outside the declared band -> RED
    off_policy = sampled_mean(pt)
    msg = _red(lambda: _close(off_policy, kl_true, band, tag), tag)
    _record(tag, kl_true, on_policy, band, off_policy, msg)
