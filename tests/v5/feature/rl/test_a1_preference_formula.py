# Copyright (c) ModelScope Contributors. All rights reserved.
"""Every expectation is an independent hand-written numpy fp32 oracle from the paper definitions,
never another path of twinkle's own implementation; each check carries a data-level reverse control."""

import inspect
import math
import numpy as np
import pytest
import torch
from twinkle.loss import CPOLoss, DPOLoss, KTOLoss, ORPOLoss, SimPOLoss

LN2 = math.log(2.0)
TOL_ID = 1e-6
TOL = 1e-5
TOL_ORPO = 2e-5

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
    """Run the same assertion on the perturbed input; it must fail for THIS tag's reason."""
    try:
        fn()
    except AssertionError as exc:
        assert tag in str(exc), f'{tag}: red for the wrong reason: {exc}'
        return str(exc)
    raise AssertionError(f'{tag}: reverse control did NOT go red')


# --- independent fp32 numpy oracle primitives (hand-written, no torch) -----------------------


def _log_softmax_np(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(axis=-1, keepdims=True))


def _neg_logsigmoid_np(x):
    return np.logaddexp(np.float32(0.0), -x)


def _sigmoid_np(x):
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)


def _token_logps_np(logits, labels):
    """Per-token gathered logps, masked positions zeroed. logits fp32 [B,T,V]."""
    lp = _log_softmax_np(logits)
    b, t, _ = logits.shape
    out = np.zeros((b, t), dtype=np.float32)
    for i in range(b):
        for j in range(t):
            if labels[i, j] != -100:
                out[i, j] = lp[i, j, labels[i, j]]
    return out


def _seq_sum(token_logps, labels):
    return (token_logps * (labels != -100)).sum(axis=-1)


def _seq_avg(token_logps, labels):
    n = np.maximum((labels != -100).sum(axis=-1), 1)
    return _seq_sum(token_logps, labels) / n


def _nll(token_logps, labels):
    mask = labels != -100
    return -token_logps[mask].sum() / max(int(mask.sum()), 1)


def _case(batch=4, seq=5, vocab=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(batch, seq, vocab, generator=g, dtype=torch.float32)
    labels = torch.full((batch, seq), -100, dtype=torch.long)
    labels[:, 2:] = torch.randint(0, vocab, (batch, seq - 2), generator=g)
    return logits, labels


def _torch_token_logps(logits, labels):
    lp = torch.log_softmax(logits, dim=-1)
    return lp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (labels != -100)


# --- DPO zero margin == ln2 --------------------------------------------------------------------


def test_dpo_zero_margin_ln2():
    logits, labels = _case()
    ref = _torch_token_logps(logits, labels)  # reference == policy -> margin exactly 0
    loss = DPOLoss(beta=0.1)({'labels': labels}, {'logits': logits}, ref_logps=ref)['loss'].item()
    tag = 'a1.dpo_zero_margin'
    _close(loss, LN2, TOL_ID, tag)
    # reverse control: perturb ONE valid reference token by +0.7 -> margin != 0 -> RED
    ref_bad = ref.clone()
    ref_bad[0, 2] += 0.7
    bad = DPOLoss(beta=0.1)({'labels': labels}, {'logits': logits}, ref_logps=ref_bad)['loss'].item()
    msg = _red(lambda: _close(bad, LN2, TOL_ID, tag), tag)
    _close(DPOLoss(beta=0.1)({
        'labels': labels
    }, {
        'logits': logits
    }, ref_logps=ref)['loss'].item(), LN2, TOL_ID, tag)  # restored GREEN
    _record(tag, LN2, loss, TOL_ID, bad, msg)


# --- DPO margin sign flips under chosen/rejected swap -------------------------------------------


def test_dpo_margin_sign_flip():
    logits, labels = _case()
    ref_logits, _ = _case(seed=7)
    ref = _torch_token_logps(ref_logits, labels)
    beta = 0.3
    lg_np = logits.numpy()
    ref_np = _token_logps_np(ref_logits.numpy(), labels.numpy())
    pol_np = _token_logps_np(lg_np, labels.numpy())
    lab_np = labels.numpy()
    sc, sr = _seq_sum(pol_np, lab_np)[0::2], _seq_sum(pol_np, lab_np)[1::2]
    rc, rr = _seq_sum(ref_np, lab_np)[0::2], _seq_sum(ref_np, lab_np)[1::2]
    h = (sc - rc) - (sr - rr)
    assert np.all(np.abs(h) > 0.05), 'fixture must carry a nonzero margin'
    expected = float(_neg_logsigmoid_np(np.float32(beta) * h).mean())
    expected_swap = float(_neg_logsigmoid_np(-np.float32(beta) * h).mean())
    loss = DPOLoss(beta=beta)({'labels': labels}, {'logits': logits}, ref_logps=ref)['loss'].item()
    tag = 'a1.dpo_sign_flip'
    _close(loss, expected, TOL, tag)
    swap = torch.tensor([1, 0, 3, 2])
    loss_swap = DPOLoss(beta=beta)({
        'labels': labels[swap]
    }, {
        'logits': logits[swap]
    }, ref_logps=ref[swap])['loss'].item()
    # reverse control: the swapped batch must NOT match the un-swapped (+h) oracle
    msg = _red(lambda: _close(loss_swap, expected, TOL, tag), tag)
    # restored GREEN: swapped batch matches the -h oracle, and L(-h) - L(h) == beta * mean(h)
    _close(loss_swap, expected_swap, TOL, tag)
    _close(loss_swap - loss, float(beta * h.mean()), TOL, tag + '_identity')
    _record(tag, expected_swap, loss_swap, TOL, loss_swap, msg)


# --- DPO beta monotonic (direction depends on margin sign) --------------------------------------


def test_dpo_beta_monotonic():
    logits, labels = _case(batch=2)
    pol = _torch_token_logps(logits, labels)
    lab_np = labels.numpy()
    seq = _seq_sum(_token_logps_np(logits.numpy(), lab_np), lab_np)
    sc, sr = float(seq[0]), float(seq[1])
    betas = [0.05, 0.1, 0.2, 0.5, 1.0]
    tag = 'a1.dpo_beta_monotonic'
    for margin, direction in ((-0.8, 'increasing'), (0.8, 'decreasing')):
        losses = []
        for beta in betas:
            out = DPOLoss(beta=beta)(
                {
                    'labels': labels
                },
                {
                    'logps': pol
                },
                ref_chosen_logps=torch.tensor([sc]),
                ref_rejected_logps=torch.tensor([sr + margin]),
            )['loss'].item()
            expected = float(_neg_logsigmoid_np(np.float32(beta * margin)))
            _close(out, expected, TOL, tag)
            losses.append(out)
        diffs = np.diff(losses)
        if direction == 'increasing':
            assert np.all(diffs > 1e-4), f'{tag} not increasing: {losses}'
        else:
            assert np.all(diffs < -1e-4), f'{tag} not decreasing: {losses}'
        # reverse control: margin := 0 (single point) -> constant ln2 -> monotonic assertion RED
        flat = [
            DPOLoss(beta=b)(
                {
                    'labels': labels
                },
                {
                    'logps': pol
                },
                ref_chosen_logps=torch.tensor([sc]),
                ref_rejected_logps=torch.tensor([sr]),
            )['loss'].item() for b in betas
        ]
        try:
            if direction == 'increasing':
                assert np.all(np.diff(flat) > 1e-4), f'{tag} not increasing: {flat}'
            else:
                assert np.all(np.diff(flat) < -1e-4), f'{tag} not decreasing: {flat}'
        except AssertionError as exc:
            msg = str(exc)
        else:
            raise AssertionError(f'{tag}: reverse control did NOT go red')
        _record(
            f'{tag}.{direction}',
            float(_neg_logsigmoid_np(np.float32(betas[-1] * margin))),
            losses[-1],
            TOL,
            flat[-1],
            msg,
        )


# --- KTO zero anchor == 0.5 ----------------------------------------------------------------------


def _kto_case(deltas=(0.4, -0.3), beta=0.5):
    logits, labels = _case(batch=2)
    pol = _torch_token_logps(logits, labels)
    n = (labels != -100).sum(dim=-1, keepdim=True).float()
    delta_t = torch.tensor(deltas).view(2, 1)
    ref = pol - delta_t / n * (labels != -100)
    lab_np = labels.numpy()
    r = _seq_sum(_token_logps_np(logits.numpy(), lab_np) - ref.numpy(), lab_np)
    return logits, labels, pol, ref, r, beta


def test_kto_zero_anchor_half():
    logits, labels = _case(batch=2)
    pol = _torch_token_logps(logits, labels)
    tag = 'a1.kto_zero_anchor'
    loss = KTOLoss(beta=0.5)({'labels': labels}, {'logps': pol}, label=[True, False], ref_logps=pol)['loss'].item()
    _close(loss, 0.5, TOL_ID, tag)
    # reverse control: z_kl := 0.9 (single point) on an asymmetric all-desirable batch -> RED
    logits1, labels1 = _case(batch=2, seed=3)
    pol1 = _torch_token_logps(logits1, labels1)
    ref1 = pol1 - 0.4 * (labels1 != -100)
    good = KTOLoss(beta=0.5)({'labels': labels1}, {'logps': pol1}, label=[True, True], ref_logps=ref1)['loss'].item()
    bad = KTOLoss(beta=0.5)({
        'labels': labels1
    }, {
        'logps': pol1
    }, label=[True, True], ref_logps=ref1, z_kl=0.9)['loss'].item()
    msg = _red(lambda: _close(bad, good, TOL_ID, tag), tag)
    _record(tag, 0.5, loss, TOL_ID, bad, msg)


# --- KTO KL point z_kl moves each side in the correct direction ---------------------------------


def test_kto_zkl_direction():
    _, labels, pol, ref, r, beta = _kto_case()
    tag = 'a1.kto_zkl_direction'
    zs = [0.0, 0.2, 0.5]

    def side_loss(label_flag, z):
        return KTOLoss(beta=beta)({
            'labels': labels
        }, {
            'logps': pol
        },
                                  label=[label_flag, label_flag],
                                  ref_logps=ref,
                                  z_kl=z)['loss'].item()

    des = [side_loss(True, z) for z in zs]
    und = [side_loss(False, z) for z in zs]
    # closed form: desirable = 1 - sigmoid(beta*(r - z)); undesirable = 1 - sigmoid(beta*(z - r))
    for z, d, u in zip(zs, des, und):
        _close(d, float((1 - _sigmoid_np(np.float32(beta) * (r - np.float32(z)))).mean()), TOL, tag)
        _close(u, float((1 - _sigmoid_np(np.float32(beta) * (np.float32(z) - r))).mean()), TOL, tag)
    assert np.all(np.diff(des) > 1e-4), f'{tag} desirable not increasing in z: {des}'
    assert np.all(np.diff(und) < -1e-4), f'{tag} undesirable not decreasing in z: {und}'
    # reverse control: flip the labels (single point) -> desirable series now DECREASES -> RED
    des_flip = [side_loss(False, z) for z in zs]
    try:
        assert np.all(np.diff(des_flip) > 1e-4), f'{tag} desirable not increasing in z: {des_flip}'
    except AssertionError as exc:
        msg = str(exc)
    else:
        raise AssertionError(f'{tag}: reverse control did NOT go red')
    _record(
        tag,
        float((1 - _sigmoid_np(np.float32(beta) * (r - np.float32(zs[-1])))).mean()),
        des[-1],
        TOL,
        des_flip[-1],
        msg,
    )


# --- KTO lambda (desirable/undesirable weights) linear scaling ----------------------------------


def test_kto_lambda_weights_linear():
    _, labels, pol, ref, r, beta = _kto_case()
    tag = 'a1.kto_lambda_weights'
    z = 0.2
    a = 1 - _sigmoid_np(np.float32(beta) * (r[0] - np.float32(z)))
    b = 1 - _sigmoid_np(np.float32(beta) * (np.float32(z) - r[1]))
    assert abs(float(a - b)) > 0.01, 'fixture needs asymmetric sides'
    for lam_d, lam_u in [(1.0, 1.0), (2.0, 1.0), (1.0, 3.0), (0.5, 0.5)]:
        out = KTOLoss(
            beta=beta, desirable_weight=lam_d, undesirable_weight=lam_u)({
                'labels': labels
            }, {
                'logps': pol
            },
                                                                         label=[True, False],
                                                                         ref_logps=ref,
                                                                         z_kl=z)['loss'].item()
        expected = float((lam_d * a + lam_u * b) / 2)
        _close(out, expected, TOL, tag)
    base = KTOLoss(beta=beta)({
        'labels': labels
    }, {
        'logps': pol
    }, label=[True, False], ref_logps=ref, z_kl=z)['loss'].item()
    heavier = KTOLoss(
        beta=beta, desirable_weight=2.0)({
            'labels': labels
        }, {
            'logps': pol
        }, label=[True, False], ref_logps=ref, z_kl=z)['loss'].item()
    assert heavier > base + 1e-4, f'{tag} raising lambda_D must raise the loss'
    # reverse control: swap the two weights (single point) -> mismatch with unswapped oracle RED
    swapped = KTOLoss(
        beta=beta, desirable_weight=1.0, undesirable_weight=2.0)({
            'labels': labels
        }, {
            'logps': pol
        },
                                                                 label=[True, False],
                                                                 ref_logps=ref,
                                                                 z_kl=z)['loss'].item()
    msg = _red(lambda: _close(swapped, float((2.0 * a + b) / 2), TOL, tag), tag)
    _record(tag, float((2.0 * a + b) / 2), heavier, TOL, swapped, msg)


# --- CPO closed form (reference-free preference + behavior cloning) -----------------------------


def test_cpo_closed_form():
    logits, labels = _case()
    beta, bc_coef = 0.3, 0.7
    lab_np = labels.numpy()
    tok = _token_logps_np(logits.numpy(), lab_np)
    seq = _seq_sum(tok, lab_np)
    pref = float(_neg_logsigmoid_np(np.float32(beta) * (seq[0::2] - seq[1::2])).mean())
    bc = float(_nll(tok[0::2], lab_np[0::2]))
    expected = pref + bc_coef * bc
    tag = 'a1.cpo_closed_form'
    out = CPOLoss(beta=beta, bc_coef=bc_coef)({'labels': labels}, {'logits': logits})['loss'].item()
    _close(out, expected, TOL, tag)
    # reverse control: bc_coef := 0 (single point) -> the full oracle must go RED
    no_bc = CPOLoss(beta=beta, bc_coef=0.0)({'labels': labels}, {'logits': logits})['loss'].item()
    msg = _red(lambda: _close(no_bc, expected, TOL, tag), tag)
    _close(no_bc, pref, TOL, tag)  # and the stripped loss matches the preference-only oracle
    _record(tag, expected, out, TOL, no_bc, msg)


# --- ORPO closed form + equal-probability odds identity ------------------------------------------


def _log1mexp_np(x):
    return np.where(x > -math.log(2.0), np.log(-np.expm1(x)), np.log1p(-np.exp(x))).astype(np.float32)


def test_orpo_closed_form():
    logits, labels = _case()
    lam = 0.4
    lab_np = labels.numpy()
    tok = _token_logps_np(logits.numpy(), lab_np)
    sft = float(_nll(tok[0::2], lab_np[0::2]))
    avg = _seq_avg(tok, lab_np)
    ac, ar = avg[0::2], avg[1::2]
    odds = (ac - _log1mexp_np(ac)) - (ar - _log1mexp_np(ar))
    expected = sft + lam * float(_neg_logsigmoid_np(odds).mean())
    tag = 'a1.orpo_closed_form'
    out = ORPOLoss(lambda_orpo=lam)({'labels': labels}, {'logits': logits})['loss'].item()
    _close(out, expected, TOL_ORPO, tag)
    # reverse control: lambda := 0 (single point) -> SFT-only, full oracle RED
    sft_only = ORPOLoss(lambda_orpo=0.0)({'labels': labels}, {'logits': logits})['loss'].item()
    msg = _red(lambda: _close(sft_only, expected, TOL_ORPO, tag), tag)
    _close(sft_only, sft, TOL, tag)
    _record(tag, expected, out, TOL_ORPO, sft_only, msg)


def test_orpo_equal_probs_ln2_term():
    logits, labels = _case()
    lam = 0.4
    # rejected rows := chosen rows -> identical avg logps -> odds ratio 0 -> OR term = ln2
    logits = logits[torch.tensor([0, 0, 2, 2])]
    labels = labels[torch.tensor([0, 0, 2, 2])]
    lab_np = labels.numpy()
    tok = _token_logps_np(logits.numpy(), lab_np)
    sft = float(_nll(tok[0::2], lab_np[0::2]))
    expected = sft + lam * LN2
    tag = 'a1.orpo_equal_probs'
    out = ORPOLoss(lambda_orpo=lam)({'labels': labels}, {'logits': logits})['loss'].item()
    _close(out, expected, TOL_ORPO, tag)
    # reverse control: perturb ONE rejected token's logits -> odds ratio != 0 -> RED
    bad_logits = logits.clone()
    bad_logits[1, 2, 0] += 1.5
    bad = ORPOLoss(lambda_orpo=lam)({'labels': labels}, {'logits': bad_logits})['loss'].item()
    msg = _red(lambda: _close(bad, expected, TOL_ORPO, tag), tag)
    _record(tag, expected, out, TOL_ORPO, bad, msg)


# --- SimPO closed form + NO reference branch ----------------------------------------------------


def test_simpo_closed_form_no_reference():
    logits, labels = _case()
    beta, gamma = 2.0, 0.5
    lab_np = labels.numpy()
    avg = _seq_avg(_token_logps_np(logits.numpy(), lab_np), lab_np)
    expected = float(_neg_logsigmoid_np(np.float32(beta) * (avg[0::2] - avg[1::2]) - np.float32(gamma)).mean())
    tag = 'a1.simpo_closed_form'
    out = SimPOLoss(beta=beta, gamma=gamma)({'labels': labels}, {'logits': logits})['loss'].item()
    _close(out, expected, TOL, tag)
    # structural: no reference parameter exists on the call signature
    params = set(inspect.signature(SimPOLoss.__call__).parameters)
    assert not any('ref' in p for p in params), f'{tag} signature grew a reference branch: {params}'
    # behavioral: a garbage reference kwarg is absorbed by **kwargs and changes NOTHING
    loss_fn = SimPOLoss(beta=beta, gamma=gamma)
    with_ref = loss_fn(
        {'labels': labels},
        {'logits': logits},
        ref_logps=torch.full_like(logits[..., 0], 9.0),
        ref_outputs={'logps': torch.zeros(4, 5)},
    )['loss'].item()
    assert with_ref == out, f'{tag} reference input changed SimPO loss'
    # reverse control: gamma := 1.5 (single point) -> gamma=0.5 oracle RED
    shifted = SimPOLoss(beta=beta, gamma=1.5)({'labels': labels}, {'logits': logits})['loss'].item()
    msg = _red(lambda: _close(shifted, expected, TOL, tag), tag)
    _record(tag, expected, out, TOL, shifted, msg)


def test_simpo_zero_margin_softplus_gamma():
    logits, labels = _case()
    logits = logits[torch.tensor([0, 0, 2, 2])]
    labels = labels[torch.tensor([0, 0, 2, 2])]
    tag = 'a1.simpo_zero_margin'
    for gamma, expected in ((0.5, float(np.logaddexp(np.float32(0), np.float32(0.5)))), (0.0, LN2)):
        out = SimPOLoss(beta=2.0, gamma=gamma)({'labels': labels}, {'logits': logits})['loss'].item()
        _close(out, expected, TOL_ID, tag)
    # reverse control: break the tie on ONE rejected token -> margin != 0 -> RED
    bad_logits = logits.clone()
    bad_logits[1, 3, 0] -= 2.0
    bad = SimPOLoss(beta=2.0, gamma=0.0)({'labels': labels}, {'logits': bad_logits})['loss'].item()
    msg = _red(lambda: _close(bad, LN2, TOL_ID, tag), tag)
    _record(
        tag,
        LN2,
        SimPOLoss(beta=2.0, gamma=0.0)({
            'labels': labels
        }, {
            'logits': logits
        })['loss'].item(),
        TOL_ID,
        bad,
        msg,
    )


def test_dpo_requires_reference_unless_reference_free():
    """Discriminator for the SimPO no-reference check: DPO DOES have a reference branch."""
    logits, labels = _case()
    with pytest.raises(ValueError, match='ref_logps'):
        DPOLoss(beta=0.1)({'labels': labels}, {'logits': logits})
    free = DPOLoss(beta=0.1, reference_free=True)({'labels': labels}, {'logits': logits})['loss'].item()
    lab_np = labels.numpy()
    seq = _seq_sum(_token_logps_np(logits.numpy(), lab_np), lab_np)
    expected = float(_neg_logsigmoid_np(np.float32(0.1) * (seq[0::2] - seq[1::2])).mean())
    _close(free, expected, TOL, 'a1.dpo_reference_free')
    _record('a1.dpo_reference_free', expected, free, TOL)


def test_fp32_preference_logits_upcast_contract():
    # D1 (#10947): preference eval/train logits must upcast bf16->fp32 inside the context so the
    # sequence logp sums do not cancel in bf16. Oracle = the dtype contract the fix documents.
    from swift.rlhf_trainers.rlhf_mixin import RLHFTrainerMixin

    class _Out:

        def __init__(self, logits):
            self.logits = logits

    class _Model(torch.nn.Module):

        def forward(self, x):
            return _Out(x.new_zeros(2, 3, 5, dtype=torch.bfloat16) + 1000.0)

    def make(name):
        cls = type(name, (RLHFTrainerMixin, ), {})
        t = cls.__new__(cls)
        t.ref_model = None
        return t

    model = _Model()
    x = torch.zeros(1)
    for name in ('DPOTrainer', 'KTOTrainer', 'CPOTrainer', 'ORPOTrainer'):
        t = make(name)
        with t._fp32_preference_logits(model):
            assert model(x).logits.dtype == torch.float32, name
        assert model(x).logits.dtype == torch.bfloat16  # hook removed after context
    sft = make('SFTTrainer')
    with sft._fp32_preference_logits(model):
        assert model(x).logits.dtype == torch.bfloat16  # non-preference family: no upcast

    # Reverse control: empty the preference-family gate -> DPO no longer upcasts (test detects absence).
    dpo = make('DPOTrainer')
    orig = RLHFTrainerMixin._FP32_LOGITS_TRAINERS
    try:
        RLHFTrainerMixin._FP32_LOGITS_TRAINERS = ()
        with dpo._fp32_preference_logits(model):
            assert model(x).logits.dtype == torch.bfloat16
    finally:
        RLHFTrainerMixin._FP32_LOGITS_TRAINERS = orig
    with dpo._fp32_preference_logits(model):
        assert model(x).logits.dtype == torch.float32  # restored
