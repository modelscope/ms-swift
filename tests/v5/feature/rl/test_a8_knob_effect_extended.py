# Copyright (c) ModelScope Contributors. All rights reserved.
"""A8 (gap_20261129 L1 dead-knob dynamic probe): preference + distillation knob effect, CPU PR-tier.

Extends the GRPO/REAL knob differential probe to DPO/KTO/CPO/ORPO/SimPO and GKD/OPSD/MOPD.
Every knob is built into the REAL twinkle loss class and fed real fp32 tensors; perturbing it
must change the loss. Threshold fixed BEFORE measuring: |delta| > 1e-4 (fp32 noise ~1e-6..1e-7).
Mask negative control: perturbing logits OUTSIDE the loss mask must NOT change the loss (< 1e-6).
Each family carries a reverse control: neutralize the wire in-process (monkeypatch, auto-restored),
show the probe goes RED, then restore GREEN. Injections are runtime-only (no source writes), so no
token can leak into a tree; the marker is emitted from INSIDE the patched function for the log.

Product code under test (live tree): twinkle/src/twinkle/loss/{dpo,gkd,opsd,mopd}.py.
"""

import os
import time

import pytest
import torch
from twinkle.loss import CPOLoss, DPOLoss, GKDLoss, KTOLoss, MOPDLoss, OPSDLoss, ORPOLoss, SimPOLoss

THRESH = 1e-4
MASK_TOL = 1e-6


def _paired(seed=0, pairs=1, seq=5, vocab=16):
    torch.manual_seed(seed)
    b = 2 * pairs
    logits = torch.randn(b, seq, vocab, dtype=torch.float32, requires_grad=True)
    labels = torch.full((b, seq), -100)
    labels[:, 2:] = torch.randint(0, vocab, (b, seq - 2))
    return logits, labels, (labels != -100)


def _unpaired(seed=0, b=2, seq=5, vocab=16):
    torch.manual_seed(seed)
    logits = torch.randn(b, seq, vocab, dtype=torch.float32, requires_grad=True)
    labels = torch.full((b, seq), -100)
    labels[:, 2:] = torch.randint(0, vocab, (b, seq - 2))
    return logits, labels, (labels != -100)


def _ref_seq(logits, labels, n):
    with torch.no_grad():
        lp = torch.log_softmax(logits, -1).gather(-1, labels.clamp(0).unsqueeze(-1)).squeeze(-1)
        seq = (lp * (labels != -100)).sum(-1)
    return (seq[:n] - 0.3).contiguous()


# ---- DPO ----
def test_dpo_knobs():
    dl, dlab, _ = _paired(seed=1)
    rc, rr = _ref_seq(dl, dlab, 1), _ref_seq(dl, dlab, 1) - 0.2

    def build(kw):
        return DPOLoss(**kw)({"labels": dlab}, {"logits": dl}, ref_chosen_logps=rc, ref_rejected_logps=rr)[
            "loss"
        ].item()

    cases = [
        ({"beta": 0.1}, {"beta": 0.9}),
        ({"beta": 0.1, "label_smoothing": 0.0}, {"beta": 0.1, "label_smoothing": 0.3}),
        ({"beta": 0.1, "sft_weight": 0.0}, {"beta": 0.1, "sft_weight": 0.5}),
        ({"beta": 0.1, "loss_type": "sigmoid"}, {"beta": 0.1, "loss_type": "hinge"}),
        ({"beta": 0.1, "loss_type": "sigmoid"}, {"beta": 0.1, "loss_type": "ipo"}),
        (
            {"beta": 0.1, "loss_type": "discopop", "discopop_tau": 0.05},
            {"beta": 0.1, "loss_type": "discopop", "discopop_tau": 0.5},
        ),
        ({"beta": 0.1, "f_divergence_type": "reverse_kl"}, {"beta": 0.1, "f_divergence_type": "js_divergence"}),
        (
            {"beta": 0.1, "f_divergence_type": "alpha_divergence", "f_alpha_divergence_coef": 0.5},
            {"beta": 0.1, "f_divergence_type": "alpha_divergence", "f_alpha_divergence_coef": 0.2},
        ),
        ({"beta": 0.1, "reference_free": False}, {"beta": 0.1, "reference_free": True}),
    ]
    for d, p in cases:
        assert abs(build(d) - build(p)) > THRESH, (d, p)


def test_dpo_ld_alpha_unequal_length():
    dl, dlab, _ = _paired(seed=11, pairs=1, seq=6)
    dlab[1, -1] = -100  # rejected shorter -> a length-dependent suffix ld_alpha can down-weight
    rc, rr = _ref_seq(dl, dlab, 1), _ref_seq(dl, dlab, 1) - 0.2

    def build(kw):
        return DPOLoss(**kw)({"labels": dlab}, {"logits": dl}, ref_chosen_logps=rc, ref_rejected_logps=rr)[
            "loss"
        ].item()

    assert abs(build({"beta": 0.1}) - build({"beta": 0.1, "ld_alpha": 0.3})) > THRESH


def test_dpo_mask_strict():
    dl, dlab, mask = _paired(seed=1)
    rc, rr = _ref_seq(dl, dlab, 1), _ref_seq(dl, dlab, 1) - 0.2
    base = DPOLoss(beta=0.1)({"labels": dlab}, {"logits": dl}, ref_chosen_logps=rc, ref_rejected_logps=rr)[
        "loss"
    ].item()
    with torch.no_grad():
        pert = dl.clone()
        pert[~mask] += 3.0
    got = DPOLoss(beta=0.1)({"labels": dlab}, {"logits": pert}, ref_chosen_logps=rc, ref_rejected_logps=rr)[
        "loss"
    ].item()
    assert abs(base - got) <= MASK_TOL


# ---- KTO ----
def _kto_setup():
    kl, klab, mask = _unpaired(seed=2, b=3)  # 2 desirable + 1 undesirable (breaks 1/1 symmetry)
    with torch.no_grad():
        kref = torch.log_softmax(kl, -1).gather(-1, klab.clamp(0).unsqueeze(-1)).squeeze(-1) - 0.3
    return kl, klab, mask, kref, [True, True, False]


def test_kto_knobs():
    kl, klab, _, kref, label = _kto_setup()

    def build(kw):
        return KTOLoss(**kw)({"labels": klab}, {"logits": kl}, label=label, ref_logps=kref, z_kl=0.1)["loss"].item()

    for d, p in [
        ({"beta": 0.1}, {"beta": 0.9}),
        ({"desirable_weight": 1.0}, {"desirable_weight": 2.0}),
        ({"undesirable_weight": 1.0}, {"undesirable_weight": 2.0}),
    ]:
        assert abs(build(d) - build(p)) > THRESH, (d, p)


def test_kto_mask_strict():
    kl, klab, mask, kref, label = _kto_setup()
    base = KTOLoss(beta=0.1)({"labels": klab}, {"logits": kl}, label=label, ref_logps=kref, z_kl=0.1)["loss"].item()
    with torch.no_grad():
        pert = kl.clone()
        pert[~mask] += 3.0
    got = KTOLoss(beta=0.1)({"labels": klab}, {"logits": pert}, label=label, ref_logps=kref, z_kl=0.1)["loss"].item()
    assert abs(base - got) <= MASK_TOL


# ---- CPO / ORPO / SimPO ----
@pytest.mark.parametrize(
    "cls,kw_d,kw_p",
    [
        (CPOLoss, {"beta": 0.1}, {"beta": 0.9}),
        (CPOLoss, {"beta": 0.1, "bc_coef": 1.0}, {"beta": 0.1, "bc_coef": 0.2}),
        (ORPOLoss, {"lambda_orpo": 0.1}, {"lambda_orpo": 1.0}),
        (SimPOLoss, {"beta": 2.5}, {"beta": 0.5}),
        (SimPOLoss, {"beta": 2.5, "gamma": 0.5}, {"beta": 2.5, "gamma": 2.0}),
    ],
)
def test_cpo_orpo_simpo_knobs(cls, kw_d, kw_p):
    logits, labels, _ = _paired(seed=3)
    d = cls(**kw_d)({"labels": labels}, {"logits": logits})["loss"].item()
    p = cls(**kw_p)({"labels": labels}, {"logits": logits})["loss"].item()
    assert abs(d - p) > THRESH


@pytest.mark.parametrize("cls", [CPOLoss, ORPOLoss, SimPOLoss])
def test_cpo_orpo_simpo_mask_strict(cls):
    logits, labels, mask = _paired(seed=3)
    base = cls()({"labels": labels}, {"logits": logits})["loss"].item()
    with torch.no_grad():
        pert = logits.clone()
        pert[~mask] += 3.0
    got = cls()({"labels": labels}, {"logits": pert})["loss"].item()
    assert abs(base - got) <= MASK_TOL


# ---- GKD ----
def _gkd_setup():
    gl, glab, mask = _unpaired(seed=6, b=2)
    torch.manual_seed(7)
    teacher = torch.randn_like(gl)
    return gl, glab, mask, teacher


def test_gkd_knobs():
    gl, glab, _, teacher = _gkd_setup()

    def build(kw):
        sft = kw.pop("_sft", False)
        return GKDLoss(**kw)({"labels": glab}, {"logits": gl}, teacher_logits=teacher, apply_sft_loss=sft)[
            "loss"
        ].item()

    for d, p in [
        ({"beta": 0.5}, {"beta": 0.0}),
        ({"temperature": 1.0}, {"temperature": 2.0}),
        ({"sft_alpha": 0.0, "_sft": True}, {"sft_alpha": 0.5, "_sft": True}),
    ]:
        assert abs(build(dict(d)) - build(dict(p))) > THRESH, (d, p)


def test_gkd_mask_strict():
    gl, glab, mask, teacher = _gkd_setup()
    base = GKDLoss(beta=0.5)({"labels": glab}, {"logits": gl}, teacher_logits=teacher)["loss"].item()
    with torch.no_grad():
        pert = gl.clone()
        pert[~mask] += 3.0
    got = GKDLoss(beta=0.5)({"labels": glab}, {"logits": pert}, teacher_logits=teacher)["loss"].item()
    assert abs(base - got) <= MASK_TOL


# ---- OPSD ----
def _opsd_setup():
    logits, labels, mask = _unpaired(seed=8, b=2)
    with torch.no_grad():
        teacher = torch.log_softmax(logits, -1).gather(-1, labels.clamp(0).unsqueeze(-1)).squeeze(-1) + 0.4
    return logits, labels, mask, teacher


def test_opsd_reverse_knob():
    logits, labels, _, teacher = _opsd_setup()
    d = OPSDLoss(reverse=True)({"labels": labels}, {"logits": logits}, teacher_logps=teacher)["loss"].item()
    p = OPSDLoss(reverse=False)({"labels": labels}, {"logits": logits}, teacher_logps=teacher)["loss"].item()
    assert abs(d - p) > THRESH


def test_opsd_mask_strict():
    logits, labels, mask, teacher = _opsd_setup()
    base = OPSDLoss()({"labels": labels}, {"logits": logits}, teacher_logps=teacher)["loss"].item()
    with torch.no_grad():
        pert = logits.clone()
        pert[~mask] += 3.0
    got = OPSDLoss()({"labels": labels}, {"logits": pert}, teacher_logps=teacher)["loss"].item()
    assert abs(base - got) <= MASK_TOL


# ---- MOPD ----
def _mopd_setup():
    logits, labels, mask = _unpaired(seed=9, b=2)
    with torch.no_grad():
        base = torch.log_softmax(logits, -1).gather(-1, labels.clamp(0).unsqueeze(-1)).squeeze(-1)
        t1, t2 = (base + 0.4).contiguous(), (base - 0.6).contiguous()
    return logits, labels, mask, t1, t2


def test_mopd_teacher_weights_knob():
    logits, labels, _, t1, t2 = _mopd_setup()
    d = MOPDLoss()({"labels": labels}, {"logits": logits}, teacher_logps=[t1, t2], teacher_weights=[0.5, 0.5])[
        "loss"
    ].item()
    p = MOPDLoss()({"labels": labels}, {"logits": logits}, teacher_logps=[t1, t2], teacher_weights=[0.9, 0.1])[
        "loss"
    ].item()
    assert abs(d - p) > THRESH


def test_mopd_mask_strict():
    logits, labels, mask, t1, t2 = _mopd_setup()
    base = MOPDLoss()({"labels": labels}, {"logits": logits}, teacher_logps=[t1, t2], teacher_weights=[0.5, 0.5])[
        "loss"
    ].item()
    with torch.no_grad():
        pert = logits.clone()
        pert[~mask] += 3.0
    got = MOPDLoss()({"labels": labels}, {"logits": pert}, teacher_logps=[t1, t2], teacher_weights=[0.5, 0.5])[
        "loss"
    ].item()
    assert abs(base - got) <= MASK_TOL


# ---- Reverse controls (monkeypatch auto-restores; runtime-only marker, no source writes) ----
def _reverse(monkeypatch, cls, attr, neutral, build, kw_d, kw_p):
    token = f"{os.getpid()}_{time.time_ns()}"
    orig = cls.__init__

    def patched(self, *a, **k):
        orig(self, *a, **k)
        setattr(self, attr, neutral)
        print(f"A8_REVERSE_INJECT token={token} inside={cls.__name__}.__init__ attr={attr}")

    monkeypatch.setattr(cls, "__init__", patched)
    assert abs(build(kw_d) - build(kw_p)) <= THRESH  # neutralized -> RED
    monkeypatch.undo()
    assert abs(build(kw_d) - build(kw_p)) > THRESH  # restored -> GREEN


def test_reverse_dpo_beta(monkeypatch):
    dl, dlab, _ = _paired(seed=1)
    rc, rr = _ref_seq(dl, dlab, 1), _ref_seq(dl, dlab, 1) - 0.2

    def build(kw):
        return DPOLoss(**kw)({"labels": dlab}, {"logits": dl}, ref_chosen_logps=rc, ref_rejected_logps=rr)[
            "loss"
        ].item()

    _reverse(monkeypatch, DPOLoss, "beta", 0.1, build, {"beta": 0.1}, {"beta": 0.9})


def test_reverse_gkd_temperature(monkeypatch):
    gl, glab, _, teacher = _gkd_setup()

    def build(kw):
        return GKDLoss(**kw)({"labels": glab}, {"logits": gl}, teacher_logits=teacher)["loss"].item()

    _reverse(monkeypatch, GKDLoss, "temperature", 1.0, build, {"temperature": 1.0}, {"temperature": 2.0})


def test_reverse_mopd_weights(monkeypatch):
    logits, labels, _, t1, t2 = _mopd_setup()

    def build(kw):
        return MOPDLoss()({"labels": labels}, {"logits": logits}, teacher_logps=[t1, t2], teacher_weights=kw["w"])[
            "loss"
        ].item()

    token = f"{os.getpid()}_{time.time_ns()}"
    orig = MOPDLoss._normalize_teacher_weights

    def neutral(self, teacher_weights, num_teachers, device, dtype):
        print(f"A8_REVERSE_INJECT token={token} inside=MOPDLoss._normalize_teacher_weights")
        return orig(self, None, num_teachers, device, dtype)

    monkeypatch.setattr(MOPDLoss, "_normalize_teacher_weights", neutral)
    assert abs(build({"w": [0.5, 0.5]}) - build({"w": [0.9, 0.1]})) <= THRESH
    monkeypatch.undo()
    assert abs(build({"w": [0.5, 0.5]}) - build({"w": [0.9, 0.1]})) > THRESH
