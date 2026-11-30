# Copyright (c) ModelScope Contributors. All rights reserved.
"""F12 (gap_20261129, QUEUE:135 / U3_report Q01-1) — CPO/ORPO step-1 hand-formula oracle, PR tier.

The GPU parity cell (``test_parity_legacy.py::test_reference_free_loss_parity_vs_legacy``) carries a
registered strict-xfail gap. The CPU probe of this round
(``results/H/f_ut_gaps/f12_probe.py``, fp32, real Qwen2.5-0.5B forward) showed that on the SAME
encoding both product sides match the independent hand formula to ~1e-5:

    CPO  = -log sigmoid(beta * (SUM_logp_c - SUM_logp_r)) + cpo_alpha * NLL(chosen)
    ORPO = NLL(chosen) + lambda_orpo * -log sigmoid(log_odds_c - log_odds_r)   (AVG logps in the odds)

with NLL = token-mean over the supervised mask. This file pins that formula contract at millisecond
scale on synthetic per-token logps fed to the REAL twinkle losses (no model forward, no mocks of the
code under test), plus the dev-side knob mapping (``cpo_alpha -> bc_coef``, ``beta -> lambda_orpo``).

Reverse (durable, config-level single point): setting the NLL coefficient to 0 must move the CPO
loss by EXACTLY the NLL term (if it does not move, the term is inert — the QUEUE's reverse oracle);
setting ``lambda_orpo=0`` must leave exactly the NLL. A sign flip of the chosen/rejected contrast
must move the loss off the hand value (the discriminant the parity step-1 anchor relies on).

Oracle independence: the expected values are computed with the stdlib ``math`` module from the same
input logps — a separate implementation, not another twinkle/TRL code path.
"""
import math

import pytest

torch = pytest.importorskip('torch')

BETA = 0.1
# per-token logps (positions with label -100 are ignored by the loss; values there are arbitrary)
CHOSEN_LOGPS = [-9.0, -9.0, -2.5, -0.4, -0.1]
CHOSEN_LABELS = [-100, -100, 5, 6, 7]
REJECTED_LOGPS = [-9.0, -9.0, -6.0, -1.2, -9.0]
REJECTED_LABELS = [-100, -100, 8, 9, -100]


def _batch():
    labels = torch.tensor([CHOSEN_LABELS, REJECTED_LABELS])
    logps = torch.tensor([CHOSEN_LOGPS, REJECTED_LOGPS])
    return {'labels': labels}, {'logps': logps}


def _loss_value(out):
    return float(out['loss'] if isinstance(out, dict) else out.loss)


def _hand():
    """Independent closed form (stdlib math), transcribed from the CPO/ORPO papers + TRL semantics."""
    c = [lp for lp, lab in zip(CHOSEN_LOGPS, CHOSEN_LABELS) if lab != -100]
    r = [lp for lp, lab in zip(REJECTED_LOGPS, REJECTED_LABELS) if lab != -100]
    sum_c, sum_r = sum(c), sum(r)
    avg_c, avg_r = sum_c / len(c), sum_r / len(r)
    nll = -avg_c

    def logsig(x):
        return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))

    def log1mexp(x):
        return math.log(-math.expm1(x)) if x > -math.log(2.0) else math.log1p(-math.exp(x))

    contrast = -logsig(BETA * (sum_c - sum_r))
    odds = (avg_c - log1mexp(avg_c)) - (avg_r - log1mexp(avg_r))
    orpo_contrast = -logsig(odds)
    return dict(cpo=contrast + nll, orpo=nll + BETA * orpo_contrast, nll=nll,
                cpo_contrast=contrast, orpo_contrast=orpo_contrast)


def test_cpo_step1_matches_hand_formula():
    from twinkle.loss.dpo import CPOLoss
    hand = _hand()
    inputs, outputs = _batch()
    got = _loss_value(CPOLoss(beta=BETA, bc_coef=1.0)(inputs, outputs))
    assert got == pytest.approx(hand['cpo'], abs=1e-6), (got, hand)
    # the contrast is SUM-logp based (legacy TRL sigmoid loss_type uses average_log_prob=False)
    assert hand['cpo'] - hand['nll'] == pytest.approx(hand['cpo_contrast'], abs=1e-9)


def test_orpo_step1_matches_hand_formula():
    from twinkle.loss.dpo import ORPOLoss
    hand = _hand()
    inputs, outputs = _batch()
    got = _loss_value(ORPOLoss(lambda_orpo=BETA)(inputs, outputs))
    assert got == pytest.approx(hand['orpo'], abs=1e-6), (got, hand)


def test_reverse_cpo_nll_coefficient_zero_moves_loss_by_exactly_nll():
    """QUEUE F12 reverse: NLL coefficient -> 0. If the loss did NOT move, the NLL term is inert."""
    from twinkle.loss.dpo import CPOLoss
    hand = _hand()
    inputs, outputs = _batch()
    full = _loss_value(CPOLoss(beta=BETA, bc_coef=1.0)(inputs, outputs))
    zero = _loss_value(CPOLoss(beta=BETA, bc_coef=0.0)(inputs, outputs))
    assert full - zero == pytest.approx(hand['nll'], abs=1e-6)
    assert zero == pytest.approx(hand['cpo_contrast'], abs=1e-6)
    assert abs(full - zero) > 0.5  # the term is load-bearing on this data, not a rounding artifact


def test_reverse_orpo_lambda_zero_leaves_pure_nll():
    from twinkle.loss.dpo import ORPOLoss
    hand = _hand()
    inputs, outputs = _batch()
    zero = _loss_value(ORPOLoss(lambda_orpo=0.0)(inputs, outputs))
    assert zero == pytest.approx(hand['nll'], abs=1e-6)


def test_reverse_contrast_sign_flip_moves_step1():
    """The discriminant the parity step-1 anchor relies on: swapping chosen/rejected logps must
    move the loss (a self-cancelling objective would not)."""
    from twinkle.loss.dpo import CPOLoss, ORPOLoss
    inputs, outputs = _batch()
    flipped = {'logps': outputs['logps'].flip(0)}
    for cls, kwargs in ((CPOLoss, dict(beta=BETA, bc_coef=1.0)), (ORPOLoss, dict(lambda_orpo=BETA))):
        base = _loss_value(cls(**kwargs)(inputs, outputs))
        perturbed = _loss_value(cls(**kwargs)(inputs, flipped))
        assert abs(base - perturbed) > 1e-3, (cls.__name__, base, perturbed)


@pytest.mark.parametrize('rl_type,expected', [
    ('cpo', {'beta': BETA, 'bc_coef': 1.0}),
    ('orpo', {'lambda_orpo': BETA}),
])
def test_dev_knob_mapping_matches_legacy_slots(rl_type, expected):
    """``cpo_alpha`` (legacy TRL slot) -> twinkle ``bc_coef``; ORPO's single weight rides the beta
    slot on both sides (``lambda_orpo``). Real product mapping, no stubs."""
    from swift.dev.config import RLConfig
    from swift.dev.loss.configure import _preference_loss_kwargs
    kwargs = _preference_loss_kwargs(rl_type, RLConfig(rl_type=rl_type, beta=BETA))
    assert kwargs == expected
