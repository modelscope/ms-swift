# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reward-channel fail-loud guard: ``_combined`` checks each scorer column (a dead column must raise
and be named, a single unparseable row is a skip), labels PRM vs ORM correctly, and ``--mode remote``
is refused with the shared ``REMOTE_MODE_REFUSAL`` constant."""
import pytest
from types import SimpleNamespace

from swift.dev.cli.infer import _guard_interactive
from swift.dev.config import InferConfig
from swift.dev.recipe.infer.inferencer import REMOTE_MODE_REFUSAL, Inferencer

NAN = float('nan')


class _NamedScorer:
    """A scorer stand-in that only carries the ``name`` the guard reads -- never called here."""

    def __init__(self, name):
        self.name = name


def _build(orm_names, prm_names, orm_weights=None, prm_weights=None, orm_channel_weight=1.0, normalize=False):
    inf = object.__new__(Inferencer)
    inf._scorers = [_NamedScorer(n) for n in [*orm_names, *prm_names]]
    inf._orm_count = len(orm_names)
    inf._orm_weights = list(orm_weights) if orm_weights is not None else [1.0] * len(orm_names)
    inf._prm_weights = list(prm_weights) if prm_weights is not None else [1.0] * len(prm_names)
    inf.infer_config = InferConfig(orm_channel_weight=orm_channel_weight, normalize_rewards=normalize)
    return inf


# --- per-scorer-column granularity ------------------------------------------------------


def test_dead_prm_column_beside_live_column_raises_naming_the_dead_scorer():
    # --prm a,b: column a entirely None/NaN, b fine; the per-column guard must raise and name a.
    inf = _build([], ['a', 'b'])
    with pytest.raises(ValueError, match=r"PRM scorer 'a'"):
        inf._combined([[None, 0.5], [None, 0.7], [NAN, 0.9]])


def test_dead_prm_column_with_orm_present_raises_naming_the_prm_scorer():
    inf = _build(['acc'], ['a', 'b'])
    with pytest.raises(ValueError, match=r"PRM scorer 'a'"):
        inf._combined([[1.0, None, 0.5], [0.0, None, 0.7], [1.0, NAN, 0.9]])


def test_all_scorers_fine_weighted_sum_unchanged():
    inf = _build([], ['a', 'b'])
    assert inf._combined([[0.2, 0.5], [0.4, 0.7], [0.6, 0.9]]) == [0.7, 1.1, 1.5]


def test_all_scorers_fine_respects_weights_and_orm_channel_weight():
    # legacy `prm + orm * 10`: orm acc weight 2.0 scaled 10, prm a weight 0.5.
    inf = _build(['acc'], ['a'], orm_weights=[2.0], prm_weights=[0.5], orm_channel_weight=10.0)
    assert inf._combined([[1.0, 4.0], [0.0, 2.0]]) == [22.0, 1.0]


def test_single_unparseable_row_is_skipped_not_fatal():
    # a has a valid row (0.2 / 0.6), so its column is NOT dead: only row 1's None is skipped (scores 0).
    inf = _build([], ['a', 'b'])
    assert inf._combined([[0.2, 0.5], [None, 0.7], [0.6, 0.9]]) == [0.7, 0.7, 1.5]


def test_whole_channel_dead_still_raises():
    inf = _build([], ['a', 'b'])
    with pytest.raises(ValueError, match='produced no usable score'):
        inf._combined([[None, None], [NAN, None], [None, NAN]])


# --- kind label for a PRM-only config ---------------------------------------------------


def test_prm_only_dead_scorer_says_prm_never_orm():
    inf = _build([], ['p'])
    with pytest.raises(ValueError) as exc:
        inf._combined([[None], [NAN], [None]])
    msg = str(exc.value)
    assert 'PRM' in msg and 'ORM' not in msg
    assert "'p'" in msg


def test_orm_only_dead_scorer_says_orm():
    inf = _build(['acc'], [])
    with pytest.raises(ValueError, match=r"ORM scorer 'acc'"):
        inf._combined([[None], [NAN], [None]])


# --- one shared remote-refusal constant -------------------------------------------------


def test_remote_refusal_constant_matches_original_wording():
    expected = ('--mode remote does not apply to swift infer: remote generation is an OpenAI call '
                'against a `swift deploy` server (/chat/completions for text, /infer for token ids and '
                'logprobs). Drop --mode remote and use a local sampler, or call the server directly.')
    assert REMOTE_MODE_REFUSAL == expected


def test_guard_interactive_remote_raises_the_shared_constant():
    with pytest.raises(ValueError) as exc:
        _guard_interactive(SimpleNamespace(mode='remote'), 'causal_lm')
    assert str(exc.value) == REMOTE_MODE_REFUSAL


def test_inferencer_call_remote_raises_the_shared_constant():
    inf = object.__new__(Inferencer)
    inf.distributed_config = SimpleNamespace(mode='remote')
    inf.model_config = inf.infer_config = inf.reward_config = None
    with pytest.raises(ValueError) as exc:
        inf.__call__()
    assert str(exc.value) == REMOTE_MODE_REFUSAL
