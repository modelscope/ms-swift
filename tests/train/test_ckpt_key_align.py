# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression test for issue #10702: checkpoint keys must match the unwrapped model."""
import torch
from torch import nn

from swift.trainers.utils import align_state_dict_keys_to_model


def _inner():
    return nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))


def _wrapped(inner):
    # mimic a wrapper exposing an extra constant prefix (model.language_model.)
    w = nn.Module()
    w.model = nn.Module()
    w.model.language_model = inner
    return w


def test_strips_constant_wrapper_prefix():
    inner = _inner()
    wrapped = _wrapped(inner)
    aligned = align_state_dict_keys_to_model(wrapped.state_dict(), inner)
    assert set(aligned.keys()) == set(inner.state_dict().keys())
    for k, v in inner.state_dict().items():
        assert torch.equal(aligned[k], v)


def test_noop_when_keys_already_match():
    inner = _inner()
    sd = inner.state_dict()
    aligned = align_state_dict_keys_to_model(sd, inner)
    assert set(aligned.keys()) == set(sd.keys())


def test_noop_when_mismatch_not_constant_prefix():
    inner = _inner()
    sd = dict(inner.state_dict())
    sd['extra.unrelated.weight'] = torch.zeros(1)
    aligned = align_state_dict_keys_to_model(sd, inner)
    assert set(aligned.keys()) == set(sd.keys())


def test_empty_state_dict():
    assert align_state_dict_keys_to_model({}, _inner()) == {}
