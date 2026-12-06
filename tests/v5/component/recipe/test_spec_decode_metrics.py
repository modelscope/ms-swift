# Copyright (c) ModelScope Contributors. All rights reserved.

"""Rollout-side spec-decode acceptance: the per-replica counters an RL step folds into ratios.

The sampler returns counts, not rates, so the aggregation has to sum the counts first and divide
once -- averaging per-replica rates would weigh a replica that served one request as much as one
that served a thousand. These tests pin that order, the empty cases (spec off, nothing recorded,
a sampler without the method), and the ratio definitions the dashboard reads.
"""

from __future__ import annotations
from types import SimpleNamespace as NS

import pytest

from swift.dev.recipe.policy.run_policy import _spec_decode_metrics


def _rollout(spec=True):
    return NS(vllm_speculative_config={'method': 'mtp', 'num_speculative_tokens': 1} if spec else None)


class _Sampler:

    def __init__(self, replicas):
        self._replicas = replicas
        self.calls = 0

    def get_spec_decode_metrics(self, reset=True):
        self.calls += 1
        return self._replicas


def test_spec_off_never_calls_the_sampler():
    sampler = _Sampler([{'spec_draft_tokens': 10, 'spec_accept_tokens': 5, 'spec_verify_steps': 5}])
    assert _spec_decode_metrics(sampler, _rollout(spec=False)) == {}
    assert sampler.calls == 0


def test_a_sampler_without_the_method_yields_nothing():
    assert _spec_decode_metrics(NS(), _rollout()) == {}


def test_nothing_recorded_yields_nothing():
    assert _spec_decode_metrics(_Sampler([]), _rollout()) == {}
    assert _spec_decode_metrics(_Sampler([{}]), _rollout()) == {}


def test_counts_are_summed_before_the_ratios_are_derived():
    """Two replicas, one busy and one barely used: the pooled rate is the count-weighted one."""
    busy = {'spec_draft_tokens': 900, 'spec_accept_tokens': 450, 'spec_verify_steps': 450}
    idle = {'spec_draft_tokens': 100, 'spec_accept_tokens': 10, 'spec_verify_steps': 100}
    metrics = _spec_decode_metrics(_Sampler([busy, idle]), _rollout())
    # 460 accepted of 1000 drafted; 2.07 tokens per verify step (550 accepted + 550 bonus / 550).
    assert metrics['spec_accept_rate'] == pytest.approx(0.46)
    assert metrics['spec_accept_length'] == pytest.approx(1.0 + 460 / 550)
    assert metrics['spec_draft_tokens'] == 1000


def test_a_replica_that_served_nothing_does_not_drag_the_rate_down():
    only = {'spec_draft_tokens': 10, 'spec_accept_tokens': 5, 'spec_verify_steps': 5}
    assert _spec_decode_metrics(_Sampler([only, {}]), _rollout())['spec_accept_rate'] == pytest.approx(0.5)


def test_zero_draft_tokens_keeps_the_rate_at_zero_instead_of_dividing():
    """A verify step with nothing drafted still produced its own bonus token, hence length 1.0."""
    metrics = _spec_decode_metrics(_Sampler([{'spec_verify_steps': 7}]), _rollout())
    assert metrics['spec_accept_rate'] == 0.0
    assert metrics['spec_accept_length'] == 1.0
