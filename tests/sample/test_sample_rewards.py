# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
from types import SimpleNamespace

from swift.pipelines.sampling.vanilla_sampler import VanillaSampler


def _sample(orm, prm, keep=1, choices=('A', 'B', 'X')):
    sampler = VanillaSampler.__new__(VanillaSampler)
    sampler.args = SimpleNamespace(
        orm_model=orm, prm_model=prm, prm_threshold=0., n_best_to_keep=keep, easy_query_threshold=None)
    sampler.generate = lambda _: [{'messages': [{'role': 'assistant', 'content': 'GT'}], 'choices': list(choices)}]
    sampler.orm_model = lambda requests, request_config: orm
    sampler.prm_model = lambda requests, request_config: prm
    rows = map(json.loads, sampler.do_sample({}))
    return [(row['messages'][-1]['content'], row.get('rejected_response')) for row in rows]


@pytest.mark.parametrize('masked_prm', [0., -1., -10000.])
def test_masked_prm_cannot_rescale_eligible_preferences(masked_prm):
    # X fails only the PRM threshold. Its score must not shrink B's PRM lead over A.
    assert _sample([1., .95, .2, .2], [.1, .9, masked_prm, .5]) == [('B', 'X')]


def test_masked_leader_does_not_take_a_positive_slot():
    # X has the largest ORM score but fails the strict PRM threshold.
    assert _sample([.7, .6, 1., .1], [.8, .7, 0., .1], keep=2) == [('A', 'GT'), ('B', 'GT')]


def test_duplicate_reference_cannot_form_a_preference_pair():
    # The only eligible responses are a generated copy of the reference and the reference itself.
    assert _sample([.1, 1., .1], [.9, 0., .9], choices=('GT', 'X')) == []


def test_duplicate_negative_does_not_take_a_positive_slot():
    # The filtered X is the negative. Its eligible copy ranks first, followed by B.
    assert _sample([1., .8, 0., .3], [.9, .8, 0., .3], choices=('X', 'B', 'X')) == [('B', 'X')]


def test_orm_mask_excludes_extreme_prm_from_ranking():
    assert _sample([1., .95, 0., .2], [.1, .9, 10000., .5]) == [('B', 'X')]


def test_eligible_negative_uses_same_scale_as_positives():
    # X fails PRM but stretches the ORM range enough to turn the best eligible response into the worst.
    assert _sample([.02, .01, 1., .015], [.01, .9, 0., .5]) == [('A', 'B')]


def test_unmasked_and_single_channel_selection():
    assert _sample([1., .95, .2, .2], [.1, .9, .01, .5]) == [('B', 'X')]
    assert _sample(None, [.8, .6, .2, .4], keep=4) == [('A', 'X'), ('B', 'X'), ('GT', 'X')]
    assert _sample([1., -.1, -.2, -.3], None) == [('A', 'GT')]
    assert _sample(None, [-1., 0., -2., 0.]) == []
    assert _sample(None, None) == [('A', None), ('B', None), ('X', None)]
