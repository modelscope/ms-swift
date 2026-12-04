# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows P05 / R-1 / 04-D-4 (ms-swift twin): balance_lanes plans collected multi-row groups.

Kills: R-1 -- multi-row episodes under segment_policy='collect' skipped DP balance for the whole
batch (return trajs, None, None). Reverse: restore the skip branch and the order-not-None /
whole-group assertions go red.
Oracle: hand-derived episode runs and group row counts; block membership computed by hand.
"""
from types import SimpleNamespace as NS

import pytest

from swift.dev.recipe.batching import _group_rows, balance_lanes


def _state(dp=2, balance=True):
    return NS(dp_balance=balance, padding_free=True,
              model=NS(device_mesh=NS(data_world_size=dp)))


def test_group_rows_counts_consecutive_episode_runs():
    ids = ['a', 'a', 'a', 'b', 'c', 'c', 'd', 'd']
    # episodes [3, 1, 2, 2]; prompt groups of 2 episodes -> [3+1, 2+2]
    assert _group_rows(ids, 2) == [4, 4]


def test_group_rows_none_when_every_episode_is_one_row():
    assert _group_rows(['a', 'b', 'c', 'd'], 2) is None


def test_group_rows_indivisible_episodes_fail_loudly():
    with pytest.raises(ValueError, match='whole prompt groups'):
        _group_rows(['a', 'b', 'c'], 2)


def test_collected_multi_row_batch_is_balanced_not_skipped():
    trajs = [{'episode_id': eid} for eid in ['a', 'a', 'a', 'b', 'c', 'c', 'c', 'd']]
    lengths = [10, 9, 8, 7, 6, 5, 4, 3]
    permuted, order, restore = balance_lanes(_state(), trajs, lengths, group_size=2)
    assert order is not None and restore is not None  # the old code returned (trajs, None, None)
    assert sorted(order) == list(range(8))
    assert [restore[i] for i in order] == list(range(8))
    assert permuted == [trajs[i] for i in order]
    # prompt groups are rows {0,1,2,3} and {4,5,6,7}; each rank keeps whole groups
    blocks = [{0, 1, 2, 3}, {4, 5, 6, 7}]
    for rank in range(2):
        rank_rows = set(order[rank * 4:(rank + 1) * 4])
        assert all(rank_rows & b in (set(), b) for b in blocks)


def test_balance_off_keeps_the_caller_order():
    trajs = [{'episode_id': 'a'}, {'episode_id': 'b'}]
    assert balance_lanes(_state(balance=False), trajs, [4, 8], group_size=1) == (trajs, None, None)


def test_unplannable_variable_groups_keep_the_caller_order_without_a_skip():
    # episodes [5, 1, 1, 1] -> groups [6, 2]; a 6-row block cannot fit a 4-row rank
    trajs = [{'episode_id': eid} for eid in ['a'] * 5 + ['b', 'c', 'd']]
    lengths = [8, 7, 6, 5, 4, 3, 2, 1]
    permuted, order, restore = balance_lanes(_state(), trajs, lengths, group_size=2)
    assert permuted == trajs
    assert order == list(range(8))  # identity plan, not the old whole-batch skip
