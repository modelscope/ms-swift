# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import MappingProxyType

from swift.loss_scale.utils import calculate_loss_scale


@pytest.mark.parametrize(
    'value, expected',
    [
        (0.5, 0.5),
        (2, 2.0),
        (0, 0.0),
        (True, 1.0),
        ([3.0], 3.0),
        ([2], 2.0),
        ((1.5, ), 1.5),
    ],
)
def test_calculate_loss_scale_does_not_mutate_query_loss_scale_map(value, expected):
    query_loss_scale_map = {'hello': value, 'other': 2.0}
    original_type = type(value)

    parts, weights = calculate_loss_scale('hello world', 'response', {}, query_loss_scale_map)

    assert parts == ['response']
    assert weights == [expected]
    assert query_loss_scale_map == {'hello': value, 'other': 2.0}
    assert type(query_loss_scale_map['hello']) is original_type


def test_calculate_loss_scale_reusable_and_readonly_query_map():
    query_loss_scale_map = {'hello': 0.5, 'bye': 2}

    assert calculate_loss_scale('hello world', 'r1', {}, query_loss_scale_map) == (['r1'], [0.5])
    assert calculate_loss_scale('bye now', 'r2', {}, query_loss_scale_map) == (['r2'], [2.0])
    assert query_loss_scale_map == {'hello': 0.5, 'bye': 2}
    assert type(query_loss_scale_map['hello']) is float
    assert type(query_loss_scale_map['bye']) is int

    readonly_map = MappingProxyType({'hello': 0.5})
    assert calculate_loss_scale('hello world', 'r3', {}, readonly_map) == (['r3'], [0.5])


def test_calculate_loss_scale_unmatched_query_falls_through():
    query_loss_scale_map = {'hello': 0.5}
    response_loss_scale_map = {'Action:': [1.0, 2.0]}

    parts, weights = calculate_loss_scale('unrelated', 'Thought: ok\nAction: run', response_loss_scale_map,
                                          query_loss_scale_map)

    assert parts == ['Thought: ok\n', 'Action:', ' run']
    assert weights == [1.0, 1.0, 2.0]
    assert query_loss_scale_map == {'hello': 0.5}
    assert type(query_loss_scale_map['hello']) is float
