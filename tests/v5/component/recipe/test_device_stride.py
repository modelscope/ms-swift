# Copyright (c) ModelScope Contributors. All rights reserved.
"""nproc_per_node is the per-node device stride read from the Ray cluster, not the global rank span;
ResourceManager maps ranks via rank//stride, so a span wider than a node's devices misplaces ranks."""

import pytest

from twinkle.infra._ray.resource_manager import ResourceManager


def _nodes(*counts, dead=()):
    return [{'Alive': index not in dead, 'Resources': {'GPU': count}} for index, count in enumerate(counts)]


@pytest.mark.parametrize(
    'span,nodes,expected',
    [
        (3, _nodes(4), 3),  # span-fits: minimal reservation, all ranks on node 0
        (4, _nodes(4), 4),  # span-equals
        (5, _nodes(4), 4),  # span-overflows: honest per-node stride, not the misleading span
        (1, _nodes(8), 1),  # span1
        (9, _nodes(8, 4), 8),  # heterogeneous cluster: the largest per-node count
        (5, _nodes(8, 4, dead=(0, )), 4),  # only alive nodes count
    ])
def test_stride_is_min_of_span_and_cluster_per_node(span, nodes, expected):
    assert ResourceManager.infer_nproc_per_node('GPU', span, nodes) == expected


def test_no_device_node_fails_loudly():
    with pytest.raises(ValueError, match='no alive node of the Ray cluster reports a GPU'):
        ResourceManager.infer_nproc_per_node('GPU', 3, _nodes(0))
