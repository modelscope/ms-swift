# Copyright (c) ModelScope Contributors. All rights reserved.
"""A spec-less auxiliary must build a SINGLE-RANK mesh (the planner's `mesh.world_size if mesh else 1`);
a wider mesh over one worker passes slice_dp's tiling check but silently drops half the batch."""

import pytest

from swift.dev.recipe.utils import auxiliary_mesh
from twinkle import DeviceMesh
from twinkle.infra.dispatch import _dispatch_args


@pytest.mark.parametrize('spec,meshes,expected', [
    (None, {
        'critic': None
    }, 1),
    (None, {}, 1),
    (None, None, 1),
    ('dp2', {}, 2),
    ('dp2', {
        'critic': None
    }, 2),
])
def test_spec_less_auxiliary_is_single_rank(spec, meshes, expected):
    assert auxiliary_mesh('critic', spec, meshes).world_size == expected


def test_a_planned_mesh_is_returned_unchanged():
    planned = DeviceMesh.from_spec('dp2')
    assert auxiliary_mesh('critic', None, {'critic': planned}) is planned


@pytest.mark.parametrize('world_size,expected_rows', [(1, 512), (2, 256)])
def test_one_worker_slice_dp_covers_only_its_mesh(world_size, expected_rows):
    """The wire consequence: a 2-rank mesh over 1 worker passes the tiling check and drops half."""
    mesh = DeviceMesh.from_sizes(world_size=world_size, dp_size=world_size)
    rows = list(range(512))
    plan = _dispatch_args(['w0'], 'slice_dp', 'all', mesh, (rows, ), {})
    assert len(plan) == 1
    assert len(plan[0][1][0]) == expected_rows


def test_the_fixed_mesh_dispatches_the_whole_batch():
    mesh = auxiliary_mesh('critic', None, {'critic': None})
    plan = _dispatch_args(['w0'], 'slice_dp', 'all', mesh, (list(range(512)), ), {})
    assert plan[0][1][0] == list(range(512))
