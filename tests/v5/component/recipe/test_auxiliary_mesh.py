# Copyright (c) ModelScope Contributors. All rights reserved.

"""0f5b45088 (the PPO critic's own DeviceGroup): a spec-less auxiliary must build with a SINGLE-RANK
mesh, because that is how initialize_rl_devices plans it (`mesh.world_size if mesh else 1`).
auxiliary_mesh used to return None for a spec-less group, _apply_ray_placement then synthesized the
POLICY's DP mesh, and a one-worker critic carrying a two-rank mesh made slice_dp tile stride 2 over
1 worker -- the `stride * length == world_size` check passes, so half the batch was never dispatched.
Observed on the GPU leg: critic worker n_inputs=256 for 512 trajectories, GAE raised
"the 'values' lane of value_out carries 256 rows for 512 trajectories".

PLAN (case | input | expected | kills):
 1 planned-None | spec None, meshes {'critic': None} | world_size 1 | the None passthrough itself
 2 estimate-path | spec None, meshes {} | world_size 1 | re-derivation dropping the single-rank default
 3 no-meshes | spec None, meshes None | world_size 1 | same, via the `(meshes or {})` branch
 4 spec-honored | spec 'dp2', meshes {} | world_size 2 | a blanket 1-rank default ignoring the spec
 5 spec-over-None | spec 'dp2', meshes {'critic': None} | world_size 2 | planned None shadowing the spec
 6 planned-wins | spec None, meshes {'critic': dp2} | that exact object | re-deriving over a planned mesh
 7 dispatch-1rank | 1 worker, world_size 1, 512 rows | 512 dispatched | the fix not reaching the wire
 8 dispatch-2rank | 1 worker, world_size 2, 512 rows | 256 dispatched | documents the silent half-loss

Oracle = the planner's own `mesh.world_size if mesh else 1`, plus twinkle's slice_dp tiling.
Reverse-verify: restore `if mesh is not None or not spec: return mesh` -> cases 1/2/3 RED (None),
case 7 stays GREEN only because it builds its mesh directly; the GPU leg's new_py arm is the
end-to-end reverse-verify (256-for-512 before, whole batch after).
"""

import pytest
from twinkle.infra.dispatch import _dispatch_args

from swift.dev.recipe.utils import auxiliary_mesh
from twinkle import DeviceMesh


@pytest.mark.parametrize('spec,meshes,expected', [
    (None, {'critic': None}, 1),
    (None, {}, 1),
    (None, None, 1),
    ('dp2', {}, 2),
    ('dp2', {'critic': None}, 2),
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
    plan = _dispatch_args(['w0'], 'slice_dp', 'all', mesh, (rows,), {})
    assert len(plan) == 1
    assert len(plan[0][1][0]) == expected_rows


def test_the_fixed_mesh_dispatches_the_whole_batch():
    mesh = auxiliary_mesh('critic', None, {'critic': None})
    plan = _dispatch_args(['w0'], 'slice_dp', 'all', mesh, (list(range(512)),), {})
    assert plan[0][1][0] == list(range(512))
