# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reference-model layout helpers shared by the RL recipes."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from swift.dev.config import DistributedConfig, RLConfig


def ref_parallel_spec(rl_config: 'RLConfig', distributed_config: 'DistributedConfig') -> Optional[str]:
    """The reference layout; a synced reference inherits the policy layout when unset."""
    if not rl_config.sync_ref_model:
        return rl_config.ref_parallel_spec
    return rl_config.ref_parallel_spec or distributed_config.layout_spec


def reference_layout(rl_config: 'RLConfig', distributed_config: 'DistributedConfig', *,
                     colocate: bool) -> tuple[Optional[str], int]:
    """``(parallel_spec, group_size)`` of a separately built reference.

    Unset ``ref_parallel_spec`` means one rank of its own, except under ``colocate`` where its
    group overlays the trainer's cards and must span all of them. A served reference (``remote``)
    plans no local DeviceGroup.
    """
    spec = ref_parallel_spec(rl_config, distributed_config)
    if distributed_config.mode == 'remote':
        return spec, 1
    if not colocate:
        if spec is None:
            return None, 1
        from twinkle import DeviceMesh

        return spec, DeviceMesh.from_spec(spec).mesh.size
    if spec is None:
        return distributed_config.replica_spec, distributed_config.world_size
    from twinkle import DeviceMesh

    ranks = DeviceMesh.from_spec(spec).mesh.size
    if ranks != distributed_config.world_size:
        raise ValueError(f'ref_parallel_spec={spec!r} spans {ranks} ranks, but under --sampler_mode colocate '
                         f'the reference shares the trainer\'s {distributed_config.world_size} cards. Write a '
                         'layout that spans all of them, leave it unset to take the trainer\'s, or drop colocate '
                         'to give the reference a group of its own.')
    return spec, distributed_config.world_size
