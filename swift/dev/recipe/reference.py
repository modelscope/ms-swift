# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reference-model layout helpers shared by the RL recipes."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from swift.dev.config import PREFERENCE_RL_TYPES

if TYPE_CHECKING:
    from swift.dev.config import DistributedConfig, RLConfig
    from swift.dev.recipe.configs import RecipeConfigs


def ref_parallel_spec(rl_config: 'RLConfig', distributed_config: 'DistributedConfig') -> Optional[str]:
    """The reference layout; a synced reference inherits the policy layout when unset."""
    if not rl_config.sync_ref_model:
        return rl_config.ref_parallel_spec
    return rl_config.ref_parallel_spec or distributed_config.layout_spec


def reference_layout(configs: 'RecipeConfigs') -> tuple[Optional[str], int, bool]:
    """``(parallel_spec, group_size, colocate)`` of a separately built reference.

    Only offline preference runs colocate their reference with the trainer's cards; online policy
    references always keep their own placement. Unset ``ref_parallel_spec`` under ``colocate``
    takes the trainer's layout; a served reference (``remote``) plans no local DeviceGroup.
    """
    rl_config, distributed_config = configs.rl, configs.distributed
    assert rl_config is not None
    colocate = (
        rl_config.rl_type in PREFERENCE_RL_TYPES and configs.rollout is not None
        and configs.rollout.sampler_mode == 'colocate')
    spec = ref_parallel_spec(rl_config, distributed_config)
    if distributed_config.mode == 'remote':
        return spec, 1, colocate
    if not colocate:
        if spec is None:
            return None, 1, False
        from twinkle import DeviceMesh

        return spec, DeviceMesh.from_spec(spec).mesh.size, False
    if spec is None:
        return distributed_config.replica_spec, distributed_config.world_size, True
    from twinkle import DeviceMesh

    ranks = DeviceMesh.from_spec(spec).mesh.size
    if ranks != distributed_config.world_size:
        raise ValueError(f'ref_parallel_spec={spec!r} spans {ranks} ranks, but under --sampler_mode colocate '
                         f'the reference shares the trainer\'s {distributed_config.world_size} cards. Write a '
                         'layout that spans all of them, leave it unset to take the trainer\'s, or drop colocate '
                         'to give the reference a group of its own.')
    return spec, distributed_config.world_size, True
