# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reference-model layout and assembly helpers shared by the RL recipes."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from swift.dev.config import PREFERENCE_RL_TYPES
from swift.dev.config.adapter_config import has_adapter

if TYPE_CHECKING:
    from swift.dev.recipe.configs import RecipeConfigs


def reference_parallel_spec(configs: 'RecipeConfigs') -> Optional[str]:
    """The reference layout; a synced reference inherits the policy layout when unset."""
    rl_config, distributed_config = configs.rl, configs.distributed
    assert rl_config is not None
    if not rl_config.sync_ref_model:
        return rl_config.ref_parallel_spec
    return rl_config.ref_parallel_spec or distributed_config.layout_spec


def uses_shared_reference(configs: 'RecipeConfigs') -> bool:
    """Whether the reference forward lane reuses the policy weights with its adapter disabled."""
    rl = configs.rl
    assert rl is not None
    return has_adapter(configs.tuner) and not rl.ref_adapters and not rl.sync_ref_model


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
    spec = reference_parallel_spec(configs)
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


def build_reference(configs: 'RecipeConfigs', template: Any, *, model_id: Optional[str], device_mesh: Any,
                    parallel_spec: Optional[str]):
    """Build the frozen reference model shared by the policy and preference recipes."""
    from swift.dev.builder import build_ref_model
    from swift.dev.config.distributed_config import resolve_role_fsdp
    from swift.dev.recipe.utils import REF_GROUP

    rl_config = configs.rl
    assert rl_config is not None
    ref_fsdp, ref_fsdp_config = resolve_role_fsdp(rl_config.ref_fsdp, configs.distributed)
    return build_ref_model(
        name=REF_GROUP,
        model_id=model_id,
        model_config=configs.model,
        template=template,
        template_config=configs.template,
        distributed_config=configs.distributed,
        device_mesh=device_mesh,
        parallel_spec=parallel_spec,
        fsdp=ref_fsdp,
        fsdp_config=ref_fsdp_config,
        adapters=tuple(rl_config.ref_adapters or ()),
        model_type=rl_config.ref_model_type,
        model_revision=rl_config.ref_model_revision,
        megatron_config=configs.megatron,
        moe_config=configs.moe,
        train_config=configs.train,
    )
