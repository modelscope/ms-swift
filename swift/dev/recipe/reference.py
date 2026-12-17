# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reference-model placement and construction shared by every RL recipe."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

from swift.dev.config import PREFERENCE_RL_TYPES
from swift.dev.config.adapter_config import has_adapter
from swift.dev.config.rl_config import RL_TYPES_USING_REF_MODEL
from swift.dev.recipe.utils import REF_GROUP

if TYPE_CHECKING:
    from swift.dev.config import (DistributedConfig, MegatronConfig, ModelConfig, MoEConfig, RLConfig, RolloutConfig,
                                  TemplateConfig, TrainConfig, TunerConfig)
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.template import Template

_PREFERENCE_REF_TYPES = RL_TYPES_USING_REF_MODEL & PREFERENCE_RL_TYPES


def ref_parallel_spec(rl_config: 'RLConfig', distributed_config: 'DistributedConfig') -> Optional[str]:
    """The reference layout; a synced reference inherits the policy layout when unset."""
    if not rl_config.sync_ref_model:
        return rl_config.ref_parallel_spec
    return rl_config.ref_parallel_spec or distributed_config.layout_spec


@dataclass(frozen=True)
class ReferencePlan:
    """Where the reference comes from and how many ranks it occupies."""

    mode: Literal['none', 'shared', 'separate']
    model_id: Optional[str] = None
    group_name: str = REF_GROUP
    parallel_spec: Optional[str] = None
    group_size: int = 0
    colocate: bool = False
    adapters: tuple = ()
    model_type: Optional[str] = None
    model_revision: Optional[str] = None

    @classmethod
    def for_preference(
        cls,
        rl_config: 'RLConfig',
        tuner_config: Optional['TunerConfig'],
        distributed_config: 'DistributedConfig',
        rollout_config: Optional['RolloutConfig'] = None,
    ) -> 'ReferencePlan':
        colocate = rollout_config is not None and rollout_config.sampler_mode == 'colocate'
        if rl_config.rl_type not in _PREFERENCE_REF_TYPES or rl_config.reference_free:
            return cls(mode='none', colocate=colocate)
        if has_adapter(tuner_config) and not rl_config.ref_adapters:
            return cls(mode='shared', colocate=colocate)
        spec = rl_config.ref_parallel_spec
        if spec is None:
            spec = distributed_config.replica_spec if colocate and distributed_config.mode != 'remote' else None
        elif colocate and distributed_config.mode != 'remote':
            from twinkle import DeviceMesh

            ranks = DeviceMesh.from_spec(spec).mesh.size
            if ranks != distributed_config.world_size:
                raise ValueError(
                    f'ref_parallel_spec={spec!r} spans {ranks} ranks, but under --sampler_mode colocate '
                    f'the reference shares the trainer\'s {distributed_config.world_size} cards. Write a '
                    'layout that spans all of them, leave it unset to take the trainer\'s, or drop colocate '
                    'to give the reference a group of its own.')
        if distributed_config.mode == 'remote':
            group_size = 1
        elif colocate:
            group_size = distributed_config.world_size
        elif spec is None:
            group_size = 1
        else:
            from twinkle import DeviceMesh

            group_size = DeviceMesh.from_spec(spec).mesh.size
        return cls(
            mode='separate',
            model_id=rl_config.ref_model,
            parallel_spec=spec,
            group_size=group_size,
            colocate=colocate,
            adapters=tuple(rl_config.ref_adapters or ()),
            model_type=rl_config.ref_model_type,
            model_revision=rl_config.ref_model_revision)

    @classmethod
    def for_policy(
        cls,
        rl_config: 'RLConfig',
        tuner_config: Optional['TunerConfig'],
        model_config: 'ModelConfig',
        distributed_config: 'DistributedConfig',
        *,
        has_critic: bool,
    ) -> 'ReferencePlan':
        if not (has_critic or (rl_config.beta and rl_config.calculate_KL is not False)):
            return cls(mode='none')
        if has_adapter(tuner_config) and not rl_config.ref_adapters and not rl_config.sync_ref_model:
            return cls(mode='shared')
        model_id = rl_config.ref_model or (model_config.model if has_critic else None)
        if not model_id:
            return cls(mode='none')
        return cls(
            mode='separate',
            model_id=model_id,
            parallel_spec=ref_parallel_spec(rl_config, distributed_config),
            adapters=tuple(rl_config.ref_adapters or ()),
            model_type=rl_config.ref_model_type,
            model_revision=rl_config.ref_model_revision)

    def auxiliary_groups(self) -> tuple:
        if self.mode != 'separate':
            return ()
        return ((self.group_name, self.group_size, self.colocate), )

    def build(
        self,
        *,
        template: 'Template',
        model_config: 'ModelConfig',
        distributed_config: 'DistributedConfig',
        policy_model: 'TrainingModel',
        template_config: Optional['TemplateConfig'] = None,
        megatron_config: Optional['MegatronConfig'] = None,
        moe_config: Optional['MoEConfig'] = None,
        train_config: Optional['TrainConfig'] = None,
        device_mesh=None,
    ) -> Optional['TrainingModel']:
        if self.mode == 'none':
            return None
        if self.mode == 'shared':
            return policy_model
        if self.model_id is None:
            raise ValueError('A separate reference requires an explicit --ref_model, or a platform default derived '
                             'from the policy model; pass --ref_model explicitly if config processing was bypassed.')
        from swift.dev.builder import build_ref_model

        if device_mesh is None and self.parallel_spec is not None:
            from twinkle import DeviceMesh

            device_mesh = DeviceMesh.from_spec(self.parallel_spec)
        return build_ref_model(
            name=self.group_name,
            model_id=self.model_id,
            model_config=model_config,
            template=template,
            template_config=template_config,
            distributed_config=distributed_config,
            device_mesh=device_mesh,
            parallel_spec=self.parallel_spec,
            adapters=self.adapters,
            model_type=self.model_type,
            model_revision=self.model_revision,
            megatron_config=megatron_config,
            moe_config=moe_config,
            train_config=train_config,
        )
