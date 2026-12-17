# Copyright (c) ModelScope Contributors. All rights reserved.
"""Preference reference placement and construction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from swift.dev.config import PREFERENCE_RL_TYPES
from swift.dev.config.adapter_config import has_adapter
from swift.dev.config.rl_config import RL_TYPES_USING_REF_MODEL
from swift.dev.recipe.utils import REF_GROUP

if TYPE_CHECKING:
    from swift.dev.config import (DistributedConfig, MegatronConfig, ModelConfig, MoEConfig, RLConfig, RolloutConfig,
                                  TemplateConfig, TrainConfig, TunerConfig)
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.template import Template

_REF_TYPES = RL_TYPES_USING_REF_MODEL & PREFERENCE_RL_TYPES


@dataclass(frozen=True)
class ReferencePlan:
    """Where the reference comes from and how many ranks it occupies."""

    mode: str
    group_name: Optional[str] = None
    parallel_spec: Optional[str] = None
    group_size: int = 0
    colocate: bool = False

    @classmethod
    def from_configs(
        cls,
        rl_config: 'RLConfig',
        tuner_config: Optional['TunerConfig'],
        distributed_config: 'DistributedConfig',
        rollout_config: Optional['RolloutConfig'] = None,
    ) -> 'ReferencePlan':
        colocate = rollout_config is not None and rollout_config.sampler_mode == 'colocate'
        if rl_config.rl_type not in _REF_TYPES or rl_config.reference_free:
            return cls(mode='none', colocate=colocate)
        if has_adapter(tuner_config) and not rl_config.ref_adapters:
            return cls(mode='shared', colocate=colocate)
        spec = rl_config.ref_parallel_spec
        if spec is None:
            parallel_spec = (
                distributed_config.replica_spec if colocate and distributed_config.mode != 'remote' else None)
        else:
            if colocate and distributed_config.mode != 'remote':
                from twinkle import DeviceMesh

                ranks = DeviceMesh.from_spec(spec).mesh.size
                if ranks != distributed_config.world_size:
                    raise ValueError(
                        f'ref_parallel_spec={spec!r} spans {ranks} ranks, but under --sampler_mode colocate '
                        f'the reference shares the trainer\'s {distributed_config.world_size} cards. Write a '
                        'layout that spans all of them, leave it unset to take the trainer\'s, or drop colocate '
                        'to give the reference a group of its own.')
            parallel_spec = spec
        if distributed_config.mode == 'remote':
            group_size = 1
        elif colocate:
            group_size = distributed_config.world_size
        elif parallel_spec is None:
            group_size = 1
        else:
            from twinkle import DeviceMesh

            group_size = DeviceMesh.from_spec(parallel_spec).mesh.size
        return cls(
            mode='separate',
            group_name=REF_GROUP,
            parallel_spec=parallel_spec,
            group_size=group_size,
            colocate=colocate)

    def auxiliary_groups(self) -> tuple:
        if self.mode != 'separate':
            return ()
        return ((self.group_name, self.group_size, self.colocate), )

    def build(
        self,
        *,
        template: 'Template',
        model_config: 'ModelConfig',
        rl_config: 'RLConfig',
        distributed_config: 'DistributedConfig',
        policy_model: 'TrainingModel',
        template_config: Optional['TemplateConfig'] = None,
        megatron_config: Optional['MegatronConfig'] = None,
        moe_config: Optional['MoEConfig'] = None,
        train_config: Optional['TrainConfig'] = None,
    ) -> Optional['TrainingModel']:
        if self.mode == 'none':
            return None
        if self.mode == 'shared':
            return policy_model
        from twinkle import DeviceMesh

        from swift.dev.builder import build_ref_model

        if rl_config.ref_model is None:
            raise ValueError('dpo/kto full fine-tuning needs a reference model, but RLConfig.ref_model is None. It is '
                             'normally defaulted to the policy model by process.py::_derive_rl_ref_model; pass '
                             '--ref_model explicitly if you bypassed config processing.')
        device_mesh = DeviceMesh.from_spec(self.parallel_spec) if self.parallel_spec is not None else None
        return build_ref_model(
            name=self.group_name,
            model_id=rl_config.ref_model,
            model_config=model_config,
            template=template,
            template_config=template_config,
            distributed_config=distributed_config,
            device_mesh=device_mesh,
            parallel_spec=self.parallel_spec,
            adapters=tuple(rl_config.ref_adapters or ()),
            model_type=rl_config.ref_model_type,
            model_revision=rl_config.ref_model_revision,
            megatron_config=megatron_config,
            moe_config=moe_config,
            train_config=train_config,
        )
