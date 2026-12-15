# Copyright (c) ModelScope Contributors. All rights reserved.
# The offline RLHF family's assembly: the preference config -> object stages + the reference.
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from swift.dev.config import PREFERENCE_RL_TYPES
from swift.dev.config.adapter_config import has_adapter
from swift.dev.config.rl_config import RL_TYPES_USING_REF_MODEL
from swift.dev.recipe.utils import REF_GROUP
from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.config import (DistributedConfig, MegatronConfig, ModelConfig, MoEConfig, RLConfig, TemplateConfig,
                                  TrainConfig, TunerConfig)
    from swift.dev.recipe.configs import RecipeConfigs
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.recipe.resources import OfflineResources
    from swift.dev.template import Template

logger = get_logger()

#: preference algorithms that consult a frozen reference model (the rest build their own baseline in
#: the loss). The declaration is RL_TYPES_USING_REF_MODEL's, narrowed to what this recipe runs.
_REF_TYPES = RL_TYPES_USING_REF_MODEL & PREFERENCE_RL_TYPES


def _reference_needs_group(rl_config: 'RLConfig', tuner_config: Optional['TunerConfig']) -> bool:
    """Whether the reference build needs its own DeviceGroup (plan and build share this predicate).

    The reference-free types (cpo/orpo/simpo/rm), an explicit ``reference_free`` dpo/kto, and a LoRA
    run without a reference adapter (the shared-weights view) need NO group; only a full-parameter
    frozen copy -- full fine-tuning, or an explicit reference adapter -- is a separate Ray actor.
    """
    if rl_config.rl_type not in _REF_TYPES or rl_config.reference_free:
        return False
    return not (has_adapter(tuner_config) and not rl_config.ref_adapters)


def reference_layout(rl_config: 'RLConfig', distributed_config: 'DistributedConfig', *,
                     colocate: bool) -> Optional[str]:
    """The layout of the separately built reference, or ``None`` for a single-rank / remote build.

    ``ref_parallel_spec`` as written. Unset, the reference is one rank of its own group, except under
    ``colocate`` where the group is the trainer's cards and the reference spans them with one worker
    per rank. A written layout under ``colocate`` has to span exactly those cards: the group cannot
    be resized for it.
    """
    spec = rl_config.ref_parallel_spec
    if spec is None:
        return distributed_config.replica_spec if colocate and distributed_config.mode != 'remote' else None
    if colocate and distributed_config.mode != 'remote':
        from twinkle import DeviceMesh

        ranks = DeviceMesh.from_spec(spec).mesh.size
        if ranks != distributed_config.world_size:
            raise ValueError(f'ref_parallel_spec={spec!r} spans {ranks} ranks, but under --sampler_mode colocate '
                             f'the reference shares the trainer\'s {distributed_config.world_size} cards. Write a '
                             'layout that spans all of them, leave it unset to take the trainer\'s, or drop colocate '
                             'to give the reference a group of its own.')
    return spec


def reference_group_size(rl_config: 'RLConfig', distributed_config: 'DistributedConfig', *, colocate: bool) -> int:
    """Rank count of the reference's DeviceGroup: the trainer's cards under colocate, else its own
    layout's (one rank when unset; remote plans no group)."""
    if distributed_config.mode == 'remote':
        return 1
    if colocate:
        return distributed_config.world_size
    spec = rl_config.ref_parallel_spec
    if spec is None:
        return 1
    from twinkle import DeviceMesh

    return DeviceMesh.from_spec(spec).mesh.size


def _build_reference(
    template: 'Template',
    model_config: 'ModelConfig',
    rl_config: 'RLConfig',
    tuner_config: Optional['TunerConfig'],
    distributed_config: 'DistributedConfig',
    model: TrainingModel,
    *,
    remote_group: Optional[str],
    colocate: bool = False,
    template_config: Optional['TemplateConfig'] = None,
    megatron_config: Optional['MegatronConfig'] = None,
    moe_config: Optional['MoEConfig'] = None,
    train_config: Optional['TrainConfig'] = None,
) -> Optional[TrainingModel]:
    """The frozen reference the encoder probes for ref-logps, or None for the reference-free types.

    LoRA without a reference adapter returns the POLICY itself -- the encoder derives
    ``disable_lora`` from that identity (the same shared-weights view the online recipes use). Full
    fine-tuning, or an explicit reference adapter, builds a separate frozen copy on the
    ``remote_group`` DeviceGroup the caller planned via the SAME predicate, so the two cannot drift.
    Under ``colocate`` that group is the trainer's own cards and the reference spans every rank; on
    a group of its own its layout is ``ref_parallel_spec`` (one rank when unset).
    """
    if rl_config.rl_type not in _REF_TYPES or rl_config.reference_free:
        # Reference-free dpo/kto: DPOLoss.reference_free anchors on the policy alone; wired in
        # lockstep with configure_rl_loss forwarding ``reference_free`` to the loss.
        return None
    from swift.dev.builder import build_ref_model

    if has_adapter(tuner_config) and not rl_config.ref_adapters:
        return model
    if rl_config.ref_model is None:
        raise ValueError('dpo/kto full fine-tuning needs a reference model, but RLConfig.ref_model is None. It is '
                         'normally defaulted to the policy model by process.py::_derive_rl_ref_model; pass '
                         '--ref_model explicitly if you bypassed config processing.')
    if remote_group is None and distributed_config.mode != 'remote':
        raise ValueError('A full-parameter frozen reference must be built on its own DeviceGroup, but '
                         'remote_group is None: _reference_needs_group planned no group for it -- the '
                         'plan and the build have drifted.')
    parallel_spec = reference_layout(rl_config, distributed_config, colocate=colocate)
    # mode='remote': the reference is another served-model handle (no DeviceGroup to plan).
    from twinkle import DeviceMesh

    device_mesh = DeviceMesh.from_spec(parallel_spec) if parallel_spec is not None else None
    return build_ref_model(
        name=remote_group,
        model_id=rl_config.ref_model,
        model_config=model_config,
        template=template,
        template_config=template_config,
        distributed_config=distributed_config,
        device_mesh=device_mesh,
        parallel_spec=parallel_spec,
        adapters=tuple(rl_config.ref_adapters or ()),
        model_type=rl_config.ref_model_type,
        model_revision=rl_config.ref_model_revision,
        megatron_config=megatron_config,
        moe_config=moe_config,
        train_config=train_config,
    )


def build_preference_objects(
    configs: RecipeConfigs,
    *,
    recipe: str,
    output_dir: str = 'output',
) -> tuple[OfflineResources, Optional[TrainingModel]]:
    """Build preference data/model objects in the supervised stage order.

    Non-streaming DPO encodes and collates before the actor; other preference types keep raw rows and
    encode per update. The full-parameter reference gets its own DeviceGroup unless it is colocated.
    """
    from swift.dev.loss import configure_rl_loss, configure_rl_metrics
    from swift.dev.recipe.offline import build_offline_objects
    from swift.dev.recipe.rlhf.encoder import preference_row_transform

    model_config, template_config, distributed_config = configs.model, configs.template, configs.distributed
    rl_config, tuner_config = configs.rl, configs.tuner
    assert rl_config is not None
    worker_dpo_collate = rl_config.rl_type == 'dpo' and not configs.dataset.streaming
    if rl_config.rl_type == 'dpo' and configs.dataset.streaming and configs.dataset.packing:
        raise NotImplementedError('DPO does not support streaming packing; use a map-style dataset or disable packing.')
    if worker_dpo_collate and not configs.dataset.packing and configs.dataset.lazy_tokenize is None:
        configs.dataset.lazy_tokenize = True
    ref_remote_group = REF_GROUP if _reference_needs_group(rl_config, tuner_config) else None
    # --sampler_mode colocate shares the trainer's cards with the frozen reference, as it does with
    # the online recipes' auxiliaries: one card then holds a full-parameter run.
    colocate = configs.rollout is not None and configs.rollout.sampler_mode == 'colocate'
    cluster = build_offline_objects(
        configs,
        recipe=recipe,
        output_dir=output_dir,
        # Non-streaming DPO encodes and collates before the actor; streaming keeps raw rows.
        encode=worker_dpo_collate,
        # A lazy encoder raises inside MapRetryDataset, which substitutes the over-length row.
        validate_raw=not worker_dpo_collate,
        row_transform=preference_row_transform if worker_dpo_collate else None,
        template_mode=('kto' if rl_config.rl_type == 'kto' else 'rlhf'),
        auxiliary_groups=(() if ref_remote_group is None else
                          ((ref_remote_group, reference_group_size(rl_config, distributed_config, colocate=colocate),
                            colocate), )),
        forward_task='causal_lm',
        configure_loss=lambda model: configure_rl_loss(model, rl_config),
        configure_metric=lambda model: configure_rl_metrics(model, rl_config),
    )
    reference = _build_reference(
        cluster.template,
        model_config,
        rl_config,
        tuner_config,
        distributed_config,
        cluster.model,
        remote_group=ref_remote_group,
        colocate=colocate,
        template_config=template_config,
        megatron_config=configs.megatron,
        moe_config=configs.moe,
        train_config=configs.train,
    )
    return cluster, reference
