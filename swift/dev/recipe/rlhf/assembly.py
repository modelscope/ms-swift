# Copyright (c) ModelScope Contributors. All rights reserved.
# The offline RLHF family's assembly: the preference config -> object stages + the reference.
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from swift.dev.config import PREFERENCE_RL_TYPES
from swift.dev.config.adapter_config import has_adapter
from swift.dev.config.rl_config import RL_TYPES_USING_REF_MODEL
from swift.dev.recipe.reference import reference_layout
from swift.dev.recipe.utils import REF_GROUP

if TYPE_CHECKING:
    from swift.dev.recipe.configs import RecipeConfigs
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.recipe.resources import OfflineResources

#: preference algorithms that consult a frozen reference model (the rest build their own baseline in
#: the loss). The declaration is RL_TYPES_USING_REF_MODEL's, narrowed to what this recipe runs.
_REF_TYPES = RL_TYPES_USING_REF_MODEL & PREFERENCE_RL_TYPES
#: Paired preference rows (chosen/rejected) share the dpo worker encode + collate path.
_PAIRED_TYPES = PREFERENCE_RL_TYPES - {'kto'}


def build_preference_objects(
    configs: RecipeConfigs,
    *,
    recipe: str,
    output_dir: str = 'output',
) -> tuple[OfflineResources, Optional[TrainingModel]]:
    """Build preference data/model objects in the supervised stage order.

    Non-streaming paired preference types encode and collate in DataLoader workers; KTO and
    streaming keep raw rows and encode per update. The full-parameter reference gets its own
    DeviceGroup unless it is colocated.
    """
    from swift.dev.builder import build_ref_model
    from swift.dev.loss import configure_rl_loss, configure_rl_metrics
    from swift.dev.recipe.offline import build_offline_objects
    from swift.dev.recipe.rlhf.encoder import preference_row_transform

    rl_config = configs.rl
    assert rl_config is not None
    worker_collate = rl_config.rl_type in _PAIRED_TYPES and not configs.dataset.streaming
    uses_reference = rl_config.rl_type in _REF_TYPES and not rl_config.reference_free
    shared_reference = has_adapter(configs.tuner) and not rl_config.ref_adapters and not rl_config.sync_ref_model
    separate_reference = uses_reference and not shared_reference
    colocate = configs.rollout is not None and configs.rollout.sampler_mode == 'colocate'
    if separate_reference:
        parallel_spec, group_size = reference_layout(rl_config, configs.distributed, colocate=colocate)
        auxiliary_groups = ((REF_GROUP, group_size, colocate), )
    else:
        parallel_spec, auxiliary_groups = None, ()
    cluster = build_offline_objects(
        configs,
        recipe=recipe,
        output_dir=output_dir,
        encode=worker_collate,
        validate_raw=not worker_collate,
        row_transform=preference_row_transform if worker_collate else None,
        template_mode=('kto' if rl_config.rl_type == 'kto' else 'rlhf'),
        auxiliary_groups=auxiliary_groups,
        forward_task='causal_lm',
        configure_loss=lambda model: configure_rl_loss(model, rl_config),
        configure_metric=lambda model: configure_rl_metrics(model, rl_config),
    )
    reference = None
    if uses_reference:
        if shared_reference:
            reference = cluster.model
        else:
            if rl_config.ref_model is None:
                raise ValueError('dpo/kto full fine-tuning needs a reference model, but RLConfig.ref_model is None. It '
                                 'is normally defaulted to the policy model by process.py::_derive_rl_ref_model; pass '
                                 '--ref_model explicitly if you bypassed config processing.')
            device_mesh = None
            if parallel_spec is not None:
                from twinkle import DeviceMesh

                device_mesh = DeviceMesh.from_spec(parallel_spec)
            reference = build_ref_model(
                name=REF_GROUP,
                model_id=rl_config.ref_model,
                model_config=configs.model,
                template=cluster.template,
                template_config=configs.template,
                distributed_config=configs.distributed,
                device_mesh=device_mesh,
                parallel_spec=parallel_spec,
                adapters=tuple(rl_config.ref_adapters or ()),
                model_type=rl_config.ref_model_type,
                model_revision=rl_config.ref_model_revision,
                megatron_config=configs.megatron,
                moe_config=configs.moe,
                train_config=configs.train,
            )
    return cluster, reference
