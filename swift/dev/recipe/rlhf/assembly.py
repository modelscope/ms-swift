# Copyright (c) ModelScope Contributors. All rights reserved.
# The offline RLHF family's assembly: the preference config -> object stages + the reference.
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from swift.dev.recipe.configs import RecipeConfigs
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.recipe.resources import OfflineResources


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
    from swift.dev.recipe.reference import ReferencePlan
    from swift.dev.recipe.rlhf.encoder import preference_row_transform

    rl_config, tuner_config = configs.rl, configs.tuner
    assert rl_config is not None
    plan = ReferencePlan.for_preference(rl_config, tuner_config, configs.distributed, configs.rollout)
    worker_dpo_collate = rl_config.rl_type == 'dpo' and not configs.dataset.streaming
    cluster = build_offline_objects(
        configs,
        recipe=recipe,
        output_dir=output_dir,
        encode=worker_dpo_collate,
        validate_raw=not worker_dpo_collate,
        row_transform=preference_row_transform if worker_dpo_collate else None,
        encode_mode_override=('lazy' if worker_dpo_collate and not configs.dataset.packing
                              and configs.dataset.lazy_tokenize is None else None),
        template_mode=('kto' if rl_config.rl_type == 'kto' else 'rlhf'),
        auxiliary_groups=plan.auxiliary_groups(),
        forward_task='causal_lm',
        configure_loss=lambda model: configure_rl_loss(model, rl_config),
        configure_metric=lambda model: configure_rl_metrics(model, rl_config),
    )
    reference = plan.build(
        template=cluster.template,
        model_config=configs.model,
        rl_config=rl_config,
        distributed_config=configs.distributed,
        policy_model=cluster.model,
        template_config=configs.template,
        megatron_config=configs.megatron,
        moe_config=configs.moe,
        train_config=configs.train,
    )
    return cluster, reference
