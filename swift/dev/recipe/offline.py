# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
from functools import partial
from twinkle.processor.tasks import get_task_spec
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from swift.dev.builder import build_dataloaders, build_dp_mesh
from swift.dev.config.adapter_config import has_adapter
from swift.dev.dataset.encoded_dataset import is_pre_encoded_columns
from swift.dev.processor import InputProcessor, input_processor_kwargs
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.preparation import prepare_template, prepare_training_model
from swift.dev.recipe.resources import OfflineResources
from swift.dev.recipe.utils import (initialize_supervised_twinkle, plan_supervised_steps, process_and_validate,
                                    resolve_step_intervals)

if TYPE_CHECKING:
    from swift.dev.recipe.preparation import TrainingModel


def _collate_worker_rows(processor: InputProcessor, rows: list, row_transform: Optional[Callable[[list], list]],
                         precollate_kwargs: Optional[dict]) -> list:
    if not rows:
        raise ValueError('worker collate received an empty batch')
    first = rows[0]
    while isinstance(first, (list, tuple)) and first:
        first = first[0]
    if not is_pre_encoded_columns(first):
        rows = processor.template.batch_encode(rows)
    if row_transform is not None:
        rows = row_transform(rows)
    batches = processor.precollate_rows(rows, **(precollate_kwargs or {}))
    if len(batches) != 1:
        raise ValueError('worker collate expects one micro-batch per data rank')
    return batches[0]


def _collate_in_worker(processor: InputProcessor,
                       inputs: list,
                       data_world_size: int = 1,
                       row_transform: Optional[Callable[[list], list]] = None,
                       precollate_kwargs: Optional[dict] = None) -> list:
    if data_world_size < 1:
        raise ValueError(f'data_world_size must be >= 1, got {data_world_size}')
    flat_preference_rows = row_transform is not None and all(isinstance(row, dict) for row in inputs)
    packed_preference_groups = row_transform is not None and not flat_preference_rows
    if row_transform is not None and len(inputs) % data_world_size:
        if flat_preference_rows:
            detail = f'record count divisible by DP={data_world_size}; got {len(inputs)} records'
        else:
            detail = f'pack group count divisible by DP={data_world_size}; got {len(inputs)} pack groups'
        raise ValueError(f'Preference updates need a {detail}. '
                         'Each rank must receive whole chosen/rejected pairs.')

    def collate(rows):
        return _collate_worker_rows(processor, rows, row_transform, precollate_kwargs)

    if packed_preference_groups:
        # Each packing group is distributed whole to one rank, but all groups assigned to that
        # rank ride in one packed micro-batch instead of one micro-batch per group.
        batches = []
        count, remainder = divmod(len(inputs), data_world_size)
        for rank in range(data_world_size):
            start = rank * count + min(rank, remainder)
            end = (rank + 1) * count + min(rank + 1, remainder)
            batches.append(collate(inputs[start:end]))
        return batches
    if data_world_size == 1:
        return [collate(inputs)]
    batches = []
    count, remainder = divmod(len(inputs), data_world_size)
    for rank in range(data_world_size):
        start = rank * count + min(rank, remainder)
        end = (rank + 1) * count + min(rank + 1, remainder)
        batches.append(collate(inputs[start:end]))
    return batches


def _build_worker_collate(template, template_config, distributed_config, model_config, sp_mesh, data_world_size,
                          row_transform):
    if not get_task_spec(template.task_type).micro_batchable:
        return None
    options = input_processor_kwargs(template, template_config, distributed_config, model_config)
    options['device_mesh'] = sp_mesh
    options['framework'] = 'megatron' if distributed_config.backend == 'megatron' else 'transformers'
    precollate_kwargs = ({
        'attention_mask_type': 'causal'
    } if distributed_config.backend == 'megatron' and template.task_type == 'causal_lm' else None)
    return partial(
        _collate_in_worker,
        InputProcessor(**options),
        data_world_size=data_world_size,
        row_transform=row_transform,
        precollate_kwargs=precollate_kwargs)


def _build_offline_dataloader(configs: RecipeConfigs, template, sp_mesh, *, encode: bool, validate_raw: bool,
                              row_transform):
    model_config, template_config, train_config = configs.model, configs.template, configs.train
    distributed_config = configs.distributed
    collate_fn = None
    worker_collate = row_transform is not None or (encode and getattr(template, 'task_type', None)
                                                   not in ('reranker', 'generative_reranker'))
    if worker_collate and distributed_config.mode != 'remote' and not (configs.dataset is not None
                                                                       and configs.dataset.streaming):
        data_world_size = 1
        if distributed_config.mode == 'ray':
            data_mesh = build_dp_mesh(distributed_config, template_config.sequence_parallel_size)
            data_world_size = data_mesh.data_world_size if data_mesh is not None else 1
        collate_fn = _build_worker_collate(template, template_config, distributed_config, model_config, sp_mesh,
                                           data_world_size, row_transform)
    return build_dataloaders(
        configs.dataset,
        template,
        train_config,
        distributed_config,
        template_config=template_config,
        device_mesh=sp_mesh,
        **({
            'encode': False
        } if not encode else {}),
        validate_raw=validate_raw,
        collate_fn=collate_fn,
    )


def build_offline_objects(
    configs: RecipeConfigs,
    *,
    recipe: str,
    configure_loss: Callable[[TrainingModel], None],
    configure_metric: Optional[Callable[[TrainingModel], None]] = None,
    output_dir: str = 'output',
    encode: bool = True,
    validate_raw: bool = False,
    template_mode: Optional[str] = None,
    auxiliary_groups: Sequence[tuple] = (),
    forward_task: Optional[str] = None,
    row_transform: Optional[Callable[[list], list]] = None,
) -> OfflineResources:
    """Resolve data and budget before configuring the trainable model."""
    from twinkle.perf import Perf

    from swift.dev.builder.remote import configure_remote_loss, configure_remote_metric, remote_data_world_size

    model_config, template_config, train_config = configs.model, configs.template, configs.train
    distributed_config, tuner_config, rl_config = configs.distributed, configs.tuner, configs.rl
    remote = distributed_config.mode == 'remote'
    if rl_config is None:
        Perf.initialize({})
    # Derive and validate first: process_configs is what sizes a ray run's DeviceGroup
    # (the trainer's card count), and initialize_supervised_twinkle needs that width to declare it.
    process_and_validate(
        model_config,
        template_config,
        configs.dataset,
        train_config,
        distributed_config,
        configs.checkpoint,
        tuner_config,
        configs.logging,
        configs.quantize,
        configs.megatron,
        configs.moe,
        rl_config=rl_config,
        reward_config=configs.reward,
    )
    if not remote or rl_config is not None:
        initialize_supervised_twinkle(
            distributed_config,
            seed=train_config.seed,
            full_determinism=train_config.full_determinism,
            tf32=train_config.tf32,
            auxiliary_groups=auxiliary_groups,
        )
    task_type = model_config.task_type
    if (rl_config is None and remote and not has_adapter(tuner_config)
            and task_type in ('seq_cls', 'reranker', 'decision')):
        raise ValueError(f'--mode remote with task_type={task_type!r} and no tuner cannot attach the task '
                         'readout head: the server-side head rides the adapter channel. Use --tuner lora, '
                         'or run mode=local/ray for full-parameter task heads.')
    sp = template_config.sequence_parallel_size
    if remote:
        # The server's slice_dp shards by its OWN DP width, so size the client batch by the served
        # DP (queried before the model/adapter exist); the client loader stays unsharded.
        from twinkle import DeviceMesh
        sp_mesh = DeviceMesh.from_sizes(dp_size=remote_data_world_size(model_config, distributed_config))
    else:
        sp_mesh = (None if (distributed_config.mode == 'ray' and sp <= 1) else build_dp_mesh(distributed_config, sp))
    processor, template = prepare_template(
        configs,
        task_type=task_type,
        output_dir=output_dir,
        mode=template_mode,
    )
    dataloader, eval_dataloader = _build_offline_dataloader(
        configs,
        template,
        sp_mesh,
        encode=encode,
        validate_raw=validate_raw,
        row_transform=row_transform,
    )
    steps = plan_supervised_steps(recipe, train_config, dataloader)
    resolve_step_intervals(train_config, configs.checkpoint, steps)
    build_config = model_config
    resume = configs.checkpoint.resume_from_checkpoint if configs.checkpoint is not None else None
    if resume and not has_adapter(tuner_config) and not remote:
        build_config = copy.copy(model_config)
        build_config.model = resume

    def loss(model: TrainingModel) -> None:
        if remote and rl_config is None:
            configure_remote_loss(model, train_config, task_type=task_type, model_config=model_config)
        else:
            configure_loss(model)

    def metric(model: TrainingModel) -> None:
        if remote and rl_config is None:
            configure_remote_metric(model, task_type)
        elif configure_metric is not None:
            configure_metric(model)

    model = prepare_training_model(
        configs,
        template,
        num_training_steps=steps,
        device_mesh=sp_mesh,
        build_config=build_config,
        configure_loss=loss,
        configure_metric=metric,
    )
    if forward_task is None:
        forward_task = template.task_type
    return OfflineResources(
        model=model,
        processor=processor,
        template=template,
        dataloader=dataloader,
        eval_dataloader=eval_dataloader,
        total_opt_steps=steps,
        task_type=task_type,
        forward_task=forward_task,
        input_data_world_size=(1 if distributed_config.mode == 'local' else model.device_mesh.data_world_size),
    )
