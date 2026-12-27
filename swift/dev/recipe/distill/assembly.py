# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from swift.dev.config.adapter_config import has_adapter
from swift.dev.config.distributed_config import resolve_role_fsdp
from swift.dev.config.process import effective_temperature
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.preparation import prepare_training_model
from swift.dev.recipe.resources import DistillResources
from swift.dev.recipe.utils import build_rl_sampler
from swift.dev.template.conventions import PROMPT_INPUT_KEYS

if TYPE_CHECKING:
    from twinkle import DeviceMesh
    from twinkle.dataloader import DataLoader
    from twinkle_agentic.async_rl import StreamingDriver
    from twinkle_agentic.async_rl.cluster_adapter import RLResourcePlan

    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.template import Template


def distill_off_policy_rows(rows: Any) -> Any:
    """The off-policy dataset rows that carry their own assistant completion, as a filtered view."""

    def _has_completion(row: Dict[str, Any]) -> bool:
        messages = row.get('messages') if isinstance(row, dict) else None
        return bool(messages) and messages[-1].get('role') == 'assistant'

    if isinstance(rows, (list, tuple)):
        return [row for row in rows if _has_completion(row)]
    return rows.filter(_has_completion, load_from_cache_file=False)


def distill_encode_row(template: Any, tag_key: str = 'dataset') -> Callable[..., Dict[str, Any]]:
    """Per-row encoder of the off-policy stream: one completion row -> one trainable feature."""
    from twinkle.data_format import attach_user_data, ground_truth, pack_value

    def encode(row: Dict[str, Any], return_length: bool = False) -> Dict[str, Any]:
        encoded = dict(template.encode(row))
        for key in PROMPT_INPUT_KEYS:
            if row.get(key) is not None:
                encoded.setdefault(key, copy.deepcopy(row[key]))
        encoded['messages'] = copy.deepcopy(row['messages'])
        teacher_prompt = ground_truth(row, 'teacher_prompt')
        if teacher_prompt is not None:
            encoded = attach_user_data(encoded, teacher_prompt=pack_value(teacher_prompt))
        teacher_images = ground_truth(row, 'teacher_images')
        if teacher_images is not None:
            encoded = attach_user_data(encoded, teacher_images=pack_value(teacher_images))
        if row.get(tag_key) is not None:
            encoded[tag_key] = row[tag_key]
        return encoded

    return encode


def distill_sampling_params(rl_config: Any, generation_config: Any) -> Dict[str, Any]:
    """SamplingParams for on-policy GKD, sharing the loss's generation temperature."""
    from swift.dev.builder.streaming import rollout_sampling_params

    return rollout_sampling_params(
        rl_config.max_completion_length, generation_config, temperature=effective_temperature(generation_config))


def distill_group_requests(configs: RecipeConfigs) -> List[tuple]:
    from swift.dev.builder.teacher import teacher_group_requests

    return teacher_group_requests(configs)


def initialize_distill_cluster(
    configs: RecipeConfigs,
    *,
    template: Template,
    max_steps: int,
    batch_size: int,
    resource_plan: Optional[RLResourcePlan] = None,
    auxiliary_meshes: Optional[Dict[str, Optional[DeviceMesh]]] = None,
) -> DistillResources:
    """Assemble the policy, student rollout and shared teacher cluster against the resolved budget."""
    model_config = configs.model
    template_config = configs.template
    train_config = configs.train
    distributed_config = configs.distributed
    checkpoint_config = configs.checkpoint
    rollout_config = configs.rollout
    rl_config = configs.rl
    generation_config = configs.generation
    assert rl_config is not None and rollout_config is not None
    from twinkle.processor import PrivilegedView

    from swift.dev.builder import build_dp_mesh
    from swift.dev.builder.streaming import CONTROL_GROUP, build_rollout, effective_colocate, inflight_rows
    from swift.dev.builder.teacher import build_teacher_cluster
    from swift.dev.loss import configure_rl_loss

    sp = template_config.sequence_parallel_size
    remote_run = distributed_config.mode == 'remote'
    sp_mesh = None if remote_run or (distributed_config.mode == 'ray' and sp <= 1) else build_dp_mesh(
        distributed_config, sp)
    build_config = model_config
    resume = checkpoint_config.resume_from_checkpoint if checkpoint_config is not None else None
    if resume and not has_adapter(configs.tuner) and distributed_config.mode != 'remote':
        build_config = copy.deepcopy(model_config)
        build_config.model = resume
    model = prepare_training_model(
        configs,
        template,
        num_training_steps=max_steps,
        device_mesh=sp_mesh,
        parameter_dtype=rl_config.actor_param_dtype,
        configure_loss=lambda model: configure_rl_loss(model, rl_config, generation_config),
        build_config=build_config,
    )
    colocate = effective_colocate(rollout_config, resource_plan)
    sampler = build_rl_sampler(
        model_config=model_config,
        rollout_config=rollout_config,
        template=template,
        resource_plan=resource_plan,
        colocate=colocate,
        enable_sampling_replay=rl_config.enable_sampling_replay,
        router_replay_mode=rl_config.router_replay_mode,
        distributed_config=distributed_config,
        template_config=template_config,
        tuner_config=configs.tuner,
    )
    from swift.dev.recipe.online import build_policy_stream

    engine, adapter = build_policy_stream(
        model, sampler, rollout_config, distributed_config, resource_plan, colocate=colocate)
    params = distill_sampling_params(rl_config, generation_config)
    rollout = build_rollout(
        sampler,
        template,
        rollout_config,
        sampling_params=params,
        remote=not remote_run,
        inflight=inflight_rows(rollout_config, batch_size, max(1, rl_config.num_generations)),
        seed=train_config.seed,
    )
    privileged = PrivilegedView(template=template, remote_group=None if remote_run else CONTROL_GROUP)
    teacher_fsdp, teacher_fsdp_config = resolve_role_fsdp(
        rl_config.teacher_fsdp, distributed_config, deepspeed=rl_config.teacher_deepspeed)
    teacher = build_teacher_cluster(
        configs,
        template=template,
        model=model,
        sampler=sampler,
        auxiliary_meshes=auxiliary_meshes,
        privileged=privileged,
        colocate=colocate,
        fsdp=teacher_fsdp,
        fsdp_config=teacher_fsdp_config,
    )
    if teacher is None:
        raise ValueError('GKD requires a teacher_model or a dynamic self-teacher.')
    return DistillResources(
        model=model,
        sampler=sampler,
        rollout=rollout,
        engine=engine,
        adapter=adapter,
        teacher=teacher,
        privileged=privileged,
        sampling_params=params,
        colocate=colocate,
    )


def build_distill_driver(
    configs: RecipeConfigs,
    *,
    cluster: DistillResources,
    prompt_dataloader: DataLoader,
    batch_size: int,
    num_train_epochs: float,
    max_steps: Optional[int],
) -> StreamingDriver:
    """Assemble twinkle's StreamingDriver over the cluster for the on-policy updates."""
    rl_config = configs.rl
    rollout_config = configs.rollout
    from swift.dev.builder.streaming import build_streaming_driver

    return build_streaming_driver(
        dataloader=prompt_dataloader,
        rollout=cluster.rollout,
        rollout_config=rollout_config,
        batch_size=batch_size,
        num_generations=max(1, rl_config.num_generations),
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        checkpoint_manager=cluster.engine,
        cluster_adapter=cluster.adapter,
        remote=True,
    )
