# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Optional

from swift.dev.config.adapter_config import has_adapter
from swift.dev.config.distributed_config import is_role_fsdp_disabled, resolve_role_fsdp
from swift.dev.config.process import effective_temperature, normalize_advantage_estimator, normalize_rl_type
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import build_policy_stream
from swift.dev.recipe.preparation import prepare_training_model
from swift.dev.recipe.resources import PolicyResources
from swift.dev.recipe.utils import CRITIC_GROUP, REF_GROUP, auxiliary_mesh, build_rl_sampler, resolve_reward_scorers

if TYPE_CHECKING:
    from twinkle import DeviceMesh
    from twinkle.advantage.base import Advantage
    from twinkle_agentic.async_rl.cluster_adapter import RLResourcePlan

    from swift.dev.config import RewardConfig, RLConfig
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.template import Template


def needs_critic(rl: RLConfig) -> bool:
    normalize_advantage_estimator(rl)
    return rl.advantage_estimator == 'gae'


def ref_parallel_spec(rl: RLConfig, configs: RecipeConfigs) -> Optional[str]:
    """The reference model's layout.

    A frozen reference is laid out as written (None = one rank). Under --sync_ref_model the reference
    is kept in step with the policy weight for weight, so it has to share the policy's sharding:
    None inherits the policy's layout, and a written one has to describe the same one (validate).
    """
    if not rl.sync_ref_model:
        return rl.ref_parallel_spec
    return rl.ref_parallel_spec or configs.distributed.layout_spec


def policy_group_requests(configs: RecipeConfigs) -> list[tuple]:
    from swift.dev.builder.teacher import teacher_group_requests
    from swift.dev.reward.scorer import split_channel

    rl, reward = configs.rl, configs.reward
    assert rl is not None and reward is not None
    normalize_rl_type(rl)
    requests = []
    disable = has_adapter(configs.tuner) and not rl.ref_adapters and not rl.sync_ref_model
    if needs_critic(rl):
        requests.append((CRITIC_GROUP, rl.critic_parallel_spec))
    if needs_critic(rl) or (rl.beta and rl.calculate_KL is not False):
        if not disable and (rl.ref_model or needs_critic(rl)):
            requests.append((REF_GROUP, ref_parallel_spec(rl, configs)))
    requests.extend(teacher_group_requests(configs))
    requests.extend((f'reward_{i}', reward.orm_parallel_spec) for i in range(len(split_channel(list(reward.orm))[1])))
    # One ``prm_<i>`` group per PRM MODEL, like the ``reward_<i>`` groups above.
    for index in range(len(split_channel(list(reward.prm))[1])):
        requests.append((f'prm_{index}', reward.prm_parallel_spec))
    return requests


def build_advantage(rl: RLConfig,
                    reward: RewardConfig,
                    *,
                    use_prm: bool,
                    has_teacher: bool,
                    remote_group=None) -> Advantage:
    from twinkle.advantage import ESTIMATORS, GAEAdvantage

    normalize_rl_type(rl)
    common = dict(env_reward_weight=reward.env_reward_weight)
    if use_prm:
        common.update(use_prm=True, prm_orm_mix=reward.prm_orm_mix, prm_weights=reward.prm_weights)
    if remote_group is not None:
        common['remote_group'] = remote_group
    if needs_critic(rl):
        options = dict(
            kl_kind='k1',
            gamma=rl.gamma,
            gae_lambda=rl.lam,
            gae_lambda_alpha=rl.lam_alpha,
            normalize=rl.whiten_rewards,
            kl_coef=rl.kl_coef,
            **common,
        )
        if has_teacher or rl.rollout_importance_sampling_mode or rl.log_rollout_offpolicy_metrics:
            from .signals import PolicyGAE

            return PolicyGAE(rl, **options)
        return GAEAdvantage(**options)
    options = dict(
        num_generations=rl.num_generations,
        reward_weights=reward.orm_weights,
        scale_rewards=rl.scale_rewards or 'group',
        beta=float(rl.beta or 0.0),
        kl_in_reward=bool(rl.kl_in_reward and rl.beta),
        sdar_loss_coef=rl.sdar_loss_coef,
        rollout_importance_sampling_mode=rl.rollout_importance_sampling_mode,
        log_rollout_offpolicy_metrics=rl.log_rollout_offpolicy_metrics,
        segment_discount=rl.segment_discount,
        **common,
    )
    if rl.advantage_estimator == 'gpg':
        options['f_norm'] = rl.f_norm
    if rl.advantage_reweight == 'rlsd':
        options.update(
            teacher_reweight='rlsd',
            rlsd_lambda=rl.rlsd_lambda,
            rlsd_lambda_warmup_steps=rl.rlsd_lambda_warmup_steps,
            rlsd_lambda_decay_steps=rl.rlsd_lambda_decay_steps,
            rlsd_reweight_clip_range=rl.rlsd_reweight_clip_range,
            rlsd_negative_only=rl.rlsd_negative_only,
        )
    elif has_teacher and not use_prm and rl.sdar_loss_coef <= 0:
        options.update(teacher_reweight='expand', teacher_kl_coef=rl.teacher_kl_coef)
    return ESTIMATORS[rl.advantage_estimator](**options)


def build_critic(configs: RecipeConfigs,
                 template: Template,
                 max_steps: int,
                 *,
                 device_mesh: Optional['DeviceMesh'] = None) -> TrainingModel:
    from swift.dev.builder import build_model
    from swift.dev.builder.model import derive_model_config
    from swift.dev.builder.optimizer import configure_optimizer
    from swift.dev.loss import configure_ppo_value_loss, configure_ppo_value_metric
    from swift.dev.processor import InputProcessor, input_processor_kwargs
    from swift.dev.reward.scorer import split_channel

    rl = configs.rl
    assert rl is not None and configs.reward is not None
    orm_models = split_channel(list(configs.reward.orm))[1]
    # The critic keeps the policy's checkpoint when no ORM model seeds it: the copy then keeps the
    # policy's portable id too (repointing it at the resolved snapshot dir would match no family).
    value_config = derive_model_config(configs.model, model=orm_models[0] if orm_models else None)
    value_config.task_type, value_config.num_labels = 'seq_cls', 1
    value_dist = configs.distributed
    # A LoRA policy gets a LoRA critic: the value head rides modules_to_save (fully trainable)
    # while the frozen backbone needs no fp32 buffers; remote attaches its own adapter below.
    value_tuner = None
    critic_train = configs.train
    if configs.distributed.mode == 'remote':
        from peft import LoraConfig

        from swift.dev.builder.adapter import _lora_common_kwargs
        from swift.dev.builder.remote import build_remote_model, configure_remote_processor

        if not has_adapter(configs.tuner) or configs.tuner.tuner != 'lora':
            raise ValueError('A remote critic requires tuner=lora to attach its value head.')
        value = build_remote_model(value_config, configs.distributed)
        value.add_adapter_to_model(
            'default',
            LoraConfig(**_lora_common_kwargs(configs.tuner, task_type=None)),
            task='seq_cls',
            num_labels=1,
            gradient_accumulation_steps=configs.train.gradient_accumulation_steps,
        )
        configure_remote_processor(value, configs.template, value_config, configs.distributed)
    else:
        # The critic builds with its OWN placement (critic_parallel_spec), not the policy's: a
        # world-1 critic given the policy's dp=N mesh would create groups outside its process group.
        critic_world = device_mesh.world_size if device_mesh is not None else 1
        value_dist = copy.copy(configs.distributed)
        value_dist.parallel_spec = rl.critic_parallel_spec or f'dp{critic_world}'
        # The critic is a trainable model on build_model, so it takes the same resolved FSDP
        # selection as any other role; an explicit critic_fsdp overrides the trainer's engine.
        value_dist.fsdp, value_dist.fsdp_config = resolve_role_fsdp(rl.critic_fsdp, configs.distributed)
        if rl.critic_fsdp is not None and not is_role_fsdp_disabled(rl.critic_fsdp):
            value_dist.deepspeed = None
        # The per-axis knobs still describe the policy; other readers (processor padding width,
        # DeepSpeed batch size) consult them, so spell the critic's layout there too.
        from twinkle import DeviceMesh

        axes = DeviceMesh.parse_spec(value_dist.parallel_spec)
        value_dist.tensor_model_parallel_size = axes.get('tp_size', 1)
        value_dist.pipeline_model_parallel_size = axes.get('pp_size', 1)
        value_dist.context_parallel_size = axes.get('cp_size', 1)
        value_dist.expert_model_parallel_size = axes.get('ep_size', 1)
        value_dist.sequence_parallel = bool(axes.get('sequence_parallel', False))
        if has_adapter(configs.tuner) and configs.tuner.tuner == 'lora':
            value_tuner = configs.tuner
        # Critic storage dtype reuses --actor_param_dtype: under megatron a half dtype keeps fp16
        # master params + bf16 grads + precision-aware Adam state, halving the optimizer buffer.
        actor_dtype = getattr(rl, 'actor_param_dtype', 'float32')
        critic_train = configs.train
        if actor_dtype != 'float32' and value_dist.is_megatron:
            critic_train = copy.copy(configs.train)
            critic_train.main_params_dtype = 'fp16'
            critic_train.main_grads_dtype = 'bf16'
            critic_train.use_precision_aware_optimizer = True
            # exp_avg_dtype / exp_avg_sq_dtype keep what configs.train carries, so the caller
            # controls the precision-aware Adam-state precision.
        value = build_model(
            value_config,
            value_dist,
            critic_train,
            value_tuner,
            megatron_config=configs.megatron,
            moe_config=configs.moe,
            device_mesh=device_mesh,
            remote_group=CRITIC_GROUP,
            instance_id='value',
            torch_dtype=actor_dtype,
        )
        if value_tuner is not None:
            from swift.dev.builder.adapter import apply_tuner

            # task_type is the critic's own seq_cls (not the policy template's causal_lm) so the
            # value head lands in modules_to_save and trains whole alongside the LoRA backbone.
            apply_tuner(
                value, value_tuner, gradient_accumulation_steps=1, task_type='seq_cls', model_config=value_config)
        value.set_processor(InputProcessor,
                            **input_processor_kwargs(template, configs.template, value_dist, value_config))
        value.set_template(template)
    configure_ppo_value_loss(value, rl)
    configure_optimizer(
        value,
        critic_train,
        num_training_steps=max_steps,
        distributed_config=value_dist,
        tuner_config=value_tuner,
        plugin_config=None,
    )
    configure_ppo_value_metric(value, rl)
    return value


def build_policy_objects(
    configs: RecipeConfigs,
    template: Template,
    *,
    max_steps: int,
    batch_size: int,
    resource_plan: Optional[RLResourcePlan] = None,
    auxiliary_meshes: Optional[dict[str, Optional[DeviceMesh]]] = None,
    teacher_prompt: bool = False,
) -> PolicyResources:
    from twinkle.processor import RoutingReplay, TrajectoryFilter, TrajectoryUpdate
    from twinkle.sampler.vllm_sampler.quant_sync import check_quantized_weight_sync

    from swift.dev.builder import build_dp_mesh, build_ref_model
    from swift.dev.builder.streaming import (CONTROL_GROUP, build_rollout, effective_colocate, inflight_rows,
                                             rollout_sampling_params)
    from swift.dev.builder.teacher import build_teacher_cluster
    from swift.dev.loss import configure_rl_loss, configure_rl_metrics
    from swift.dev.reward.prm import build_prm_segment
    from swift.dev.utils.scoring import PrivilegedView

    rl, rollout_config, reward = configs.rl, configs.rollout, configs.reward
    assert rl is not None and rollout_config is not None and reward is not None
    normalize_rl_type(rl)
    remote = configs.distributed.mode == 'remote'
    sp = configs.template.sequence_parallel_size
    mesh = None if remote or (configs.distributed.mode == 'ray' and sp <= 1) else build_dp_mesh(configs.distributed, sp)
    check_quantized_weight_sync(template.model_info.config, configs.model.model_type, configs.tuner, rollout_config)
    build_config = configs.model
    resume = configs.checkpoint.resume_from_checkpoint if configs.checkpoint is not None else None
    if resume and not has_adapter(configs.tuner) and not remote:
        build_config = copy.deepcopy(configs.model) if rl.rl_type == 'ppo' else copy.copy(configs.model)
        build_config.model = resume

    def metric(model):
        temperature = effective_temperature(configs.generation)
        configure_rl_metrics(model, rl, temperature=temperature)

    model = prepare_training_model(
        configs,
        template,
        num_training_steps=max_steps,
        device_mesh=mesh,
        build_config=build_config,
        parameter_dtype=rl.actor_param_dtype,
        configure_loss=lambda model: configure_rl_loss(model, rl, configs.generation),
        configure_metric=metric,
    )
    critic = (
        build_critic(
            configs,
            template,
            max_steps,
            device_mesh=auxiliary_mesh(CRITIC_GROUP, rl.critic_parallel_spec, auxiliary_meshes),
        ) if needs_critic(rl) else None)
    colocate = effective_colocate(rollout_config, resource_plan)
    sampler = build_rl_sampler(
        model_config=configs.model,
        rollout_config=rollout_config,
        template=template,
        resource_plan=resource_plan,
        colocate=colocate,
        enable_sampling_replay=rl.enable_sampling_replay,
        router_replay_mode=rl.router_replay_mode,
        distributed_config=configs.distributed,
        template_config=configs.template,
    )
    # The critic holds its own DeviceGroup, so the policy's cards lend to the sampler like any run without one.
    engine, adapter = build_policy_stream(
        model, sampler, rollout_config, configs.distributed, resource_plan, colocate=colocate)
    params = rollout_sampling_params(rl.max_completion_length, configs.generation)
    if rl.score_centering:
        params['logprobs'] = rl.score_centering_top_k
    worker_group = None if remote else CONTROL_GROUP
    scorer_kwargs = dict(
        reward_config=reward,
        model_config=configs.model,
        template_config=configs.template,
        distributed_config=configs.distributed,
        rollout_config=rollout_config,
        backend=rollout_config.rollout_sampler,
        sampler=sampler,
        worker_group=worker_group,
        quantize_config=configs.quantize,
    )
    orm_scorers, orm_names = resolve_reward_scorers('orm', **scorer_kwargs)
    scorers = {}
    if rollout_config.sandbox_rewards:
        # The reward models answer the sandbox over the rollout's endpoint; rules stay with the driver.
        from swift.dev.reward.scorer import split_channel

        _, model_ids = split_channel(list(reward.orm))
        scorers = {name: scorer for name, scorer in zip(orm_names, orm_scorers) if name in model_ids}
        orm_scorers = [scorer for name, scorer in zip(orm_names, orm_scorers) if name not in scorers]
        orm_names = [name for name in orm_names if name not in scorers]
    rollout = build_rollout(
        sampler,
        template,
        rollout_config,
        sampling_params=params,
        remote=not remote,
        inflight=inflight_rows(rollout_config, batch_size, max(1, rl.num_generations)),
        seed=configs.train.seed,
        **({
            'scorers': scorers
        } if scorers else {}),
    )
    ref_spec = ref_parallel_spec(rl, configs)
    ref_fsdp, ref_fsdp_config = resolve_role_fsdp(rl.ref_fsdp, configs.distributed)
    reference = None
    if critic is not None or (rl.beta and rl.calculate_KL is not False):
        reference = build_ref_model(
            name=REF_GROUP,
            model_id=rl.ref_model or (configs.model.model if critic is not None else None),
            model_config=configs.model,
            template=template,
            template_config=configs.template,
            distributed_config=configs.distributed,
            device_mesh=auxiliary_mesh(REF_GROUP, ref_spec, auxiliary_meshes),
            parallel_spec=ref_spec,
            fsdp=ref_fsdp,
            fsdp_config=ref_fsdp_config,
            adapters=tuple(rl.ref_adapters or ()),
            policy_model=model,
            disable_adapter=has_adapter(configs.tuner) and not rl.ref_adapters and not rl.sync_ref_model,
            model_type=rl.ref_model_type,
            model_revision=rl.ref_model_revision,
            megatron_config=configs.megatron,
            moe_config=configs.moe,
            train_config=configs.train,
        )
    privileged = PrivilegedView(template=template, remote_group=worker_group) if teacher_prompt else None
    teacher_fsdp, teacher_fsdp_config = resolve_role_fsdp(
        rl.teacher_fsdp, configs.distributed, deepspeed=rl.teacher_deepspeed)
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
    prm_scorers, prm_names = resolve_reward_scorers('prm', **scorer_kwargs)
    return PolicyResources(
        model=model,
        critic=critic,
        sampler=sampler,
        rollout=rollout,
        engine=engine,
        adapter=adapter,
        reference=reference,
        teacher=teacher,
        orm_scorers=orm_scorers,
        orm_names=orm_names,
        prm_scorers=prm_scorers,
        prm_names=prm_names,
        sampling_params=params,
        colocate=colocate,
        advantage=build_advantage(
            rl,
            reward,
            use_prm=bool(prm_scorers),
            has_teacher=teacher is not None or teacher_prompt,
            remote_group=worker_group,
        ),
        privileged=privileged,
        routing=RoutingReplay(remote_group=worker_group) if rl.router_replay_mode != 'disabled' else None,
        traj_filter=TrajectoryFilter(remote_group=worker_group) if critic is not None else None,
        prm_segment=build_prm_segment(reward, rollout_config, remote_group=worker_group),
        traj_update=TrajectoryUpdate(remote_group=worker_group),
    )


def group_variance(rewards_block, weights):
    import torch
    from twinkle.advantage import nanstd, reduce_rewards

    if len(rewards_block) <= 1:
        return 0.0
    matrix = torch.tensor(
        [[float('nan') if value is None or value != value else float(value) for value in row] or [float('nan')]
         for row in rewards_block],
        dtype=torch.float32,
    )
    if weights is not None and matrix.shape[1] != len(weights):
        weights = None
    std = nanstd(reduce_rewards(matrix, weights))
    return 0.0 if std != std else float(std)


def on_group(rl: RLConfig, reward: RewardConfig, sampling_params: dict, num_orms: int):
    if not rl.dynamic_sample and rl.advantage_estimator != 'remax':
        return None
    from twinkle.data_format import attach_user_data

    from swift.dev.utils.scoring import build_reward_weights

    weights = build_reward_weights(reward.orm_weights, num_orms) if num_orms else None

    def verdict(row, samples, attempt):
        rows = []
        if rl.dynamic_sample and group_variance([list(sample.orm_reward or ()) for sample in samples], weights) <= 0:
            rows = [copy.deepcopy(row) for _ in range(rl.num_generations)]
        if rl.advantage_estimator == 'remax':
            baseline = attach_user_data(
                copy.deepcopy(row), sampling_params=dict(sampling_params, temperature=0.0, top_p=1.0, top_k=-1))
            baseline['role'] = 'baseline'
            rows.append(baseline)
        return rows

    return verdict


def build_policy_driver(
    resources: PolicyResources,
    configs: RecipeConfigs,
    *,
    prompt_dataloader,
    batch_size: int,
    num_train_epochs: float,
    max_steps: Optional[int],
):
    from swift.dev.builder.streaming import build_streaming_driver

    rl, rollout = configs.rl, configs.rollout
    assert rl is not None and rollout is not None and configs.reward is not None
    return build_streaming_driver(
        dataloader=prompt_dataloader,
        rollout=resources.rollout,
        rollout_config=rollout,
        batch_size=batch_size,
        num_generations=rl.num_generations,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        checkpoint_manager=resources.engine,
        orms=resources.orm_scorers,
        orm_names=resources.orm_names,
        prms=resources.prm_scorers,
        prm_names=resources.prm_names,
        prm_segment=resources.prm_segment,
        on_group=on_group(rl, configs.reward, resources.sampling_params, len(resources.orm_scorers)),
        max_group_regenerations=rl.max_resample_times if rl.dynamic_sample else 0,
        cluster_adapter=resources.adapter,
        remote=True,
    )
