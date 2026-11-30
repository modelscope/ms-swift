# Copyright (c) ModelScope Contributors. All rights reserved.
# STATUS: imports and call signatures verified against the live code by static resolution; not
# smoke-run. Config values mirror the sibling .sh.
# v5 PPO with the whole training process exposed -- the code twin of ppo.sh.
#
# PPO (Proximal Policy Optimization) trains TWO models against a reward model:
#   * the POLICY generates answers (vLLM sampler) and is updated with the clipped surrogate objective
#     (cliprange=0.2) using per-token advantages;
#   * the CRITIC (a trainable num_labels=1 value head, initialized from the reward model's base)
#     predicts each token's expected return and is updated with a clipped value loss (cliprange_value).
# The advantage is GAE (Generalized Advantage Estimation): token rewards = the ORM score on the last
# token MINUS kl_coef * per-token KL against the frozen reference; gamma/lam shape the temporal
# smoothing over the critic's pre-update values. num_ppo_epochs=4 replays each rollout batch that
# many times (the clipping is what keeps the replays stable).
#
# THE FIVE SEGMENTS are the ones run_policy walks for the critic family; each is a call you can edit:
#   1. prompts   -- prompt_rows_from_dataset;
#   2. devices   -- initialize_rl_devices(RecipeConfigs): the critic shares the policy's device group
#                   (both MUST slice the data at the same width), the reward MODEL holds its own;
#   3. cluster   -- build_policy_objects: policy + critic (resources.critic) + reference + the reward
#                   model scorer + the GAE advantage estimator + the weight engine;
#   4. driver    -- build_prompt_dataloader + build_policy_driver;
#   5. the loop   -- written out below. One batch: critic values + reference logps + the GAE call
#                   (prepare_policy_batch), then policy step + critic step inside the SAME optimizer
#                   step, replayed num_ppo_epochs times (train_mini_batches). The critic is a
#                   companion of the colocate handover: it is offloaded before each weight
#                   publication and reloaded with the policy.
#
# CUSTOMISING: the loop body is ordinary code over public functions, as in ../grpo/grpo.py.
#
# RAY MODE: mode='ray', nproc_per_node=2 mirrors ppo.sh's trainer ranks; the reward MODEL (--orm is
# a model id here, not a rule) holds its OWN extra GPU -- 3 cards total, as ppo.sh's CUDA list shows.
# Colocate time-shares the trainer GPUs with the sampler AND offloads the critic across each sync.
# SIMPLIFIED vs the recipe: no EMA reference sync, no rollout throughput accounting, no resume / perf
# profiling. Kept: the GAE call, both clipped losses, the temperature-scaled reference logps, the
# critic's checkpoint (a step-aligned value_model dir inside each policy checkpoint), the replay
# count and the sync cadence.
#
# Run: CUDA_VISIBLE_DEVICES=<3 free cards> /usr/local/bin/python examples/v5/rl/ppo/ppo.py
# Convergence signal: train/total_reward climbing; the critic's explained_variance rising (the
# value predictions explaining the returns) -- the policy loss alone wanders.

import math

from swift.dev.builder import build_prompt_dataloader, resolve_rl_dp_size
from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.builder.streaming import effective_colocate
from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    GenerationConfig,
    LoggingConfig,
    ModelConfig,
    QuantizeConfig,
    RewardConfig,
    RLConfig,
    RolloutConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.config.process import normalize_rl_type, policy_replay_count
from swift.dev.recipe.batching import micro_batch_config_from
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.policy.assembly import build_policy_driver, build_policy_objects, policy_group_requests
from swift.dev.recipe.policy.run_policy import (
    PolicyMetrics,
    prepare_policy_batch,
    save_value_checkpoint,
    train_mini_batches,
)
from swift.dev.recipe.utils import (
    RolloutStepState,
    build_save_knobs,
    close_driver_preserving_error,
    finalize_rl_resources,
    initialize_rl_devices,
    prompt_rows_from_dataset,
    resolve_generation_batch_size,
    resolve_rollout_max_steps,
    rollout_step_budget,
    save_final_checkpoint,
    save_training_step,
    snapshot_initial_adapter,
    stream_batch_size,
)
# MEASURED: not run — FAIL: process exited during NCCL init (2026-11-24)


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects -- the same knob values as ppo.sh."""
    return RecipeConfigs(
        model=ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
        template=TemplateConfig(max_length=2048),
        dataset=DatasetConfig(dataset=['AI-ModelScope/alpaca-gpt4-data-zh#20000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=1e-5, warmup_ratio=0.05, gradient_checkpointing=True),
        distributed=DistributedConfig(mode='ray', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        generation=GenerationConfig(temperature=0.7),
        # THE ALGORITHM KNOBS: num_generations = samples per prompt (PPO has no group contract --
        # GAE scores each trajectory on its own); num_ppo_epochs = batch replays; cliprange /
        # cliprange_value = the policy / value clipping; gamma/lam = GAE discount/trace; kl_coef =
        # the per-token KL penalty against the reference (beta is not used by PPO).
        rl=RLConfig(
            rl_type='ppo', num_generations=2, num_ppo_epochs=4,
            cliprange=0.2, cliprange_value=0.2, gamma=1.0, lam=0.95, kl_coef=0.05,
            max_completion_length=512),
        # THE ROLLOUT KNOBS: colocate shares the trainer GPUs with the sampler (lower utilization
        # than GRPO here -- the critic also lives on these cards); parameter_sync_step publishes
        # the policy every N batches.
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.4),
        # THE REWARD CHANNEL: a MODEL id (not a rule) -- a frozen scorer on its own GPU group; the
        # critic's value head is initialized from this same base (first orm model id).
        reward=RewardConfig(orm=['Qwen/Qwen3.5-4B']),
        quantize=QuantizeConfig(),
    )


def main() -> None:
    configs = build_configs()
    train_config, rollout_config, rl_config = configs.train, configs.rollout, configs.rl
    checkpoint_config = configs.checkpoint
    output_dir = checkpoint_config.output_dir
    ga = train_config.gradient_accumulation_steps
    # The same two derivations run_policy starts with: the estimator default (ppo -> gae, which is
    # what builds the critic) and the replay count (PPO spells it num_ppo_epochs).
    normalize_rl_type(rl_config)
    repeats = policy_replay_count(rl_config)

    # SEGMENT 1 -- PROMPTS: read the raw rows; the resource estimator below sizes device groups off
    # the prompt lengths, and the prompt dataloader streams these messages to the rollout driver.
    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)

    # SEGMENT 2 -- DEVICES: validation, the template, twinkle initialize (Ray), and the device-group
    # plan for every actor. group_requests declares the frozen reference group and the reward-MODEL
    # group(s); the critic shares the policy's group.
    template, resource_plan, auxiliary_meshes = initialize_rl_devices(
        configs, output_dir=output_dir, prompt_rows=prompt_rows,
        group_requests=lambda: policy_group_requests(configs))

    # BATCH GEOMETRY: num_ppo_epochs replays feed the budget (each rollout batch trains that many
    # passes); the derivation is run_policy's, kept visible.
    dp = resolve_rl_dp_size(configs.distributed, configs.template.sequence_parallel_size)
    train_batch_size = train_config.per_device_train_batch_size * dp
    generation_batch_size = resolve_generation_batch_size(
        rollout_config.generation_batch_size, num_prompts=len(prompts),
        num_generations=rl_config.num_generations, num_iterations=repeats,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga)
    colocate = effective_colocate(rollout_config, resource_plan)
    batch_size = stream_batch_size(
        colocate=colocate, generation_batch_size=generation_batch_size,
        num_generations=rl_config.num_generations, train_batch_size=train_batch_size,
        gradient_accumulation_steps=ga)
    epochs = math.ceil(train_config.num_train_epochs)
    budget = rollout_step_budget(
        num_prompts=len(prompts), num_generations=rl_config.num_generations,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga,
        num_train_epochs=epochs, generation_batch_size=generation_batch_size, num_iterations=repeats,
        stream_batch_rows=batch_size)
    max_steps = resolve_rollout_max_steps(train_config.max_steps, budget, recipe='ppo-example')

    # SEGMENT 3 -- THE CLUSTER: every actor PPO trains with. resources.model = the policy;
    # resources.critic = the trainable critic (seq_cls num_labels=1, LoRA head over the reward base,
    # built because the estimator is gae); resources.reference = the frozen initial policy for the KL
    # penalty (LoRA: the policy with its adapter disabled); orm_scorers = the frozen reward model;
    # resources.advantage = the GAE estimator handle; resources.engine = weight publication.
    resources = build_policy_objects(
        configs, template, max_steps=max_steps, batch_size=batch_size,
        resource_plan=resource_plan, auxiliary_meshes=auxiliary_meshes)
    critic = resources.critic
    assert critic is not None, 'the gae estimator builds the critic'

    # SEGMENT 4 -- DATALOADER + DRIVER: the prompt stream feeds twinkle's StreamingDriver, which
    # generates num_generations completions per prompt on the sampler and scores them with the reward
    # model. batch_facts carries the light metadata (lengths, scores) -- the trajectories stay as
    # references.
    dataloader = build_prompt_dataloader(
        prompts, extras, seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle, batch_size=generation_batch_size)
    steps_per_batch = max(1, batch_size * max(1, repeats) // (train_batch_size * ga))
    driver = build_policy_driver(
        resources, configs, prompt_dataloader=dataloader, batch_size=batch_size,
        num_train_epochs=epochs, max_steps=math.ceil(max_steps / steps_per_batch))

    # STEP CADENCE + CHECKPOINT: same components as the SFT example. The policy metrics component
    # (reward aggregate, advantage records, the critic's value_loss / value_grad_norm) is the one
    # run_policy logs through too, so this loop reports the same keys (train/total_reward is the
    # convergence signal, not the loss).
    metrics = PolicyMetrics(critic, driver)
    state = RolloutStepState(
        resources.model, train_config, padding_free=configs.template.padding_free,
        dp_balance=train_config.dp_balance, gradient_accumulation_steps=ga, max_steps=max_steps,
        max_grad_norm=resolve_max_grad_norm(train_config), logging_config=configs.logging,
        output_dir=output_dir, save_steps=checkpoint_config.save_steps,
        extra_metrics_fn=metrics.extra_metrics)
    save_knobs = build_save_knobs(checkpoint_config, configs.dataset, configs.distributed, configs.tuner,
                                  output_dir=output_dir)

    def save(name: str, is_final: bool = False) -> str:
        state.publish_state()
        path = save_training_step(
            resources.model, state.handler, name, save_knobs, consumed_train_samples=state.global_step,
            component_states={'training': {'micro_step': state.micro_step}}, is_final=is_final)
        # The critic rides along in a step-aligned value_model dir inside the policy checkpoint, so a
        # resume restores both at the same optimizer step.
        save_value_checkpoint(
            critic, path, checkpoint_config, state.global_step,
            async_save=checkpoint_config.async_save and not is_final)
        return path

    snapshot_initial_adapter(resources.model, save_knobs.initial_adapter_dir)

    # SEGMENT 5 -- THE LOOP. The critic is a companion of the colocate handover: it lives on the
    # trainer cards, so every weight publication offloads it first and every handover reloads it.
    companions = (critic,)
    temperature = float(resources.sampling_params.get('temperature', 1.0))
    # The model's micro-batching options in one place (micro_batch_size = per_device, the order, the
    # dynamic-batching fields): prepare_policy_batch and train_mini_batches both take this dict.
    batching = micro_batch_config_from(train_config)
    sync_every = rollout_config.parameter_sync_step
    lent = False

    def mark_lent() -> None:
        nonlocal lent
        lent = True

    def sync() -> None:
        # WEIGHT PUBLICATION: offload the critic, then push the policy weights to the sampler. Under
        # colocate the publication wakes the sampler and it takes the GPUs; the trainers stay
        # offloaded until reclaim(). The critic never enters a publication -- the sampler only ever
        # generates with the policy.
        publish_policy(
            resources.engine, rollout_config, colocate=resources.colocate,
            companion_models=companions, on_lend=mark_lent)

    def reclaim() -> None:
        # COLOCATE HANDOVER: sleep the sampler (its weights and KV cache leave the GPUs), reload the
        # policy and the critic for the update.
        nonlocal lent
        if lent:
            reclaim_training_devices(
                resources.model, resources.sampler, rollout_config, companion_models=companions)
            lent = False

    batches = 0
    state.handler.on_train_begin()
    try:
        try:
            sync()  # INITIAL PUBLICATION: the sampler must start from the policy's weights (a
            # resumed / LoRA-initialised policy differs from what the engine loaded).
            for rows, facts in driver:
                reclaim()

                # UPDATE STEP 1 -- SIGNAL LANES -> GAE: rows without response tokens are dropped
                # first (the kept indices slice the score column to what actually trains); the rows
                # are balanced across ranks (GAE is per-sample, so single rows may move; the critic
                # trains the original order); the critic scores the lane once (task='value') and the
                # frozen reference once with temperature-scaled logps (the ratio math compares
                # T-scaled logps; a T=1 forward would skew every KL term); then THE GAE CALL: token
                # rewards = ORM score on the last token minus kl_coef * KL, generalized over the
                # pre-update critic values (gamma/lam). The rows come back carrying advantages /
                # returns / old_logps / old_values -- every anchor the clipped losses read.
                targets, lengths, summary, kept = prepare_policy_batch(
                    resources, configs, state, rows, facts, train_batch_size=train_batch_size, batching=batching)

                # UPDATE STEP 2 -- METRICS: the GAE call's report becomes the logged advantage/ and
                # rollout_correction/ records, and the reward totals it used (the critic's scores are
                # not an ORM score column) become the reward aggregate.
                metrics.fold(summary, kept, facts.get('version_spans') or ())

                # UPDATE STEP 3 -- TRAIN BOTH MODELS: ``repeats`` (num_ppo_epochs) replays of the
                # batch; each optimizer update steps the policy (clipped surrogate over
                # advantages / old_logps) THEN the critic (clipped value loss over returns /
                # old_values, task='value') within the SAME optimizer step. The anchors stay fixed
                # across replays -- that is PPO's batch re-use.
                train_mini_batches(
                    state, rl_config, targets, lengths, train_batch_size=train_batch_size,
                    temperature=temperature, repeats=repeats, batching_kwargs=batching,
                    critic=critic, save=save)

                # WEIGHT PUBLICATION every sync_every batches: push the updated policy weights to the
                # sampler so the next rollouts are generated by the new policy (on-policy freshness).
                batches += 1
                if batches % sync_every == 0 and not (state.reached_max() or state.should_stop()):
                    sync()
                if state.reached_max() or state.should_stop():
                    break
        finally:
            # TEARDOWN in fixed order: close the driver first, then return the lent devices so the
            # final save below finds both models resident; a cleanup error must not mask an in-flight
            # training exception.
            state.stream_stats = close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
        critic.wait_async_saves()
        save_final_checkpoint(resources.model, save, enabled=True)
    finally:
        # TEARDOWN: finalize_rl_resources closes the driver, the weight engine, the rollout, the
        # models, the sampler and the tracker; the recipe's remaining actors (the frozen reference,
        # the reward scorers, the estimator / trajectory workers) are handed to it by their close().
        owned = (
            ("reference", resources.reference),
            ("advantage", resources.advantage),
            *((f"orm_scorers[{index}]", scorer) for index, scorer in enumerate(resources.orm_scorers)),
            ("traj_update", resources.traj_update),
            ("traj_filter", resources.traj_filter),
        )
        finalize_rl_resources(
            state, model=resources.model, sampler=resources.sampler, engine=resources.engine,
            rollout=resources.rollout, remote_run=False, driver=driver, recipe='PPO-example',
            value_model=critic,
            auxiliary_closers=[
                (label, id(actor), close)
                for label, actor in owned
                if actor is not None and callable(close := getattr(actor, "close", None))
            ])
    print(f'PPO finished: {state.global_step} optimizer steps; '
          f'last reward={state.history[-1].get("train/total_reward") if state.history else None}')


if __name__ == '__main__':
    main()
