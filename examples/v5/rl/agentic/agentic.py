# Copyright (c) ModelScope Contributors. All rights reserved.
# STATUS: imports and call signatures verified against the live code by static resolution; not
# smoke-run. Config values mirror the sibling .sh.
# v5 AGENTIC GRPO with the whole training process exposed -- the code twin of agentic.sh.
# The ALGORITHM is GRPO (see ../grpo/grpo.py for the five-segment commentary); what this example
# adds is the MULTI-TURN TOOL LOOP inside each rollout:
#   * tools=['sandbox'] binds the built-in sandbox tool plugin; the model may call run_command /
#     write_file / read_file inside a per-episode LocalEnv workspace (sandbox_kind='local' default);
#   * max_turns=3 caps the tool-call rounds per episode; max_trajectory_tokens=3072 caps the whole
#     multi-turn trajectory; sandbox_num_envs=2 leases two concurrent environments;
#   * the ORM ('accuracy') still scores the FINAL answer -- the sandbox executes code but gives no
#     reward itself; the group-relative advantage is computed over the finished trajectories.
# The driver streams multi-turn episodes exactly like single-turn ones (the turn loop lives inside
# the rollout), so the five segments and the training loop below are IDENTICAL to ../grpo/grpo.py.
# log_completions=True appends every trained batch's trajectories to output/completions.jsonl, to
# inspect what the sandboxed rollouts actually produced.
#
# CUSTOMISING: as in ../grpo/grpo.py -- the loop body is ordinary code over the public update steps
# (record_reward_metric -> prepare_policy_batch -> train_mini_batches). To change the rollout
# itself (the tools, the turn cap, the trajectory budget) edit RolloutConfig below.
#
# RAY MODE: mode='ray', nproc_per_node=2 mirrors agentic.sh (colocate). The sandbox envs are CPU
# workers (LocalEnv runs commands on the host); switch sandbox_kind to 'openenv' + sandbox_env_name
# to plug a custom environment package (see agentic_openenv.sh and coding_env/ next to this file).
#
# Run: CUDA_VISIBLE_DEVICES=<2 free cards> /usr/local/bin/python examples/v5/rl/agentic/agentic.py
# Convergence signal: train/total_reward climbing (the loss wanders -- reward is the RL signal).

import math
import os

from swift.dev.builder import build_prompt_dataloader, resolve_rl_dp_size
from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.builder.streaming import CONTROL_GROUP, effective_colocate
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
from swift.dev.metric import CompletionLog
from swift.dev.recipe.batching import micro_batch_config_from
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.policy.assembly import build_policy_driver, build_policy_objects, policy_group_requests
from swift.dev.recipe.policy.run_policy import (
    PolicyMetrics,
    prepare_policy_batch,
    record_reward_metric,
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
# MEASURED: not run — HUNG: no steps after 2min (2026-11-24)


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects -- the same knob values as agentic.sh."""
    return RecipeConfigs(
        model=ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
        template=TemplateConfig(
            max_length=4096,
            system='You are a helpful math assistant. You may run Python in a sandbox to verify '
                   'computations. Put your final answer within \\boxed{}.'),
        dataset=DatasetConfig(dataset=['AI-MO/NuminaMath-TIR#5000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=4,
            learning_rate=1e-4, warmup_ratio=0.05, gradient_checkpointing=True),
        distributed=DistributedConfig(mode='ray', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        generation=GenerationConfig(temperature=1.0),
        # THE ALGORITHM KNOBS: num_generations = group size (advantage normalization happens within
        # each group); epsilon = PPO clip range; beta = KL strength against the reference (beta>0 is
        # what builds resources.reference); num_iterations = policy replays per rollout batch;
        # log_completions = append each trained batch's trajectories to completions.jsonl.
        rl=RLConfig(
            rl_type='grpo', num_generations=8, advantage_estimator='grpo',
            epsilon=0.2, num_iterations=1, beta=0.04, max_completion_length=1024,
            log_completions=True),
        # THE ROLLOUT KNOBS: colocate shares the trainer GPUs with the sampler (sleep/wake between
        # phases), PLUS the multi-turn sandbox face: tools=['sandbox'] binds the env's tools;
        # max_turns caps tool rounds per episode; max_trajectory_tokens caps the whole trajectory;
        # sandbox_num_envs leases concurrent envs; the timeout / memory limit bound each command.
        rollout=RolloutConfig(
            sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.5,
            tools=['sandbox'], max_turns=3, max_trajectory_tokens=3072,
            sandbox_num_envs=2, sandbox_command_timeout=60, sandbox_memory_limit_gb=2.0),
        # THE REWARD CHANNELS: orm names the rule scorers ('accuracy' = MathAccuracy over the
        # dataset's solution column); a model id here would build a frozen reward model instead.
        reward=RewardConfig(orm=['accuracy']),
        quantize=QuantizeConfig(),
    )


def main() -> None:
    configs = build_configs()
    train_config, rollout_config, rl_config = configs.train, configs.rollout, configs.rl
    checkpoint_config, reward_config = configs.checkpoint, configs.reward
    output_dir = checkpoint_config.output_dir
    ga = train_config.gradient_accumulation_steps
    # The same two derivations run_policy starts with: the estimator default (ppo -> gae) and the
    # replay count (num_iterations; PPO spells it num_ppo_epochs).
    normalize_rl_type(rl_config)
    repeats = policy_replay_count(rl_config)

    # SEGMENT 1 -- PROMPTS: read the raw rows; the resource estimator below sizes device groups off
    # the prompt lengths, and the prompt dataloader streams these messages to the rollout driver.
    # ``system`` is the template's system prompt: leaving it out trains without one.
    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)

    # SEGMENT 2 -- DEVICES: validation, the template, twinkle initialize (Ray), and the device-group
    # plan for every actor. group_requests declares what the cluster will need (policy / sampler /
    # reference / reward models) so the planner reserves disjoint or colocated GPUs before anything
    # is built.
    template, resource_plan, auxiliary_meshes = initialize_rl_devices(
        configs, output_dir=output_dir, prompt_rows=prompt_rows,
        group_requests=lambda: policy_group_requests(configs))

    # BATCH GEOMETRY: one optimizer update trains train_batch_size = per_device x dp rows; a rollout
    # batch must fill whole updates (generation_batch_size), and the step budget derives from the
    # prompt count x group size -- the same derivation run_policy uses, kept visible.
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
    max_steps = resolve_rollout_max_steps(train_config.max_steps, budget, recipe='agentic-example')

    # SEGMENT 3 -- THE CLUSTER: every actor GRPO trains with, built explicitly. model = the policy
    # (Ray actors); sampler = the weight-syncable vLLM engine; reference = the frozen initial policy
    # for the KL term (with LoRA: the policy with its adapter disabled); orm_scorers = the reward
    # functions ('accuracy'); advantage = the estimator handle (group-relative math + KL-in-reward);
    # engine = the checkpoint engine that publishes policy weights to the sampler.
    resources = build_policy_objects(
        configs, template, max_steps=max_steps, batch_size=batch_size,
        resource_plan=resource_plan, auxiliary_meshes=auxiliary_meshes)

    # SEGMENT 4 -- DATALOADER + DRIVER: the prompt stream feeds twinkle's StreamingDriver, which
    # generates num_generations multi-turn episodes per prompt on the sampler (tool calls included),
    # scores them with the ORM scorers, and hands out (trajectories, batch_facts) once whole batches
    # are ready. batch_facts carries the light metadata (lengths, scores) -- the trajectories
    # themselves stay as references.
    dataloader = build_prompt_dataloader(
        prompts, extras, seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle, batch_size=generation_batch_size)
    steps_per_batch = max(1, batch_size * max(1, repeats) // (train_batch_size * ga))
    driver = build_policy_driver(
        resources, configs, prompt_dataloader=dataloader, batch_size=batch_size,
        num_train_epochs=epochs, max_steps=math.ceil(max_steps / steps_per_batch))

    # STEP CADENCE + CHECKPOINT: same components as the SFT example. The policy metrics component
    # (reward aggregate, advantage / rollout-correction records, driver idleness) is the one
    # run_policy logs through too, so this loop reports the same keys; train/total_reward is the
    # convergence signal, not the loss. It is an iteration-level value (one per rollout batch), so
    # its records are tagged as such.
    metrics = PolicyMetrics(None, driver)
    state = RolloutStepState(
        resources.model, train_config, padding_free=configs.template.padding_free,
        dp_balance=train_config.dp_balance, gradient_accumulation_steps=ga, max_steps=max_steps,
        max_grad_norm=resolve_max_grad_norm(train_config), logging_config=configs.logging,
        output_dir=output_dir, save_steps=checkpoint_config.save_steps,
        extra_metrics_fn=metrics.extra_metrics, extra_metrics_granularity='iteration')
    save_knobs = build_save_knobs(checkpoint_config, configs.dataset, configs.distributed, configs.tuner,
                                  output_dir=output_dir)

    def save(name: str, is_final: bool = False) -> str:
        state.publish_state()
        return save_training_step(resources.model, state.handler, name, save_knobs,
                                  consumed_train_samples=state.global_step,
                                  component_states={'training': {'micro_step': state.micro_step}},
                                  is_final=is_final)

    snapshot_initial_adapter(resources.model, save_knobs.initial_adapter_dir)

    # SEGMENT 5 -- THE LOOP.
    temperature = float(resources.sampling_params.get('temperature', 1.0))
    # The model's micro-batching options in one place (micro_batch_size = per_device, the order, the
    # dynamic-batching fields): prepare_policy_batch and train_mini_batches both take this dict.
    batching = micro_batch_config_from(train_config)
    sync_every = rollout_config.parameter_sync_step
    completions_path = os.path.join(output_dir, 'completions.jsonl')
    completion_log = CompletionLog(remote_group=CONTROL_GROUP) if rl_config.log_completions else None
    lent = False

    def mark_lent() -> None:
        nonlocal lent
        lent = True

    def sync() -> None:
        # WEIGHT PUBLICATION: push the policy weights to the sampler. Under colocate the publication
        # wakes the sampler and it takes the GPUs; the trainer stays offloaded until reclaim().
        publish_policy(resources.engine, rollout_config, colocate=resources.colocate, on_lend=mark_lent)

    def reclaim() -> None:
        # COLOCATE HANDOVER: sleep the sampler (its weights and KV cache leave the GPUs) and reload
        # the trainer for the update.
        nonlocal lent
        if lent:
            reclaim_training_devices(resources.model, resources.sampler, rollout_config)
            lent = False

    batches = 0
    state.handler.on_train_begin()
    try:
        try:
            sync()  # INITIAL PUBLICATION: the sampler must start from the policy's weights (a
            # resumed / LoRA-initialised policy differs from what the engine loaded).
            for rows, facts in driver:
                reclaim()
                # COMPLETION LOG: this batch's trajectories (prompt, completion, the rewards of each
                # row) appended to completions.jsonl. The trajectories stay where they live (Ray
                # references); only the text comes back to this process.
                if completion_log is not None:
                    completion_log(
                        rows, step=state.global_step + 1, scores=facts.get('scores'), path=completions_path)

                # UPDATE STEP 1 -- REWARD METRIC: fold this batch's ORM score column into the reward
                # aggregate (orm_weights weigh the scorers; an unparseable verdict is dropped).
                record_reward_metric(facts, orm_weights=reward_config.orm_weights, reward_metric=metrics.reward_metric)

                # UPDATE STEP 2 -- SIGNAL LANES -> ADVANTAGE: the rows are split into per-rank lanes of
                # equal token load (whole GRPO groups stay together, padded to the data-parallel width
                # with inert dummy rows), the frozen reference scores them once with temperature-scaled
                # logps (skipping that skews every ratio / KL term; the LoRA reference IS the policy
                # object, read with its adapter disabled), the advantage estimator (group-relative
                # normalization + KL-in-reward; swap advantage_estimator in RLConfig to change the
                # math) attaches the training-target columns, and the rows come back in the caller's
                # order with the dummy rows removed. ``lengths`` is row-aligned with ``targets``.
                targets, lengths, summary, kept = prepare_policy_batch(
                    resources, configs, state, rows, facts, train_batch_size=train_batch_size, batching=batching)
                # The advantage call's report becomes the logged advantage/ and rollout_correction/ records.
                metrics.fold(summary, kept, facts.get('version_spans') or ())

                # UPDATE STEP 3 -- OPTIMIZER UPDATES: replay the batch ``repeats`` times as whole
                # optimizer updates (train_batch_size x ga rows each, balanced across ranks, the tail
                # that cannot fill one dropped), forward_backward + clip_grad_and_step per update.
                # Every training signal (advantages / old_logps / ref_logps) rides the rows themselves.
                train_mini_batches(
                    state, rl_config, targets, lengths, train_batch_size=train_batch_size,
                    temperature=temperature, repeats=repeats, batching_kwargs=batching, save=save)

                # WEIGHT PUBLICATION: every sync_every batches, push the updated policy weights to the
                # sampler so the next rollouts are generated by the new policy (on-policy freshness).
                batches += 1
                if batches % sync_every == 0 and not (state.reached_max() or state.should_stop()):
                    sync()
                if state.reached_max() or state.should_stop():
                    break
        finally:
            # TEARDOWN in fixed order: close the driver first, then return the lent devices so the
            # final save below finds the model resident; a cleanup error must not mask an in-flight
            # training exception.
            state.stream_stats = close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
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
        )
        finalize_rl_resources(
            state, model=resources.model, sampler=resources.sampler, engine=resources.engine,
            rollout=resources.rollout, remote_run=False, driver=driver, recipe='AGENTIC-example',
            auxiliary_closers=[
                (label, id(actor), close)
                for label, actor in owned
                if actor is not None and callable(close := getattr(actor, "close", None))
            ])
    print(f'Agentic GRPO finished: {state.global_step} optimizer steps; '
          f'last reward={state.history[-1].get("train/total_reward") if state.history else None}')


if __name__ == '__main__':
    main()
