# Copyright (c) ModelScope Contributors. All rights reserved.
# STATUS: imports and call signatures verified against the live code by static resolution; not
# smoke-run. Config values mirror the sibling .sh.
# v5 RFT with the whole training process exposed -- the code twin of rft.sh.
#
# RFT (Rejection-sampling Fine-Tuning): a multi-round loop. Each round (rft_iterations=3 here):
#   1. push the just-trained policy into the sampler (one weight publication);
#   2. generate rft_num_samples=8 completions per prompt over the WHOLE prompt set, scoring each
#      with the ORM ('accuracy' = MathAccuracy against the dataset's solution column);
#   3. SELECT the kept completions per prompt (rft_select='best_of_n' keeps the single highest-
#      reward sample; 'top_k'/'threshold' are the other rules -- RFTSelector below);
#   4. SFT the kept completions (plain cross-entropy -- no advantage, no log-prob ratios: the
#      rejection filter IS the learning signal).
# The policy improves round over round because each round distills the model's own best samples.
# Convergence signal: train/total_reward climbing at ROUND boundaries (the reward is one value per
# round -- RFT re-samples only between rounds); the SFT loss on the kept subset is NOT the signal.
#
# THE FIVE SEGMENTS are the ones run_rft walks; here each is a call you can edit:
#   1. prompts   -- prompt_rows_from_dataset: the whole prompt set is re-generated EVERY round;
#   2. devices   -- initialize_rl_devices(RecipeConfigs): rft_group_requests declares any frozen
#                   reward-MODEL group (a rule ORM such as 'accuracy' needs none);
#   3. cluster   -- initialize_rft_cluster: policy + weight-syncable sampler + ORM scorers (NO
#                   reference: no KL term; NO critic: no value baseline);
#   4. cadence   -- build_prompt_dataloader (in order, shuffle=False) + RFTSelector + StepState;
#   5. the loop   -- the ROUND loop written out below: sample_and_select -> train_selected_samples
#                   -> the round-boundary checkpoint.
#
# CUSTOMISING: the loop body is ordinary code over public functions. sample_and_select is one whole
# round's generation + scoring + rejection; train_selected_samples is the SFT pass over whatever
# rows it is given -- hand it a different subset (a stricter threshold, a curriculum) to change the
# training signal without touching the rollout.
#
# RAY MODE: mode='ray', nproc_per_node=2 mirrors rft.sh (colocate: the sampler time-shares the
# trainers' GPUs; each round's publication hands them over, the round's end hands them back).
# SIMPLIFIED vs the recipe: no resume (run_rft commits a round component with each checkpoint so a
# resume replays whole rounds) / perf profiling. Kept: the selection rule, the weighted-reward fold,
# the round publication cadence, the tail drop to whole optimizer batches, the 0-step fail-loud guard.
#
# Run: CUDA_VISIBLE_DEVICES=<2 free cards> /usr/local/bin/python examples/v5/rl/rft/rft.py

from swift.dev.builder import build_prompt_dataloader, resolve_rl_dp_size
from swift.dev.builder.optimizer import resolve_max_grad_norm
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
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.rft.assembly import initialize_rft_cluster, rft_group_requests
from swift.dev.recipe.rft.run_rft import RFTSelector, rft_kept_per_prompt, sample_and_select, train_selected_samples
from swift.dev.recipe.utils import (
    StepState,
    build_save_knobs,
    finalize_rl_resources,
    initialize_rl_devices,
    prompt_rows_from_dataset,
    resolve_generation_batch_size,
    resolve_rollout_max_steps,
    rollout_step_budget,
    save_final_checkpoint,
    save_training_step,
    snapshot_initial_adapter,
)
# MEASURED (2026-11-24, 2-card Qwen3.5-0.8B smoke of the sibling rft.sh, same knobs): FAIL, not a
# clean pass -- ~3 GiB/card over the first 2 steps, then ReferenceCountingAssertionError.


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects -- the same knob values as rft.sh."""
    return RecipeConfigs(
        model=ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
        template=TemplateConfig(
            max_length=3072,
            system='You are a helpful math assistant. Solve the problem step by step and put your '
                   'final answer within \\boxed{}.'),
        dataset=DatasetConfig(dataset=['AI-MO/NuminaMath-TIR#2000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=1,
            learning_rate=1e-4, warmup_ratio=0.05, gradient_checkpointing=True),
        distributed=DistributedConfig(mode='ray', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        generation=GenerationConfig(temperature=1.0),
        # THE ALGORITHM KNOBS: rft_num_samples = completions generated per prompt per round;
        # rft_select = the rejection rule (best_of_n keeps the single best); rft_iterations = rounds.
        # No beta/epsilon/num_iterations: RFT has no KL term, no clipping, no batch replay.
        rl=RLConfig(
            rl_type='rft', rft_num_samples=8, rft_select='best_of_n', rft_iterations=3,
            max_completion_length=2048),
        # THE ROLLOUT KNOBS: colocate shares the trainer GPUs with the sampler; each round publishes
        # once at its start (the whole prompt set is generated under ONE policy version per round).
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.5),
        # THE REWARD CHANNEL: 'accuracy' scores each completion against the solution column.
        reward=RewardConfig(orm=['accuracy']),
        quantize=QuantizeConfig(),
    )


def main() -> None:
    configs = build_configs()
    train_config, rollout_config, rl_config = configs.train, configs.rollout, configs.rl
    checkpoint_config, dataset_config = configs.checkpoint, configs.dataset
    output_dir = checkpoint_config.output_dir
    ga = train_config.gradient_accumulation_steps
    num_samples = rl_config.rft_num_samples or rl_config.num_generations
    if num_samples < 1:
        raise ValueError(f'RFT needs at least one sampled completion per prompt, got {num_samples}.')
    if rl_config.rft_iterations < 1:
        raise ValueError(f'rft_iterations must be >= 1, got {rl_config.rft_iterations}.')

    # SEGMENT 1 -- PROMPTS: the whole prompt set is re-generated EVERY round (shuffle=False below);
    # the resource estimator sizes device groups off the prompt lengths.
    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)

    # SEGMENT 2 -- DEVICES: validation, the template, twinkle initialize (Ray), and the device-group
    # plan. rft_group_requests declares any frozen reward-MODEL groups (a rule ORM needs none).
    template, resource_plan, _ = initialize_rl_devices(
        configs, output_dir=output_dir, prompt_rows=prompt_rows,
        group_requests=lambda: rft_group_requests(configs.reward))

    # BATCH GEOMETRY + STEP BUDGET: num_samples per prompt; each round SFTs the kept set once, so
    # the budget sizes the rft_iterations rounds with the per-prompt KEPT count as the effective
    # num_generations (best_of_n keeps 1; top_k / threshold keep more -- rft_kept_per_prompt derives
    # it from the rule) and no replay.
    dp = resolve_rl_dp_size(configs.distributed, configs.template.sequence_parallel_size)
    train_batch_size = train_config.per_device_train_batch_size * dp
    generation_batch_size = resolve_generation_batch_size(
        rollout_config.generation_batch_size, num_prompts=len(prompts),
        num_generations=num_samples, num_iterations=1,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga)
    max_steps = resolve_rollout_max_steps(
        train_config.max_steps,
        rollout_step_budget(
            num_prompts=len(prompts), num_generations=rft_kept_per_prompt(rl_config, num_samples),
            train_batch_size=train_batch_size, gradient_accumulation_steps=ga,
            num_train_epochs=rl_config.rft_iterations, num_iterations=1,
            generation_batch_size=generation_batch_size),
        recipe='rft-example')

    # SEGMENT 3 -- THE CLUSTER: policy + weight-syncable sampler + ORM scorers. NO reference (no KL
    # term) and NO critic (no value baseline) -- rejection sampling needs neither.
    cluster = initialize_rft_cluster(
        configs, template=template, max_steps=max_steps, resource_plan=resource_plan,
        inflight=generation_batch_size * num_samples)

    # SEGMENT 4 -- DATALOADER + SELECTOR + STEP CADENCE. Every round reads the whole prompt set in
    # order; generation_batch_size prompts generate at once. The selector owns the rejection rule
    # AND the round-level reward metric (its step_telemetry feeds train/total_reward -- one value
    # per round, by construction).
    dataloader = build_prompt_dataloader(
        prompts, extras, seed=dataset_config.data_seed, shuffle=False, batch_size=generation_batch_size)
    selector = RFTSelector(
        num_generations=num_samples, rft_select=rl_config.rft_select,
        rft_threshold=rl_config.rft_threshold, rft_top_k=rl_config.rft_top_k,
        rft_max_samples_per_prompt=rl_config.rft_max_samples_per_prompt,
        reward_scorer_names=cluster.orm_scorer_names, reward_weights=configs.reward.orm_weights)
    state = StepState(
        cluster.model, train_config, padding_free=configs.template.padding_free,
        dp_balance=train_config.dp_balance, gradient_accumulation_steps=ga, max_steps=max_steps,
        max_grad_norm=resolve_max_grad_norm(train_config), logging_config=configs.logging,
        output_dir=output_dir, save_steps=checkpoint_config.save_steps,
        extra_metrics_fn=selector.step_telemetry)
    save_knobs = build_save_knobs(checkpoint_config, dataset_config, configs.distributed, configs.tuner,
                                  output_dir=output_dir)

    def save(name: str, is_final: bool = False) -> str:
        state.publish_state()
        return save_training_step(cluster.model, state.handler, name, save_knobs,
                                  consumed_train_samples=state.global_step, is_final=is_final)

    snapshot_initial_adapter(cluster.model, save_knobs.initial_adapter_dir)

    # SEGMENT 5 -- THE ROUND LOOP. A checkpoint is written only at a round boundary (the periodic
    # save_steps cadence is deferred to it by train_selected_samples), so no checkpoint ever holds a
    # round's optimizer steps without the completions they came from.
    save_steps = checkpoint_config.save_steps
    state.handler.on_train_begin()
    try:
        for round_index in range(rl_config.rft_iterations):
            if state.reached_max():
                break
            # ROUND STEPS 1-3 -- PUBLISH, GENERATE + SCORE, SELECT: one publication (colocated, it
            # hands the GPUs to the sampler), one driver over the whole prompt set, then the
            # rejection rule over the weighted rewards. The WHOLE rollout feeds the reward metric
            # first (so train/total_reward tracks sample quality, not just the kept winners). Only
            # the kept trajectories come back, re-owned by this process; the driver is closed and
            # the GPUs handed back before training.
            kept_trajs, kept_lengths = sample_and_select(
                cluster, configs, selector, dataloader, num_samples, generation_batch_size)
            print(f'[rft] round {round_index}: kept {len(kept_trajs)} completions')
            # ROUND STEP 4 -- SFT THE KEPT SET: plain cross-entropy updates (no advantage / logps
            # columns exist in RFT); the tail that cannot fill a whole optimizer batch is dropped.
            round_save_due = train_selected_samples(
                cluster, state, kept_trajs, kept_lengths, train_batch_size, save_steps)
            # ROUND-BOUNDARY CHECKPOINT: the round's SFT pass has completed (or max_steps truncated
            # it) -- commit here.
            if round_save_due:
                save(f'checkpoint-{state.global_step}')
            if state.reached_max() or state.should_stop():
                break
        if state.global_step == 0:
            # Fail loudly rather than hand back an untrained checkpoint (the recipe's own guard).
            raise RuntimeError(
                f'RFT took 0 optimizer steps across {rl_config.rft_iterations} round(s); no round kept '
                f'enough completions to fill a train_batch_size={train_batch_size} mini-batch.')
        state.handler.on_train_end()
        save_final_checkpoint(cluster.model, save, enabled=True)
    finally:
        # finalize_rl_resources closes the weight engine, the rollout, the model, the sampler and the
        # tracker (each round's driver is already closed by sample_and_select); the recipe's own
        # actors (the reward scorers) are handed to it by their close().
        finalize_rl_resources(
            state, model=cluster.model, sampler=cluster.sampler, engine=cluster.engine,
            rollout=cluster.rollout, remote_run=False, recipe='RFT-example',
            auxiliary_closers=[
                (f'orm_scorers[{index}]', id(scorer), close)
                for index, scorer in enumerate(cluster.orm_scorers)
                if callable(close := getattr(scorer, 'close', None))
            ])
    print(f'RFT finished: {state.global_step} optimizer steps over {rl_config.rft_iterations} rounds')


if __name__ == '__main__':
    main()
