# Copyright (c) ModelScope Contributors. All rights reserved.
# STATUS: imports and call signatures verified against the live code by static resolution; not
# smoke-run. Config values mirror the sibling .sh.
# v5 GKD with the whole training process exposed -- the code twin of gkd.sh.
#
# GKD (Generalized Knowledge Distillation): the STUDENT generates its own answers (on-policy
# rollouts) AND sometimes trains on the dataset's own completions (off-policy); a FROZEN 4B teacher
# scores the same response tokens with FULL-VOCAB LOGITS (signal='logits'), and the student matches
# them via a generalized Jensen-Shannon divergence -- beta interpolates the teacher/student mixture
# (beta=0.5 here). lmbda=0.5 is the ON-POLICY FRACTION: each training block flips a seeded coin --
# heads = the student's next rollout batch, tails = the next dataset-completion block (which also
# gets GKD's supervised CE term, via the worker's use_student=False flag). That coin draw is the
# algorithmic heart of GKD and is written out in the loop below.
#
# NOTE on temperature: the student SAMPLES at rl_config.sampling_temperature (falling back to
# distill_temperature when unset); distill_temperature itself softens the divergence. gkd.sh sets
# --distill_temperature 1.0, so this script pins sampling_temperature=1.0 explicitly. The
# distillation paths never read GenerationConfig.temperature.
#
# THE FIVE SEGMENTS are the ones run_distill walks (shared with opsd/mopd; rl_type picks the signal);
# here each is a call you can edit:
#   1. prompts + the off-policy dataset rows (distill_dataset_rows encodes the completions);
#   2. devices   -- initialize_rl_devices(RecipeConfigs): distill_group_requests declares the frozen
#                   teacher's device group;
#   3. cluster   -- initialize_distill_cluster: student, sampler, teacher(s), the DistillWorker that
#                   runs the teacher forward, the weight engine;
#   4. driver    -- build_prompt_dataloader + build_distill_driver: streams the student's rollouts
#                   (no reward scoring);
#   5. the loop   -- written out below: coin draw -> train_distill_rows (on- or off-policy) ->
#                   weight publication.
#
# CUSTOMISING: the loop body is ordinary code over public functions. One optimizer update --
# balancing across ranks, the teacher signal, the per-step callbacks, the checkpoint tail -- is
# train_distill_rows; the decision WHICH rows each update trains on is the coin draw written here.
# run_distill's own loop is fit_distill(...): this same draw inside fit_rollout.
#
# RAY MODE: mode='ray', nproc_per_node=2 mirrors gkd.sh (colocate; the 4B teacher holds its own
# frozen group). SIMPLIFIED vs the recipe: no resume / perf profiling / manual-GC tuning; the
# lmbda draw, the teacher signal, the tail drop and the sync cadence are all kept.
#
# Run: CUDA_VISIBLE_DEVICES=<2 free cards> /usr/local/bin/python examples/v5/rl/gkd/gkd.py
# Convergence signal: the loss falling (it IS the teacher-student divergence; there is no reward).

import math
import random
from itertools import count

from swift.dev.builder import build_prompt_dataloader, resolve_rl_dp_size
from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.builder.streaming import effective_colocate
from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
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
from swift.dev.recipe.distill.assembly import (
    DISTILL_SIGNALS,
    build_distill_driver,
    distill_dataset_rows,
    distill_group_requests,
    initialize_distill_cluster,
)
from swift.dev.recipe.distill.run_distill import train_distill_rows
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.utils import (
    StepState,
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
# MEASURED: not run — FAIL: FlashAttention fp32 vision bug (2026-11-24)


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects -- the same knob values as gkd.sh."""
    return RecipeConfigs(
        # The STUDENT (trained); the TEACHER lives on rl_config.teacher_model below.
        model=ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
        template=TemplateConfig(max_length=8192),
        # alpaca rows carry assistant completions -- required for the lmbda<1 off-policy blocks.
        dataset=DatasetConfig(dataset=['AI-ModelScope/alpaca-gpt4-data-zh#5000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=1,
            learning_rate=2e-5, warmup_ratio=0.05, gradient_checkpointing=True),
        distributed=DistributedConfig(mode='ray', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2, save_only_model=True),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        # THE ALGORITHM KNOBS: teacher_model = the frozen logits scorer; lmbda = on-policy fraction
        # (the coin draw); beta = the JSD mixture interpolation; distill_temperature softens the
        # divergence; sampling_temperature = the rollout sampling heat (see header note).
        rl=RLConfig(
            rl_type='gkd', teacher_model=['Qwen/Qwen3.5-4B'],
            lmbda=0.5, beta=0.5, num_generations=1, sampling_temperature=1.0,
            max_completion_length=2048),
        # THE ROLLOUT KNOBS: colocate shares the trainer GPUs with the sampler (sleep/wake between
        # phases); parameter_sync_step (default 1) publishes weights every N batches.
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.5),
        # Distillation scores no outcome channel -- the reward config stays empty.
        reward=RewardConfig(),
        quantize=QuantizeConfig(),
    )


def main() -> None:
    configs = build_configs()
    train_config, rollout_config, rl_config = configs.train, configs.rollout, configs.rl
    checkpoint_config, dataset_config = configs.checkpoint, configs.dataset
    output_dir = checkpoint_config.output_dir
    ga = train_config.gradient_accumulation_steps

    # SEGMENT 1 -- PROMPTS: read the raw rows; the resource estimator below sizes device groups off
    # the prompt lengths, and the prompt dataloader streams these messages to the rollout driver.
    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)

    # SEGMENT 2 -- DEVICES: validation, the template, twinkle initialize (Ray), and the device-group
    # plan. distill_group_requests declares the frozen teacher group (a separate teacher id gets its
    # own GPUs; a disable-adapter / self teacher would reuse the policy and plan none).
    template, resource_plan, auxiliary_meshes = initialize_rl_devices(
        configs, output_dir=output_dir, prompt_rows=prompt_rows,
        group_requests=lambda: distill_group_requests(rl_config))
    # The OFF-POLICY rows: dataset rows that carry their own assistant completion, encoded once
    # with the student's template (lmbda<1 trains some blocks on these instead of rollouts).
    dataset_rows = distill_dataset_rows(template, prompt_rows)
    if rl_config.lmbda < 1.0 and not dataset_rows:
        raise ValueError(
            'GKD with lmbda < 1 distils some blocks on the dataset\'s own completions, but no dataset '
            'row carries an assistant completion. Add completions, or set lmbda=1 for purely on-policy '
            'distillation.')

    # BATCH GEOMETRY: one optimizer update trains train_batch_size = per_device x dp rows; a rollout
    # batch fills whole updates; the step budget derives from prompt count x epochs. Distillation
    # replays each batch once (no num_iterations analogue).
    dp = resolve_rl_dp_size(configs.distributed, configs.template.sequence_parallel_size)
    train_batch_size = train_config.per_device_train_batch_size * dp
    generation_batch_size = resolve_generation_batch_size(
        rollout_config.generation_batch_size, num_prompts=len(prompts),
        num_generations=rl_config.num_generations, num_iterations=1,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga)
    colocate = effective_colocate(rollout_config, resource_plan)
    batch_size = stream_batch_size(
        colocate=colocate, generation_batch_size=generation_batch_size,
        num_generations=max(1, rl_config.num_generations), train_batch_size=train_batch_size,
        gradient_accumulation_steps=ga)
    epochs = math.ceil(train_config.num_train_epochs)
    # The off-policy blocks spend the same step budget; they only replace some of the on-policy batches.
    budget = rollout_step_budget(
        num_prompts=len(prompts), num_generations=rl_config.num_generations,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga,
        num_train_epochs=epochs, generation_batch_size=generation_batch_size,
        stream_batch_rows=batch_size)
    max_steps = resolve_rollout_max_steps(train_config.max_steps, budget, recipe='gkd-example')

    # SEGMENT 3 -- THE CLUSTER: every actor distillation trains with, built explicitly. cluster.model
    # = the student (Ray actors, LoRA); cluster.sampler = the weight-syncable vLLM engine generating
    # the student's rollouts; cluster.teachers = the frozen scorer(s); cluster.worker = the
    # DistillWorker that runs the teacher forward per update and packages its signal as light
    # training kwargs (the driver never sees the teacher's tensors); cluster.engine = publishes
    # student weights to the sampler.
    cluster = initialize_distill_cluster(
        configs, template=template, max_steps=max_steps, signal=DISTILL_SIGNALS[rl_config.rl_type],
        train_batch_size=train_batch_size, batch_size=batch_size,
        resource_plan=resource_plan, auxiliary_meshes=auxiliary_meshes)

    # SEGMENT 4 -- DATALOADER + DRIVER: the prompt stream feeds twinkle's StreamingDriver, which
    # generates the student's completions on the sampler and hands out whole batches. No ORM/PRM
    # scoring is wired -- the teacher signal is computed per update by cluster.worker.
    dataloader = build_prompt_dataloader(
        prompts, extras, seed=dataset_config.data_seed,
        shuffle=dataset_config.train_dataloader_shuffle, batch_size=generation_batch_size)
    # A batch feeds batch_size / (train_batch_size * GA) optimizer steps.
    steps_per_batch = max(1, batch_size // (train_batch_size * ga))
    driver = build_distill_driver(
        configs, cluster=cluster, prompt_dataloader=dataloader, batch_size=batch_size,
        num_train_epochs=epochs, max_steps=math.ceil(max_steps / steps_per_batch))

    # STEP CADENCE + CHECKPOINT: the recipe's shared StepState (counters, metric record, save tail).
    state = StepState(
        cluster.model, train_config, padding_free=configs.template.padding_free,
        dp_balance=train_config.dp_balance, gradient_accumulation_steps=ga, max_steps=max_steps,
        max_grad_norm=resolve_max_grad_norm(train_config), logging_config=configs.logging,
        output_dir=output_dir, save_steps=checkpoint_config.save_steps)
    save_knobs = build_save_knobs(checkpoint_config, dataset_config, configs.distributed, configs.tuner,
                                  output_dir=output_dir)

    def save(name: str, is_final: bool = False) -> str:
        state.publish_state()
        return save_training_step(cluster.model, state.handler, name, save_knobs,
                                  consumed_train_samples=state.global_step, is_final=is_final)

    # A base-modifying LoRA init (pissa...) needs its initial snapshot before the first step.
    snapshot_initial_adapter(cluster.model, save_knobs.initial_adapter_dir)

    # SEGMENT 5 -- THE LOOP with the lmbda COIN DRAW (the GKD mixing rule): every block draws its
    # source -- with probability lmbda the student's next driver batch (ON-policy), else the next
    # batch_size dataset completions (OFF-policy; the worker's use_student=False flag adds GKD's
    # supervised CE term on those rows). The draws before each on-policy block run first, so the
    # weight publication (which, colocated, hands the devices to the sampler) happens only right
    # before the driver is asked for a batch.
    draws = count()
    dataset_offset = 0

    def train_off_policy() -> bool:
        """Train dataset blocks until a block draws the student; False once training must stop."""
        nonlocal dataset_offset
        while not (state.reached_max() or state.should_stop()):
            if random.Random(train_config.seed + next(draws)).random() < rl_config.lmbda:
                return True
            rows = [dataset_rows[(dataset_offset + i) % len(dataset_rows)] for i in range(batch_size)]
            dataset_offset = (dataset_offset + batch_size) % len(dataset_rows)
            # OFF-POLICY UPDATE: dataset completions; their lengths are unknown (None), so no rank
            # balancing; use_student=False tells the worker to add GKD's supervised CE term on the
            # dataset completion. Only whole optimizer batches train -- the tail is dropped.
            train_distill_rows(cluster, state, rows, None, False, train_batch_size=train_batch_size, save=save)
        return False

    sync_every = rollout_config.parameter_sync_step
    lent = False

    def mark_lent() -> None:
        nonlocal lent
        lent = True

    def sync() -> None:
        # WEIGHT PUBLICATION: push the student weights to the sampler. Under colocate the publication
        # wakes the sampler and it takes the GPUs; the trainer stays offloaded until reclaim().
        publish_policy(cluster.engine, rollout_config, colocate=cluster.colocate, on_lend=mark_lent)

    def reclaim() -> None:
        # COLOCATE HANDOVER: sleep the sampler (its weights and KV cache leave the GPUs) and reload
        # the student for the update.
        nonlocal lent
        if lent:
            reclaim_training_devices(cluster.model, cluster.sampler, rollout_config)
            lent = False

    batches = 0
    state.handler.on_train_begin()
    try:
        try:
            if train_off_policy():
                sync()  # INITIAL PUBLICATION: the sampler must start from the student's weights.
                for rows, facts in driver:
                    reclaim()
                    # ON-POLICY UPDATE: the student's own rollouts with their row lengths (the
                    # driver's batch summary), use_student=True (no extra CE term). The worker runs
                    # the frozen teacher over the SAME response tokens; the generalized JSD (beta
                    # interpolates the mixture) is the loss.
                    lengths = [
                        p + r for p, r in zip(facts.get('prompt_lengths') or (), facts.get('response_lengths') or ())
                    ]
                    train_distill_rows(
                        cluster, state, rows, lengths, True, train_batch_size=train_batch_size, save=save)
                    # The next block's draws run before the publication, so the devices go to the
                    # sampler only right before the driver is asked for a batch.
                    batches += 1
                    roll = train_off_policy()
                    finished = not roll or state.reached_max() or state.should_stop()
                    # WEIGHT PUBLICATION every sync_every batches: the next rollouts come from the
                    # new student (on-policy freshness).
                    if not finished and batches % sync_every == 0:
                        sync()
                    if finished:
                        break
        finally:
            # TEARDOWN in fixed order: close the driver first, then return the lent devices so the
            # final save below finds the model resident; a cleanup error must not mask an in-flight
            # training exception.
            close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
        save_final_checkpoint(cluster.model, save, enabled=True)
    finally:
        # finalize_rl_resources closes the driver, the weight engine, the rollout, the models, the
        # sampler and the tracker; the recipe's own actors (the teachers, the signal worker) are
        # handed to it by their close().
        owned = [(f'teachers[{index}]', teacher) for index, teacher in enumerate(cluster.teachers)]
        owned.append(('worker', cluster.worker))
        finalize_rl_resources(
            state, model=cluster.model, sampler=cluster.sampler, engine=cluster.engine,
            rollout=cluster.rollout, remote_run=False, driver=driver, recipe='GKD-example',
            auxiliary_closers=[
                (label, id(actor), close) for label, actor in owned
                if actor is not None and callable(close := getattr(actor, 'close', None))
            ])
    print(f'GKD finished: {state.global_step} optimizer steps')


if __name__ == '__main__':
    main()
