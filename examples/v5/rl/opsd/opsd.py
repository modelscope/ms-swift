# Copyright (c) ModelScope Contributors. All rights reserved.
# STATUS: imports and call signatures verified against the live code by static resolution; not
# smoke-run. Config values mirror the sibling .sh.
# v5 OPSD with the whole training process exposed -- the code twin of opsd.sh.
#
# OPSD (On-Policy Self-Distillation): the STUDENT generates its own answers (on-policy rollouts),
# then a TEACHER scores those same answer tokens under a PRIVILEGED view -- the question PLUS a
# reference solution the student never sees (the dataset's `teacher_prompt` column). The student
# matches the teacher's per-token log-probabilities (signal='logps'; opsd_reverse=True selects the
# reverse-KL direction). No full-vocab logits transfer, no reward model: the teacher's logps ARE
# the training signal, so the loss falling is the convergence signal.
#
# THE FIVE SEGMENTS are the ones run_distill walks (shared with gkd/mopd; rl_type picks the signal);
# here each is a call you can edit:
#   1. prompts -- opsd_plugin.py (loaded in main) registers the `opsd_numina` dataset, whose loader
#      derives each row's privileged `teacher_prompt` from the problem + reference solution;
#   2. devices   -- initialize_rl_devices(RecipeConfigs): distill_group_requests declares the frozen
#                   teacher's device group;
#   3. cluster   -- initialize_distill_cluster: student, sampler, teacher, the DistillWorker that
#                   builds the privileged teacher view and scores it, the weight engine;
#   4. driver    -- build_prompt_dataloader + build_distill_driver: streams the student's rollouts
#                   (no reward scoring);
#   5. the loop   -- written out below: train_distill_rows -> weight publication.
#
# CUSTOMISING: the loop body is ordinary code over public functions. One optimizer update --
# rank balancing, the teacher signal, the per-step callbacks, the checkpoint tail -- is
# train_distill_rows; what this loop decides is WHICH rows each update trains on.
#
# RAY MODE: mode='ray', nproc_per_node=2 mirrors opsd.sh (colocate; the 4B teacher holds its own
# frozen group). SIMPLIFIED vs the recipe: lmbda=1.0 is pinned (purely on-policy), so the off-policy
# coin draw is not written here (it lives in ../gkd/gkd.py and in fit_distill); also absent: resume /
# perf profiling. The privileged-view signal, the tail drop and the sync cadence stay.
#
# Run: CUDA_VISIBLE_DEVICES=<2 free cards> /usr/local/bin/python examples/v5/rl/opsd/opsd.py
# Convergence signal: the loss falling (it IS the teacher-student divergence; there is no reward).

import math
from pathlib import Path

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
from swift.dev.utils.plugin import PluginRegistry
# MEASURED: not run — FAIL: FlashAttention fp32 vision bug (2026-11-24)


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects -- the same knob values as opsd.sh."""
    return RecipeConfigs(
        model=ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
        template=TemplateConfig(max_length=8192),
        # opsd_numina is registered by opsd_plugin.py (loaded in main): it streams NuminaMath-TIR
        # and derives each row's privileged `teacher_prompt` from the problem + reference solution.
        # A dataset that already ships a `teacher_prompt` column needs no plugin.
        dataset=DatasetConfig(dataset=['opsd_numina#5000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=1,
            learning_rate=2e-5, warmup_ratio=0.05, gradient_checkpointing=True),
        distributed=DistributedConfig(mode='ray', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2, save_only_model=True),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        # THE ALGORITHM KNOBS: teacher_model = the frozen scorer; lmbda=1 (purely on-policy);
        # opsd_reverse = reverse-KL direction; num_generations=1 (no group -- no group advantage);
        # sampling_temperature scales the ROLLOUT (distinct from distill_temperature).
        rl=RLConfig(
            rl_type='opsd', teacher_model=['Qwen/Qwen3.5-4B'],
            lmbda=1.0, opsd_reverse=True, num_generations=1, sampling_temperature=1.0,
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

    # PLUGIN LOAD (the CLI's --external_plugins equivalent): import opsd_plugin.py so its
    # @register_dataset calls run BEFORE the dataset name is resolved; load_external also publishes
    # the source to every Ray worker so remote actors can re-import it.
    PluginRegistry.load_external([str(Path(__file__).resolve().parent / 'opsd_plugin.py')])

    # SEGMENT 1 -- PROMPTS: read the raw rows; the resource estimator below sizes device groups off
    # the prompt lengths, and the prompt dataloader streams these messages to the rollout driver.
    # ``extras`` carries each row's privileged `teacher_prompt`.
    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)
    if not any((extra or {}).get('teacher_prompt') for extra in extras):
        # Without a privileged teacher view the distillation signal would be identically zero.
        raise ValueError(
            'OPSD requires a per-sample `teacher_prompt` dataset column carrying the privileged '
            'context (reference / rubric); no row provides one. Add it with a dataset plugin '
            '(opsd_plugin.py next to this file), or use rl_type gkd.')

    # SEGMENT 2 -- DEVICES: validation, the template, twinkle initialize (Ray), and the device-group
    # plan. distill_group_requests declares the frozen teacher group.
    template, resource_plan, auxiliary_meshes = initialize_rl_devices(
        configs, output_dir=output_dir, prompt_rows=prompt_rows,
        group_requests=lambda: distill_group_requests(rl_config))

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
    budget = rollout_step_budget(
        num_prompts=len(prompts), num_generations=rl_config.num_generations,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga,
        num_train_epochs=epochs, generation_batch_size=generation_batch_size,
        stream_batch_rows=batch_size)
    max_steps = resolve_rollout_max_steps(train_config.max_steps, budget, recipe='opsd-example')

    # SEGMENT 3 -- THE CLUSTER: every actor distillation trains with, built explicitly. cluster.model
    # = the student (Ray actors, LoRA); cluster.sampler = the weight-syncable vLLM engine generating
    # the student's rollouts; cluster.teachers = the frozen scorer; cluster.worker = the DistillWorker
    # that builds the teacher's privileged view per update and returns its logps as light training
    # kwargs; cluster.engine = publishes student weights to the sampler.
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

    # SEGMENT 5 -- THE LOOP (lmbda=1: every block is an on-policy student batch).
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
            sync()  # INITIAL PUBLICATION: the sampler must start from the student's weights (a
            # resumed / LoRA-initialised policy differs from what the engine loaded).
            for rows, facts in driver:
                reclaim()
                # THE TEACHER SIGNAL (the heart of distillation): train_distill_rows balances the
                # batch across ranks, then the worker runs the frozen teacher over the SAME response
                # tokens under the privileged teacher_prompt view and returns the signal as light
                # kwargs (refs, not tensors); use_student=True marks an on-policy update. Only whole
                # optimizer batches train -- the tail is dropped.
                lengths = [
                    p + r for p, r in zip(facts.get('prompt_lengths') or (), facts.get('response_lengths') or ())
                ]
                train_distill_rows(cluster, state, rows, lengths, True, train_batch_size=train_batch_size, save=save)
                # WEIGHT PUBLICATION: every sync_every batches, push the updated student weights to the
                # sampler so the next rollouts come from the new student (on-policy freshness).
                batches += 1
                finished = state.reached_max() or state.should_stop()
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
            rollout=cluster.rollout, remote_run=False, driver=driver, recipe='OPSD-example',
            auxiliary_closers=[
                (label, id(actor), close) for label, actor in owned
                if actor is not None and callable(close := getattr(actor, 'close', None))
            ])
    print(f'OPSD finished: {state.global_step} optimizer steps')


if __name__ == '__main__':
    main()
