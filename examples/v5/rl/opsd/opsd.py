# Copyright (c) ModelScope Contributors. All rights reserved.
# OPSD (On-Policy Self-Distillation) with the whole training process written out. The STUDENT
# generates its own answers (on-policy rollouts); a TEACHER scores those same answer tokens under a
# PRIVILEGED view -- the question PLUS a reference solution the student never sees (the dataset's
# `teacher_prompt` column). The student matches the teacher's per-token log-probabilities
# (signal='logps'; opsd_reverse=True selects the reverse-KL direction). No full-vocab logits
# transfer, no reward model: the loss falling is the convergence signal.
# Run (online RL runs on Ray):  CUDA_VISIBLE_DEVICES=0,1 python examples/v5/rl/opsd/opsd.py
import math
from pathlib import Path


from swift.dev.builder import build_prompt_dataloader
from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    LoggingConfig,
    ModelConfig,
    RewardConfig,
    RLConfig,
    RolloutConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.recipe.batching import optimizer_batch_slices
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.distill.assembly import (
    DISTILL_SIGNALS,
    build_distill_driver,
    distill_group_requests,
    initialize_distill_cluster,
)
from swift.dev.recipe.distill.signal import teacher_signal
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.utils import (
    Checkpointer,
    StepState,
    close_driver_preserving_error,
    finalize_rl_resources,
    initialize_rl_devices,
    prompt_rows_from_dataset,
    rollout_batch_geometry,
)
from swift.dev.utils.logger import get_logger
from swift.dev.utils.plugin import PluginRegistry
from swift.dev.utils.scoring import copy_inputs

OUTPUT_DIR = 'output/opsd'
logger = get_logger()


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects: the same knob values as opsd.sh."""
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16', attn_impl='flash_attention_2'),
        template=TemplateConfig(template='qwen3_5', max_length=8192),
        # Registered by opsd_plugin.py: NuminaMath-TIR with a derived `teacher_prompt` column
        # (a dataset that already ships the column needs no plugin).
        dataset=DatasetConfig(dataset=['opsd_numina#5000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=1,
            learning_rate=2e-5, warmup_ratio=0.05, gradient_checkpointing=True,
        ),
        distributed=DistributedConfig(mode='ray', backend='hf', nproc_per_node=2),
        checkpoint=CheckpointConfig(
            output_dir=OUTPUT_DIR, add_version=False, save_steps=10, save_total_limit=2, save_only_model=True),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        # Algorithm knobs: teacher_model = the frozen scorer; lmbda=1 (purely on-policy); opsd_reverse = the
        # reverse-KL direction; num_generations=1 (no group); sampling_temperature scales the ROLLOUT.
        rl=RLConfig(
            rl_type='opsd', teacher_model=['Qwen/Qwen3.5-4B'],
            lmbda=1.0, opsd_reverse=True, num_generations=1, sampling_temperature=1.0,
            max_completion_length=2048,
        ),
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.5),
        reward=RewardConfig(),  # distillation scores no outcome channel
    )


def main() -> None:
    configs = build_configs()
    train, rollout, rl = configs.train, configs.rollout, configs.rl
    ga = train.gradient_accumulation_steps

    # PLUGIN LOAD (the CLI's --external_plugins equivalent): opsd_plugin.py registers the
    # `opsd_numina` dataset, whose loader derives each row's privileged `teacher_prompt`.
    PluginRegistry.load_external([str(Path(__file__).resolve().parent / 'opsd_plugin.py')])


    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)
    if not any((extra or {}).get('teacher_prompt') for extra in extras):
        # Without a privileged teacher view the distillation signal would be identically zero.
        raise ValueError(
            'OPSD requires a per-sample `teacher_prompt` dataset column carrying the privileged '
            'context (reference / rubric); no row provides one. Add it with a dataset plugin '
            '(opsd_plugin.py next to this file), or use rl_type gkd.')

    template, resource_plan, meshes = initialize_rl_devices(
        configs, output_dir=OUTPUT_DIR, prompt_rows=prompt_rows,
        group_requests=lambda: distill_group_requests(rl),
    )
    geometry = rollout_batch_geometry(
        configs, resource_plan=resource_plan, num_prompts=len(prompts),
        num_generations=rl.num_generations, num_iterations=1, recipe='opsd-example',
    )
    train_batch_size = geometry.train_batch_size

    # COMPONENTS: model = the student; sampler = the vLLM engine generating its rollouts; teachers =
    # the frozen scorer(s), scored by teacher_signal below; engine = publishes student weights.
    cluster = initialize_distill_cluster(
        configs, template=template, max_steps=geometry.max_steps, signal=DISTILL_SIGNALS[rl.rl_type],
        train_batch_size=train_batch_size, batch_size=geometry.batch_size,
        resource_plan=resource_plan, auxiliary_meshes=meshes)
    dp = cluster.model.device_mesh.data_world_size

    dataloader = build_prompt_dataloader(
        prompts, extras, seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle, batch_size=geometry.generation_batch_size)
    driver = build_distill_driver(
        configs, cluster=cluster, prompt_dataloader=dataloader, batch_size=geometry.batch_size,
        num_train_epochs=geometry.epochs, max_steps=math.ceil(geometry.max_steps / geometry.steps_per_batch))

    # STEP METRICS + CHECKPOINTS.
    state = StepState(
        cluster.model, train, padding_free=configs.template.padding_free, gradient_accumulation_steps=ga,
        max_steps=geometry.max_steps, max_grad_norm=resolve_max_grad_norm(train),
        logging_config=configs.logging, output_dir=OUTPUT_DIR, save_steps=configs.checkpoint.save_steps)
    ckpts = Checkpointer(
        cluster.model, state, configs.checkpoint, configs.dataset, configs.distributed, configs.tuner,
        output_dir=OUTPUT_DIR, component_states=lambda: {'training': {'micro_step': state.micro_step}})
    ckpts.snapshot_initial_adapter()

    micro_batch_size = train_batch_size // dp
    update_batch_size = train_batch_size * ga
    lent = False

    def mark_lent() -> None:
        nonlocal lent
        lent = True

    def sync() -> None:
        # WEIGHT PUBLICATION: push the student weights to the sampler. Under colocate the publication
        # wakes the sampler and it takes the GPUs; the trainer stays offloaded until reclaim().
        publish_policy(cluster.engine, rollout, colocate=cluster.colocate, on_lend=mark_lent)

    def reclaim() -> None:
        # COLOCATE HANDOVER: sleep the sampler and reload the student for the update.
        nonlocal lent
        if lent:
            reclaim_training_devices(cluster.model, cluster.sampler, rollout)
            lent = False

    state.handler.on_train_begin()
    try:
        try:
            sync()  # INITIAL PUBLICATION: the sampler must start from the student's weights.
            for rows, facts in driver:
                reclaim()
                # THE TEACHER SIGNAL (the heart of distillation): the driver issues the teacher
                # forward(s) over the SAME response tokens under the privileged teacher_prompt view; the teacher output rides
                # the kwargs as references (the driver never holds it). Only whole optimizer batches
                # train; the tail that cannot fill one is dropped.
                dropped = len(rows) % update_batch_size
                if dropped:
                    logger.warning(
                        f'Dropping {dropped} distillation samples that cannot fill an optimizer batch of '
                        f'{update_batch_size}.')
                for lo, hi in optimizer_batch_slices(len(rows), train_batch_size, ga):
                    if state.reached_max() or state.should_stop():
                        break
                    update = rows[lo:hi]
                    state.begin_step((hi - lo) // train_batch_size)
                    signal = teacher_signal(cluster, update, True)
                    cluster.model.forward_backward(
                        inputs=copy_inputs(update), gradient_accumulation_steps=1,
                        micro_batch_size=micro_batch_size, **signal)
                    state.before_optimizer_step()
                    cluster.model.clip_grad_and_step(
                        max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
                    state.end_step(save=ckpts.save)
                sync()  # the next rollouts come from the new student (on-policy freshness)
                if state.reached_max() or state.should_stop():
                    break
        finally:
            # TEARDOWN in fixed order: close the driver and return the lent devices first (a cleanup
            # error must not mask a training exception), then close the tracker, save the final
            # checkpoint and release every actor the cluster owns.
            close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
        ckpts.final()
    finally:
        finalize_rl_resources(state, resources=cluster, remote_run=False, driver=driver, recipe='OPSD-example')
    print(f'OPSD finished: {state.global_step} optimizer steps; checkpoints under {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
