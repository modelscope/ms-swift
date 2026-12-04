# Copyright (c) ModelScope Contributors. All rights reserved.
# GKD (Generalized Knowledge Distillation) with the whole training process written out. The STUDENT
# generates its own answers (on-policy rollouts) AND sometimes trains on the dataset's own
# completions (off-policy); a FROZEN teacher scores the same response tokens with FULL-VOCAB LOGITS
# (signal='logits'), and the student matches them via a generalized Jensen-Shannon divergence (beta
# interpolates the teacher / student mixture). lmbda is the ON-POLICY FRACTION: each training block
# flips a seeded coin -- heads = the student's next rollout batch, tails = the next dataset-completion
# block (which also gets GKD's supervised CE term, via the teacher signal's use_student=False).
# Temperature: the student samples at sampling_temperature; distill_temperature softens the
# divergence. The distillation paths never read GenerationConfig.temperature.
# Convergence signal: the loss falling (it IS the teacher-student divergence; there is no reward).
# Run (online RL runs on Ray):  CUDA_VISIBLE_DEVICES=0,1 python examples/v5/rl/gkd/gkd.py
import math
import random

from swift.dev.builder import build_lazy_dataloader, build_prompt_dataloader
from swift.dev.recipe.distill.run_distill import OFF_POLICY_STATE_KEY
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
    distill_encode_row,
    distill_off_policy_rows,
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
    load_prompt_rows,
    rollout_batch_geometry,
)
from swift.dev.utils.logger import get_logger
from swift.dev.utils.scoring import copy_inputs

OUTPUT_DIR = 'output/gkd'
logger = get_logger()


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects: the same knob values as gkd.sh."""
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16', attn_impl='flash_attention_2'),  # the STUDENT
        template=TemplateConfig(template='qwen3_5', max_length=8192),
        # alpaca rows carry assistant completions -- required for the lmbda<1 off-policy blocks.
        dataset=DatasetConfig(dataset=['AI-ModelScope/alpaca-gpt4-data-zh#5000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=1,
            learning_rate=2e-5, warmup_ratio=0.05, gradient_checkpointing=True,
        ),
        distributed=DistributedConfig(mode='ray', backend='hf', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir=OUTPUT_DIR, add_version=False, save_steps=10, save_total_limit=2, save_only_model=True),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        # Algorithm knobs: teacher_model = the frozen logits scorer; lmbda = on-policy fraction (the
        # coin draw); beta = the JSD mixture interpolation; distill_temperature softens the divergence;
        # sampling_temperature = the rollout sampling heat.
        rl=RLConfig(
            rl_type='gkd', teacher_model=['Qwen/Qwen3.5-9B'],
            lmbda=0.5, beta=0.5, num_generations=1, sampling_temperature=1.0,
            max_completion_length=2048,
        ),
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.5),
        reward=RewardConfig(),  # distillation scores no outcome channel
    )


def main() -> None:
    configs = build_configs()
    train, rollout, rl = configs.train, configs.rollout, configs.rl
    ga = train.gradient_accumulation_steps

    prompt_rows = load_prompt_rows(configs.dataset)
    template, resource_plan, meshes = initialize_rl_devices(
        configs, output_dir=OUTPUT_DIR, prompt_rows=prompt_rows,
        group_requests=lambda: distill_group_requests(rl),
    )
    # The OFF-POLICY rows: the dataset rows that carry their own assistant completion (lmbda<1 trains
    # some blocks on these instead of rollouts); each is encoded when a block draws it.
    off_policy_rows = distill_off_policy_rows(prompt_rows)
    if rl.lmbda < 1.0 and not len(off_policy_rows):
        raise ValueError(
            'GKD with lmbda < 1 distils some blocks on the dataset\'s own completions, but no dataset '
            'row carries an assistant completion. Add completions, or set lmbda=1 for purely on-policy '
            'distillation.')
    geometry = rollout_batch_geometry(
        configs, resource_plan=resource_plan, num_prompts=len(prompt_rows),
        num_generations=rl.num_generations, num_iterations=1, recipe='gkd-example',
    )
    train_batch_size = geometry.train_batch_size

    # COMPONENTS: model = the student; sampler = the vLLM engine generating its rollouts; teachers =
    # the frozen scorer, scored by teacher_signal below; engine = publishes student weights.
    cluster = initialize_distill_cluster(
        configs, template=template, max_steps=geometry.max_steps, signal=DISTILL_SIGNALS[rl.rl_type],
        train_batch_size=train_batch_size, batch_size=geometry.batch_size,
        resource_plan=resource_plan, auxiliary_meshes=meshes)
    dp = cluster.model.device_mesh.data_world_size

    dataloader = build_prompt_dataloader(
        prompt_rows, system=configs.template.system, seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle, batch_size=geometry.generation_batch_size)
    driver = build_distill_driver(
        configs, cluster=cluster, prompt_dataloader=dataloader, batch_size=geometry.batch_size,
        num_train_epochs=geometry.epochs, max_steps=math.ceil(geometry.max_steps / geometry.steps_per_batch))

    # STEP METRICS + CHECKPOINTS.
    state = StepState(
        cluster.model, train, padding_free=configs.template.padding_free, gradient_accumulation_steps=ga,
        max_steps=geometry.max_steps, max_grad_norm=resolve_max_grad_norm(train),
        logging_config=configs.logging, output_dir=OUTPUT_DIR, save_steps=configs.checkpoint.save_steps)
    # The off-policy stream position is this example's own (the driver only tracks the on-policy
    # stream), so it is saved beside the training state and restored before the loop resumes.
    off_policy = build_lazy_dataloader(
        off_policy_rows, distill_encode_row(template), seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle)
    draws = 0
    ckpts = Checkpointer(
        cluster.model, state, configs.checkpoint, configs.dataset, configs.distributed, configs.tuner,
        output_dir=OUTPUT_DIR, component_states=lambda: {
            'training': {'micro_step': state.micro_step},
            OFF_POLICY_STATE_KEY: {'draws': draws, 'loader': off_policy.get_state()}})
    ckpts.snapshot_initial_adapter()

    micro_batch_size = train_batch_size // dp
    update_batch_size = train_batch_size * ga

    def train_update(update, use_student: bool) -> None:
        # ONE OPTIMIZER UPDATE: the driver issues the frozen teacher forward (its logits stay references
        # inside the kwargs -- the driver never holds them), then the student step. Only whole optimizer
        # batches train; the tail that cannot fill one is dropped.
        dropped = len(update) % update_batch_size
        if dropped:
            logger.warning(f'Dropping {dropped} distillation samples that cannot fill an optimizer batch of {update_batch_size}.')
        for lo, hi in optimizer_batch_slices(len(update), train_batch_size, ga):
            if state.reached_max() or state.should_stop():
                break
            rows = update[lo:hi]
            state.begin_step((hi - lo) // train_batch_size)
            signal = teacher_signal(cluster, rows, use_student)
            cluster.model.forward_backward(
                inputs=copy_inputs(rows), gradient_accumulation_steps=1, micro_batch_size=micro_batch_size, **signal)
            state.before_optimizer_step()
            cluster.model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
            state.end_step(save=ckpts.save)

    def train_off_policy() -> bool:
        """Train dataset blocks until a block draws the student; False once training must stop."""
        nonlocal draws
        while not (state.reached_max() or state.should_stop()):
            student_block = random.Random(train.seed + draws).random() < rl.lmbda
            draws += 1
            if student_block:
                return True
            rows = off_policy.next_batch(geometry.batch_size)
            train_update(rows, use_student=False)  # OFF-POLICY: dataset completions, with the CE term
        return False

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
            if train_off_policy():
                sync()  # INITIAL PUBLICATION: the sampler must start from the student's weights.
                for rows, facts in driver:
                    reclaim()
                    train_update(rows, use_student=True)  # ON-POLICY: the student's own rollouts
                    # The next block's draws run before the publication, so the devices go to the
                    # sampler only right before the driver is asked for a batch.
                    roll = train_off_policy()
                    if not roll or state.reached_max() or state.should_stop():
                        break
                    sync()  # the next rollouts come from the new student
        finally:
            # TEARDOWN in fixed order: close the driver and return the lent devices first (a cleanup
            # error must not mask a training exception), then close the tracker, save the final
            # checkpoint and release every actor the cluster owns.
            close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
        ckpts.final()
    finally:
        finalize_rl_resources(state, resources=cluster, remote_run=False, driver=driver, recipe='GKD-example')
    print(f'GKD finished: {state.global_step} optimizer steps; checkpoints under {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
