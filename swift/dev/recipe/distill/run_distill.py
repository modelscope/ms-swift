# Copyright (c) ModelScope Contributors. All rights reserved.
# The distillation recipes' visible training main: five segments, then ONE loop over the streaming driver.
from __future__ import annotations
import random
import sys
from typing import TYPE_CHECKING, Any, Callable, List, Optional

from swift.dev.recipe.batching import balance_update, optimizer_batch_slices
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.distill.assembly import (
    DISTILL_SIGNALS,
    build_distill_driver,
    distill_encode_row,
    distill_group_requests,
    distill_off_policy_rows,
    initialize_distill_cluster,
)
from swift.dev.recipe.distill.signal import teacher_signal
from swift.dev.recipe.online import fit_rollout
from swift.dev.recipe.resources import DistillResources
from swift.dev.recipe.utils import (
    Checkpointer,
    RolloutStepState,
    finalize_rl_resources,
    initialize_rl_devices,
    load_prompt_rows,
    restore_rollout_state,
    rollout_batch_geometry,
    rollout_component_states,
    resume_training,
)
from swift.dev.utils.logger import get_logger
from swift.dev.utils.scoring import copy_inputs

if TYPE_CHECKING:
    from swift.dev.config import (
        CheckpointConfig,
        DatasetConfig,
        DistributedConfig,
        GenerationConfig,
        LoggingConfig,
        MegatronConfig,
        ModelConfig,
        MoEConfig,
        QuantizeConfig,
        RewardConfig,
        RLConfig,
        RolloutConfig,
        TemplateConfig,
        TrainConfig,
        TunerConfig,
    )

logger = get_logger()

#: The checkpoint's component key for the off-policy side of the mix: the ``lmbda`` draws taken so far,
#: the position of the dataset rows drawn (the loader's own ``get_state``) and the optimizer steps
#: left in the off-policy block being trained.
OFF_POLICY_STATE_KEY = "distill_off_policy"


def train_distill_rows(
    cluster: DistillResources,
    state: RolloutStepState,
    trajs: List[Any],
    lengths: Optional[List[int]],
    use_student: bool,
    *,
    train_batch_size: int,
    save: Optional[Callable[[str], Any]],
) -> int:
    """Submit full GA updates, dropping the tail; both models split micro-batches internally.

    ``trajs`` are the driver's trajectories (on-policy, with the batch summary's row lengths) or
    encoded dataset rows (off-policy, ``lengths`` None).
    """
    update_batch_size = train_batch_size * state.ga
    dropped = len(trajs) % update_batch_size
    if dropped:
        logger.warning(
            f"Dropping {dropped} distillation samples that cannot fill an optimizer batch of {update_batch_size}."
        )
    optimizer_steps = 0
    micro_batch_size = train_batch_size // cluster.model.device_mesh.data_world_size
    for lo, hi in optimizer_batch_slices(len(trajs), train_batch_size, state.ga):
        if state.reached_max() or state.should_stop():
            break
        update = trajs[lo:hi]
        state.micro_step += (hi - lo) // train_batch_size
        update, balance_metrics = balance_update(
            state,
            update,
            None if lengths is None else lengths[lo:hi],
            micro_batch_kwargs={"micro_batch_size": micro_batch_size},
        )
        # The driver issues the teacher forward; its logits / logps stay references inside these kwargs.
        signal = teacher_signal(cluster, update, use_student)
        # Mirror the SFT per-step callback dispatch (defect121): fan on_step_begin / on_pre_optimizer_step /
        # on_optimizer_step, not only on_step_end via step_tail.
        state.publish_state()
        state.handler.on_step_begin()
        cluster.model.forward_backward(
            inputs=copy_inputs(update), gradient_accumulation_steps=1, micro_batch_size=micro_batch_size, **signal
        )
        state.handler.on_pre_optimizer_step()
        cluster.model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
        state.handler.on_optimizer_step()
        state.record(extra_metrics=balance_metrics)
        optimizer_steps += 1
        state.step_tail(save=save)
    return optimizer_steps


def run_distill(
    model_config: "ModelConfig",
    template_config: "TemplateConfig",
    dataset_config: "DatasetConfig",
    train_config: "TrainConfig",
    distributed_config: "DistributedConfig",
    checkpoint_config: "CheckpointConfig",
    rollout_config: "RolloutConfig",
    rl_config: "RLConfig",
    reward_config: Optional["RewardConfig"] = None,
    tuner_config: Optional["TunerConfig"] = None,
    generation_config: Optional["GenerationConfig"] = None,
    logging_config: Optional["LoggingConfig"] = None,
    quantize_config: Optional["QuantizeConfig"] = None,
    megatron_config: Optional["MegatronConfig"] = None,
    moe_config: Optional["MoEConfig"] = None,
    *,
    output_dir: str = "output",
    _save_final: bool = True,
) -> List[dict]:
    """The distillation family's five-segment main (gkd / opsd / mopd via ``rl_config.rl_type``)."""
    configs = RecipeConfigs(
        model=model_config,
        template=template_config,
        dataset=dataset_config,
        train=train_config,
        distributed=distributed_config,
        checkpoint=checkpoint_config,
        rollout=rollout_config,
        rl=rl_config,
        reward=reward_config,
        tuner=tuner_config,
        generation=generation_config,
        logging=logging_config,
        quantize=quantize_config,
        megatron=megatron_config,
        moe=moe_config,
    )
    if rl_config.rl_type not in DISTILL_SIGNALS:
        raise ValueError(f"run_distill expects rl_type gkd/opsd/mopd, got {rl_config.rl_type!r}.")
    signal = DISTILL_SIGNALS[rl_config.rl_type]
    if not 0.0 <= rl_config.lmbda <= 1.0:
        raise ValueError(f"distillation lmbda must be in [0, 1], got {rl_config.lmbda}.")
    # segment 1: prompts (the resource estimator reads the prompt lengths off the loaded rows).
    raw_rows = load_prompt_rows(dataset_config)
    # segment 2: devices (configs + template + twinkle + perf; an estimate rewrites the parallel sizes).
    template, resource_plan, auxiliary_meshes = initialize_rl_devices(
        configs, output_dir=output_dir, prompt_rows=raw_rows, group_requests=lambda: distill_group_requests(rl_config)
    )
    # The OFF-POLICY rows: the dataset rows that carry their own assistant completion. They stay the
    # loaded dataset (a filtered view); an off-policy block encodes its rows as it draws them.
    off_policy_rows = distill_off_policy_rows(raw_rows)
    if rl_config.lmbda < 1.0 and not len(off_policy_rows):
        raise ValueError(
            f"{rl_config.rl_type} with lmbda < 1 distils some rounds on the dataset's own "
            "completions, but no dataset row carries an assistant completion. Add "
            "completions, or set lmbda=1 for purely on-policy distillation."
        )
    if rl_config.rl_type == "opsd" and "teacher_prompt" not in getattr(raw_rows, "column_names", ()):
        # Without a privileged teacher view the distillation signal would be identically zero.
        raise ValueError(
            "OPSD requires a per-sample `teacher_prompt` dataset column carrying the "
            "privileged context (reference/rubric). None of the rows provide it. Add it "
            "via a dataset plugin (see examples/rl/opsd), or use --rl_type gkd."
        )
    remote_run = distributed_config.mode == "remote"
    # Distillation replays each batch once (no num_iterations analogue).
    geometry = rollout_batch_geometry(
        configs,
        resource_plan=resource_plan,
        num_prompts=len(raw_rows),
        num_generations=rl_config.num_generations,
        num_iterations=1,
        recipe="run_distill",
    )
    train_batch_size, batch_size, max_steps = geometry.train_batch_size, geometry.batch_size, geometry.max_steps
    num_train_epochs = geometry.epochs
    # segment 3: the cluster -- every actor distillation trains with, built explicitly, nothing hidden.
    cluster = initialize_distill_cluster(
        configs,
        template=template,
        max_steps=max_steps,
        signal=signal,
        train_batch_size=train_batch_size,
        batch_size=batch_size,
        resource_plan=resource_plan,
        auxiliary_meshes=auxiliary_meshes,
    )
    # segment 4: dataloader + the dissolved step cadence + the save closure.
    from swift.dev.builder import build_lazy_dataloader, build_prompt_dataloader
    from swift.dev.builder.optimizer import resolve_max_grad_norm

    dataloader = build_prompt_dataloader(
        raw_rows,
        system=template_config.system,
        seed=dataset_config.data_seed,
        shuffle=dataset_config.train_dataloader_shuffle,
        batch_size=geometry.generation_batch_size,
    )

    # A RolloutStepState, like the policy recipes: the loop runs through ``fit_rollout``, which hands
    # the restored driver state back and leaves the pre-close snapshot here for the final save.
    state = RolloutStepState(
        cluster.model,
        train_config,
        padding_free=template_config.padding_free,
        dp_balance=train_config.dp_balance,
        gradient_accumulation_steps=train_config.gradient_accumulation_steps,
        max_steps=max_steps,
        max_grad_norm=resolve_max_grad_norm(train_config),
        logging_config=logging_config,
        output_dir=output_dir,
        save_steps=checkpoint_config.save_steps,
        manual_gc=bool(megatron_config and megatron_config.manual_gc),
        manual_gc_steps=megatron_config.manual_gc_steps if megatron_config else 0,
        empty_cache_steps=train_config.torch_empty_cache_steps,
    )

    # Same contract as the policy recipes: the driver's own state is what a resume hands back,
    # with the rows of the delivery in training the checkpoint already covers.
    # The off-policy stream position is this recipe's own (the driver only tracks the on-policy
    # stream), so it is saved beside the rollout state and restored before the loop resumes.
    off_policy = build_lazy_dataloader(
        off_policy_rows, distill_encode_row(template), seed=dataset_config.data_seed,
        shuffle=dataset_config.train_dataloader_shuffle)
    # The lmbda draw sequence: block ``d`` draws from ``Random(seed + d)``, so the count replays it.
    draws = 0
    # The driver tracks the on-policy stream only, and its last delivery stays unacknowledged until
    # the next pull: a checkpoint taken inside an off-policy block must not describe that delivery
    # -- trained in full already -- as partly trained, or the resume trains its tail rows twice.
    training_driver_batch = False
    # Optimizer steps left in the off-policy block being trained (0 outside one). The block's rows
    # are drawn per optimizer step, never ahead of the training, so the loader position is exact at
    # any checkpoint; the step count is what tells a resume that the block's remaining steps stay
    # off-policy instead of drawing a new source.
    off_steps_left = 0
    ckpts = Checkpointer(
        cluster.model, state, checkpoint_config, dataset_config, distributed_config, tuner_config,
        output_dir=output_dir,
        component_states=lambda: {
            **rollout_component_states(
                driver, cluster.engine,
                trained_rows=geometry.trained_rows(state.global_step) if training_driver_batch else batch_size,
                final_driver_state=state.final_driver_state),
            OFF_POLICY_STATE_KEY: {
                "draws": draws, "loader": off_policy.get_state(), "steps_left": off_steps_left},
        },
    )
    # Before any training step: a base-modifying LoRA init (pissa ...) needs its initial snapshot.
    ckpts.snapshot_initial_adapter()

    if checkpoint_config.resume_from_checkpoint:
        progress = resume_training(
            cluster.model,
            checkpoint_config=checkpoint_config,
            distributed_config=distributed_config,
            megatron_config=megatron_config,
            tuner_config=tuner_config,
            dataloader=dataloader,
        )
        state.global_step, state.micro_step = progress.global_step, progress.micro_step
        # The weight manager's saved version is back before the first publication; the driver's own
        # state waits for fit_rollout, which applies it once the restored weights are published.
        state.resume_driver_state = restore_rollout_state(progress.component_states, engine=cluster.engine)
        off_policy_state = progress.component_states.get(OFF_POLICY_STATE_KEY) or {}
        draws = int(off_policy_state.get("draws") or 0)
        off_steps_left = int(off_policy_state.get("steps_left") or 0)
        off_policy.load_state(off_policy_state.get("loader"))
    # The driver is built after the resume, so it starts from the restored run.
    from swift.dev.recipe.utils import resolve_driver_batch_budget
    driver = build_distill_driver(
        configs,
        cluster=cluster,
        prompt_dataloader=dataloader,
        batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        max_steps=resolve_driver_batch_budget(
            max_steps, geometry.steps_per_batch,
            resume_driver_state=state.resume_driver_state, global_step=state.global_step,
            batch_size=batch_size),
    )
    from twinkle.perf import Perf

    from swift.dev.recipe.utils import filter_perf_actors

    if not remote_run and Perf.initialize(
        filter_perf_actors(
            {
                "model": cluster.model,
                "sampler": cluster.sampler,
                **{f"teacher_{index}": teacher for index, teacher in enumerate(cluster.teachers)},
            }
        )
    ):
        logger.info("[perf] profiling enabled for the online %s loop.", rl_config.rl_type.upper())
    # segment 5: ONE visible loop (every placement and lmbda rides the stream). Every block of
    # ``batch_size`` rows draws its source: with probability ``lmbda`` the student's next driver batch
    # (on-policy), otherwise the next ``batch_size`` dataset completions (off-policy, GKD adds its
    # supervised CE term). The draws before each on-policy block run first, so the weight sync --
    # which, colocated, hands the devices to the sampler -- happens only right before the driver is
    # asked for a batch.
    def train_off_policy() -> bool:
        """Train dataset blocks until a block draws the student; ``False`` once training must stop."""
        nonlocal draws, off_steps_left
        while not (state.reached_max() or state.should_stop()):
            if off_steps_left == 0:
                student_block = random.Random(configs.train.seed + draws).random() < rl_config.lmbda
                draws += 1
                if student_block:
                    return True
                off_steps_left = geometry.steps_per_batch
            # width: the update's rows plus, on the block's last step, the rows no update can fill
            # (the block is as wide as a delivery); train_distill_rows drops them.
            update_batch_size = train_batch_size * state.ga
            width = (
                update_batch_size
                if off_steps_left > 1
                else batch_size - (geometry.steps_per_batch - 1) * update_batch_size
            )
            off_steps_left -= 1
            rows = off_policy.next_batch(width)
            if len(rows) < width:
                # The dataset is shorter than a block: every row of it is already in hand.
                off_steps_left = 0
            train_distill_rows(cluster, state, rows, None, False, train_batch_size=train_batch_size, save=ckpts.save)
        return False

    def train_batch(batch, batch_facts):
        nonlocal training_driver_batch
        training_driver_batch = True
        try:
            lengths = [
                p + r for p, r in zip(batch_facts.get("prompt_lengths") or (), batch_facts.get("response_lengths") or ())
            ]
            train_distill_rows(cluster, state, batch, lengths, True, train_batch_size=train_batch_size, save=ckpts.save)
        finally:
            training_driver_batch = False

    state.handler.on_train_begin()
    try:
        fit_rollout(
            state,
            driver,
            cluster.sampler,
            cluster.engine,
            rollout_config,
            colocate=cluster.colocate,
            train_batch=train_batch,
            before_rollout=train_off_policy,
        )
        state.handler.on_train_end()
        ckpts.final(enabled=_save_final)
    finally:
        finalize_rl_resources(
            state,
            resources=cluster,
            remote_run=remote_run,
            driver=driver,
            recipe=rl_config.rl_type.upper(),
            finish=lambda: state.finish_metrics(status="failed" if sys.exc_info()[0] is not None else "loop_completed"),
        )
    return state.history


def run_gkd(
    model_config: "ModelConfig",
    template_config: "TemplateConfig",
    dataset_config: "DatasetConfig",
    train_config: "TrainConfig",
    distributed_config: "DistributedConfig",
    checkpoint_config: "CheckpointConfig",
    rollout_config: "RolloutConfig",
    rl_config: "RLConfig",
    **kwargs: Any,
) -> List[dict]:
    """GKD: on-policy distillation against a teacher's full-vocab logits (signal='logits')."""
    return run_distill(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        rollout_config,
        rl_config,
        **kwargs,
    )


def run_opsd(
    model_config: "ModelConfig",
    template_config: "TemplateConfig",
    dataset_config: "DatasetConfig",
    train_config: "TrainConfig",
    distributed_config: "DistributedConfig",
    checkpoint_config: "CheckpointConfig",
    rollout_config: "RolloutConfig",
    rl_config: "RLConfig",
    **kwargs: Any,
) -> List[dict]:
    """OPSD: on-policy self-distillation under a privileged teacher view (signal='logps')."""
    return run_distill(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        rollout_config,
        rl_config,
        **kwargs,
    )


def run_mopd(
    model_config: "ModelConfig",
    template_config: "TemplateConfig",
    dataset_config: "DatasetConfig",
    train_config: "TrainConfig",
    distributed_config: "DistributedConfig",
    checkpoint_config: "CheckpointConfig",
    rollout_config: "RolloutConfig",
    rl_config: "RLConfig",
    **kwargs: Any,
) -> List[dict]:
    """MOPD: multi-teacher on-policy distillation, K weighted teacher channels (signal='multi_logps')."""
    return run_distill(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        rollout_config,
        rl_config,
        **kwargs,
    )
