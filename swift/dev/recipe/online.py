# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from swift.dev.recipe.utils import RolloutStepState, close_driver_preserving_error, streaming_driver_state

if TYPE_CHECKING:
    from ray import ObjectRef
    from twinkle.checkpoint_engine import CheckpointEngineManager
    from twinkle.data_format import InputFeature, Trajectory
    from twinkle.sampler import Sampler
    from twinkle_agentic.async_rl import ClusterAdapter, StreamingDriver
    from twinkle_agentic.async_rl.cluster_adapter import RLResourcePlan
    from twinkle_client.rollout import HTTPSampler

    from swift.dev.builder.remote import RemoteWeightSync
    from swift.dev.config import DistributedConfig, RolloutConfig
    from swift.dev.recipe.preparation import TrainingModel

    WeightSync = CheckpointEngineManager | RemoteWeightSync
    RolloutSampler = Sampler | HTTPSampler
    TrainingRows = list[Trajectory | InputFeature | ObjectRef]


def build_policy_stream(
    model: TrainingModel,
    sampler: RolloutSampler,
    rollout_config: RolloutConfig,
    distributed_config: DistributedConfig,
    resource_plan: Optional[RLResourcePlan],
    *,
    colocate: bool,
    lend: bool = True,
) -> tuple[WeightSync, Optional[ClusterAdapter]]:
    """Build the weight channel and optional adaptive adapter without changing rollout ownership."""
    from swift.dev.builder.streaming import build_checkpoint_manager, build_cluster_adapter

    if distributed_config.mode == 'remote':
        from swift.dev.builder.remote import RemoteWeightSync

        engine = RemoteWeightSync(model, sampler, versioned=rollout_config.async_mode != 'none')
    else:
        engine = build_checkpoint_manager(model, sampler, rollout_config, remote=True, colocate=colocate)
    adapter = None
    if resource_plan is not None and rollout_config.resource_mode == 'adaptive':
        adapter = build_cluster_adapter(
            resource_plan,
            rollout_config,
            model=model,
            sampler=sampler,
            checkpoint_manager=engine,
            **({
                'lend': False
            } if not lend else {}),
        )
    return engine, adapter


def publish_policy(
        engine: WeightSync,
        rollout_config: RolloutConfig,
        *,
        colocate: bool,
        companion_models: Sequence[TrainingModel] = (),
        on_lend: Optional[Callable[[], None]] = None,
) -> None:
    """Offload companion models before publishing only the policy's weights."""
    from swift.dev.builder.streaming import offload_kwargs

    if colocate and companion_models:
        for model in companion_models:
            model.offload_to_cpu(**offload_kwargs(rollout_config))
        if on_lend is not None:
            on_lend()
    engine.sync_weights()
    if colocate and on_lend is not None:
        on_lend()


def reclaim_training_devices(
        model: TrainingModel,
        sampler: RolloutSampler,
        rollout_config: RolloutConfig,
        *,
        companion_models: Sequence[TrainingModel] = (),
) -> None:
    """Sleep the sampler before restoring the policy and its trainable companions."""
    from swift.dev.recipe.offload import sleep_for_rollout

    sleep_for_rollout(sampler, rollout_config.sleep_level)
    model.reload_to_gpu()
    for companion in companion_models:
        companion.reload_to_gpu()


def fit_rollout(  # noqa: C901
        state: RolloutStepState,
        driver: StreamingDriver,
        sampler: RolloutSampler,
        engine: WeightSync,
        rollout_config: RolloutConfig,
        *,
        colocate: bool,
        train_batch: Callable[[TrainingRows, dict], None],
        companion_models: Sequence[TrainingModel] = (),
        before_rollout: Optional[Callable[[], bool]] = None,
        save: Optional[Callable[[str], Any]] = None,
        epoch_rows: Optional[int] = None,
        resumed_rows: int = 0,
) -> None:
    """Train delivered batches and publish by delivery count, not optimizer-step count.

    ``epoch_rows`` (rows one pass over the prompt pool delivers, for ``save_strategy='epoch'``)
    turns the delivery loop into an epoch-aware one: a save fires at the first delivery boundary
    at or past each multiple. The driver delivers lcm-quantized batches that can straddle an
    epoch boundary, so the save is bounded late by one delivery, never early. ``resumed_rows``
    seeds the row counter with what the restored driver had already handed, so a resumed run
    keeps its epoch cadence instead of restarting the count.
    """
    from twinkle.perf import span as perf_span

    # A plain StepState would silently restart the prompt stream on resume and leave the final
    # save without driver state; RolloutStepState carries both.
    assert isinstance(state, RolloutStepState), (
        f"fit_rollout needs a RolloutStepState to carry the streaming driver's state, got {type(state).__name__}")
    lent = False

    def mark_lent() -> None:
        nonlocal lent
        lent = True

    def sync(*, measured: bool = False) -> None:
        span = (perf_span('update_weights') if measured and not companion_models else nullcontext())
        with span:
            publish_policy(
                engine,
                rollout_config,
                colocate=colocate,
                companion_models=companion_models,
                on_lend=mark_lent,
            )

    def reclaim() -> None:
        nonlocal lent
        reclaim_training_devices(state.model, sampler, rollout_config, companion_models=companion_models)
        lent = False

    # GRPO publishes before its loop guard; PPO protects the companion offload, Distill the source draw.
    initial_outside = not companion_models and before_rollout is None
    if initial_outside:
        sync()
    batches = 0
    epoch_rows = int(epoch_rows) if epoch_rows else None
    consumed_rows = int(resumed_rows or 0)
    epochs_passed = consumed_rows // epoch_rows if epoch_rows else 0
    try:
        if not initial_outside:
            sync()
            if colocate:
                reclaim()
        if before_rollout is not None and not before_rollout():
            return
        if not initial_outside:
            sync()
        if state.resume_driver_state is not None:
            # After the publication above and before the first batch: the saved queries come back
            # as fresh rollouts, so they must generate with the restored weights.
            driver.load_state_dict(state.resume_driver_state)
            state.resume_driver_state = None
        state.begin_rollout_iteration()
        for rows, facts in driver:
            if colocate:
                reclaim()
            state.observe_rollout_batch(facts)
            train_batch(rows, facts)
            batches += 1
            if state.save_on_epoch_end and save is not None and epoch_rows:
                consumed_rows += len(rows)
                if consumed_rows // epoch_rows > epochs_passed and not (state.reached_max()
                                                                        or state.should_stop()):
                    # A run ending here is covered by the final save (same weights, no best-model
                    # reload in this family), so only an epoch completed before the end saves.
                    epochs_passed = consumed_rows // epoch_rows
                    save(f'checkpoint-{state.global_step}')
            if before_rollout is not None and not before_rollout():
                break
            finished = state.reached_max() or state.should_stop()
            interval = rollout_config.parameter_sync_step
            publish = not finished and batches % interval == 0
            if publish:
                sync(measured=True)
            state.fold_iteration_metrics(publications=int(publish), terminal=finished)
            if finished:
                break
            state.begin_rollout_iteration()
    finally:
        # close() releases the driver's actor pool, after which state_dict() is unreadable. Capture
        # the driver's state beforehand so the final checkpoint save can persist it.
        state.final_driver_state = streaming_driver_state(driver)
        stats = close_driver_preserving_error(driver)
        state.stream_stats = stats
        if lent:
            reclaim()
