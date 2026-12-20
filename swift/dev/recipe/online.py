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
        model: TrainingModel,
        sampler: RolloutSampler,
        *,
        colocate: bool,
        companion_models: Sequence[TrainingModel] = (),
        on_lend: Optional[Callable[[], None]] = None,
) -> None:
    """Hand the policy's weights to the sampler; under colocate, swap the shared devices around it.

    The sync engine only moves weights. The device hand-off lives in the training loop, next to the
    half it already owns after the rollout (:func:`reclaim_training_devices`):
    :func:`~swift.dev.recipe.offload.sync_weights_on_shared_devices` runs the transfer between the
    trainer coming back on the device and leaving it again. Companion models are offloaded first
    so only the policy holds the shared devices while it publishes.
    """
    from swift.dev.builder.streaming import offload_kwargs
    from swift.dev.recipe.offload import sync_weights_on_shared_devices

    if not colocate:
        engine.sync_weights()
        return
    for companion in companion_models:
        companion.offload_to_cpu(**offload_kwargs(rollout_config))
    if companion_models and on_lend is not None:
        on_lend()
    sync_weights_on_shared_devices(
        engine, model, sampler, offload_kwargs=offload_kwargs(rollout_config), sleep_level=rollout_config.sleep_level)
    if on_lend is not None:
        on_lend()


def reclaim_training_devices(
        model: TrainingModel,
        sampler: RolloutSampler,
        rollout_config: RolloutConfig,
        *,
        companion_models: Sequence[TrainingModel] = (),
) -> None:
    """Sleep the sampler before restoring the policy and its trainable companions."""
    from swift.dev.recipe.offload import reclaim_shared_devices

    reclaim_shared_devices(model, sampler, sleep_level=rollout_config.sleep_level, companion_models=companion_models)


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
                state.model,
                sampler,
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
                if consumed_rows // epoch_rows > epochs_passed and not (state.reached_max() or state.should_stop()):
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
