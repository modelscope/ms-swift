# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any, Dict, Sequence


def sleep_for_rollout(sampler: Any, sleep_level: int, **kwargs: Any) -> Any:
    """Sleep a colocated sampler.

    ``0`` keeps the engine resident (no ``sleep`` call); ``1`` offloads vLLM weights to CPU and
    discards the KV cache; ``2`` discards both. Extra kwargs are forwarded and the return value
    is preserved so the caller can wait on a remote handle.
    """
    level = int(sleep_level)
    if level <= 0:
        return None
    return sampler.sleep(level=level, **kwargs)


def reclaim_shared_devices(model: Any, sampler: Any, *, sleep_level: int, companion_models: Sequence[Any] = ()) -> None:
    """Sleep the sampler, then bring the trainer and its companions back for the next training step.

    The other half of :func:`sync_weights_on_shared_devices`, run after the rollout: the sampler
    releases the device first, then the trainer's parameters (and optimizer state) are reloaded.
    """
    sleep_for_rollout(sampler, sleep_level)
    model.reload_to_gpu()
    for companion in companion_models:
        companion.reload_to_gpu()


def sync_weights_on_shared_devices(engine: Any,
                                   model: Any,
                                   sampler: Any,
                                   *,
                                   offload_kwargs: Dict[str, Any],
                                   sleep_level: int,
                                   merge_and_sync: bool = True) -> Any:
    """Sync weights while the trainer and the sampler share devices.

    The sync engine only moves weights; the device hand-off around it is the training loop's: the
    trainer returns its cached allocator blocks and reloads its parameters (both no-ops when it
    never left the device) and the sampler's weights wake before the transfer; the trainer is
    offloaded and the sampler's KV cache wakes after it. ``sleep_level`` 0 keeps the sampler
    resident, so nothing is woken. ``merge_and_sync`` selects the protocol the engine publishes
    with (False: base once, then adapter only). Returns the sync's result.
    """
    from twinkle.utils import collect

    # Backward's freed blocks are still reserved by the trainer's allocator; the sampler is
    # another process and needs them back before it restores its weights.
    collect(model.empty_cache())
    # Export reads live parameter views; a trainer offloaded so the sampler could initialize
    # holds empty views until its parameters are back on the device.
    model.reload_to_gpu()
    if sleep_level > 0:
        sampler.wake_up(tags=['weights'])
    result = engine.sync_weights(merge_and_sync=merge_and_sync)
    model.offload_to_cpu(**offload_kwargs)
    if sleep_level > 0:
        sampler.wake_up(tags=['kv_cache'])
    return result
