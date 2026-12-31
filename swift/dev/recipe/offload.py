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
                                   merge_and_sync: bool = True,
                                   skip_base_sync: bool = False) -> Any:
    """Sync weights while the trainer and the sampler share devices.

    The sync engine only moves weights; the device hand-off around it is the training loop's: the
    trainer returns its cached allocator blocks, the sampler releases its KV cache, and the
    trainer reloads its parameters (both no-ops when it never left the device); the sampler's
    weights wake before the transfer, the trainer is offloaded and the KV cache wakes after it.
    ``sleep_level`` 0 keeps the sampler resident, so nothing is woken. ``merge_and_sync`` selects
    the protocol the engine publishes with (False: base once, then adapter only); ``skip_base_sync``
    marks the base as already on the sampler, so even the first call sends the adapter alone. Returns
    the sync's result.
    """
    from twinkle.utils import collect

    resident = not offload_kwargs.get('offload_model', True) and not offload_kwargs.get('offload_optimizer', True)
    # Backward's freed blocks are still reserved by the trainer's allocator; the sampler is
    # another process and needs them back before it restores its weights. A sleep-0 sampler keeps
    # its KV cache, so nothing needs those blocks back.
    if sleep_level != 0 or not resident:
        collect(model.empty_cache())
    # The first sync precedes any rollout, so the sampler is still awake holding its KV cache.
    # Release it before the trainer reloads, otherwise the export's gather buffers have no room.
    sleep_for_rollout(sampler, sleep_level)
    # Export reads live parameter views; a trainer offloaded so the sampler could initialize
    # holds empty views until its parameters are back on the device. An adapter-only publication
    # brings back just the adapter it reads, so the base stays offloaded instead of sharing the
    # device with the sampler's weights.
    if not skip_base_sync:
        model.reload_to_gpu()
    elif sleep_level > 0:
        # An adapter-only publication reads the adapter alone, and the export brings those tensors
        # back itself (strategy.reload_params). Training left the whole model and optimizer on the
        # device; hand them back so the sampler's weights wake beside the adapter, not the base.
        # A sleep-0 sampler never wakes (its weights stay resident), so there is no room to make.
        model.offload_to_cpu(**offload_kwargs)
    if sleep_level > 0:
        sampler.wake_up(tags=['weights'])
    result = engine.sync_weights(merge_and_sync=merge_and_sync, skip_base_sync=skip_base_sync)
    if not (resident and sleep_level == 0):
        model.offload_to_cpu(**offload_kwargs)
    if sleep_level > 0:
        sampler.wake_up(tags=['kv_cache'])
    return result
