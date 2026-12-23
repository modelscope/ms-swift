# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any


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
