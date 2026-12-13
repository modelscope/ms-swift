# Copyright (c) ModelScope Contributors. All rights reserved.
"""Force a shard-writer ``thread_count`` onto mcore's ``TorchDistSaveShardedStrategy``.

Needed when the strategy is constructed internally (e.g. by ``get_default_save_sharded_strategy()``)
and the caller cannot pass ``thread_count`` in; the default is single-threaded.
"""
from twinkle.patch import Patch
from twinkle.utils import get_logger

logger = get_logger()

_MARKER = '_swift_origin_dist_save_init'


class TorchDistSaveThreadCountPatch(Patch):
    """Inject ``thread_count`` into every ``TorchDistSaveShardedStrategy(...)``. Idempotent, reversible."""

    def __init__(self, thread_count: int = 2):
        self.thread_count = thread_count

    def __call__(self, module=None, *args, **kwargs):
        from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy
        if hasattr(TorchDistSaveShardedStrategy, _MARKER):
            return module

        origin_init = TorchDistSaveShardedStrategy.__init__
        thread_count = self.thread_count

        def __init__(self, *a, **k):
            k['thread_count'] = thread_count
            return origin_init(self, *a, **k)

        setattr(TorchDistSaveShardedStrategy, _MARKER, origin_init)
        TorchDistSaveShardedStrategy.__init__ = __init__
        logger.info(f'Patched TorchDistSaveShardedStrategy to write shards with thread_count={thread_count}.')
        return module

    def unpatch(self, module=None, *args, **kwargs):
        from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy
        origin = getattr(TorchDistSaveShardedStrategy, _MARKER, None)
        if origin is not None:
            TorchDistSaveShardedStrategy.__init__ = origin
            delattr(TorchDistSaveShardedStrategy, _MARKER)
        return module
