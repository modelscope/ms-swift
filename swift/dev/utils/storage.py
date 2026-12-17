# Copyright (c) ModelScope Contributors. All rights reserved.
from twinkle.utils.storage import local_run_dir  # noqa: F401
from twinkle.utils.storage import (Storage, StorageConfig, StorageEntry, WriteLease, configure, get_config,
                                   is_remote_url, to_local, write_dir)

__all__ = [
    'Storage', 'StorageConfig', 'StorageEntry', 'WriteLease', 'configure', 'configure_storage', 'get_config',
    'is_remote_url', 'local_run_dir', 'to_local', 'write_dir'
]


def configure_storage(checkpoint_config) -> None:
    """Hand CheckpointConfig's object-storage options to twinkle's storage layer, once per process.

    Safe before any remote access. ``--upload_mode memory`` is a background upload staged in RAM; the storage
    layer applies the configuration inside every save, so nothing else threads these options.
    """
    if checkpoint_config is None:
        return
    upload_mode = checkpoint_config.upload_mode
    configure(
        StorageConfig(
            region=checkpoint_config.storage_region,
            options=dict(checkpoint_config.storage_options or {}),
            upload_mode='sync' if upload_mode == 'sync' else 'background',
            staging='memory' if upload_mode == 'memory' else 'disk'))
