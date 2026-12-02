# Copyright (c) ModelScope Contributors. All rights reserved.
"""Dev-side re-export of twinkle's storage media (local / oss:// / s3://)."""
from twinkle.utils.storage import (  # noqa: F401
    Storage,
    StorageEntry,
    WriteLease,
    configure,
    is_remote_url,
    local_run_dir,
    storage_options,
    to_local,
    write_dir,
)

__all__ = [
    'Storage', 'StorageEntry', 'WriteLease', 'configure', 'configure_storage', 'is_remote_url', 'local_run_dir',
    'storage_options', 'to_local', 'write_dir'
]


def configure_storage(checkpoint_config) -> None:
    """Apply CheckpointConfig's object-storage options (idempotent; safe before any remote access)."""
    if checkpoint_config is None:
        return
    configure(region=getattr(checkpoint_config, 'storage_region', None),
              options=getattr(checkpoint_config, 'storage_options', None))
