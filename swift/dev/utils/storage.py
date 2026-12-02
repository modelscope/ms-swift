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
    """Hand CheckpointConfig's object-storage options to twinkle's storage layer, once per process.

    Idempotent and safe before any remote access. ``--upload_mode memory`` is a background upload staged in
    RAM; the storage layer applies the policy inside every save, so nothing else threads these options.
    """
    if checkpoint_config is None:
        return
    upload_mode = getattr(checkpoint_config, 'upload_mode', None)
    configure(
        region=getattr(checkpoint_config, 'storage_region', None),
        options=getattr(checkpoint_config, 'storage_options', None),
        upload_mode=None if upload_mode is None else ('sync' if upload_mode == 'sync' else 'background'),
        staging=None if upload_mode is None else ('memory' if upload_mode == 'memory' else 'disk'),
        remote_save_total_limit=getattr(checkpoint_config, 'remote_save_total_limit', None))
