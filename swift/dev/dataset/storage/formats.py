# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations
import json
import os
from typing import Any, Optional, Sequence

from swift.dev.utils import get_logger

from .base import DataType, DatasetStorage, register_storage, restrict_columns, validate_store_fields

logger = get_logger()

__all__ = [
    'ArrowStorage', 'JsonlStorage', 'BinStorage', 'OrcStorage', 'LanceStorage', 'DatasetsBuilderStorage'
]



#: Set once this process streams from object storage; ``resolve_features_shared`` then shares the
#: schema each ``resolve_features`` call infers. ``calls`` numbers those calls, which every rank makes in
#: the same order, so it identifies the same dataset across the node's ranks.
_OBJECT_STORE_STREAMS = {'active': False, 'calls': 0}


def _wait_for_features(features_file: str, what: str):
    import time

    from datasets import Features
    timeout = float(os.environ.get('SWIFT_STREAM_FEATURES_TIMEOUT', '1800'))
    deadline = time.monotonic() + timeout
    while not os.path.exists(features_file):
        if time.monotonic() > deadline:
            raise TimeoutError(f'local rank 0 did not publish the schema of {what} within {timeout:.0f}s '
                               f'({features_file}); set SWIFT_STREAM_FEATURES_TIMEOUT to wait longer.')
        time.sleep(0.5)
    with open(features_file) as f:
        return Features.from_dict(json.load(f))


def _publish_features(features_file: str, features) -> None:
    tmp = f'{features_file}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(features.to_dict(), f)
    os.replace(tmp, features_file)


def resolve_features_shared(dataset):
    """``dataset._resolve_features()``, inferred once per node for object-store streams.

    Resolving the schema of a mapped stream runs its first batch, i.e. reads data from the bucket, and
    every rank would repeat it. Local rank 0 infers and publishes it; the other ranks attach it the
    way HF's ``_resolve_features`` does, without reading.
    """
    local_rank = int(os.environ.get('LOCAL_RANK', '0') or 0)
    local_world = int(os.environ.get('LOCAL_WORLD_SIZE', '1') or 1)
    if not _OBJECT_STORE_STREAMS['active'] or local_world <= 1 or dataset.features is not None:
        return dataset._resolve_features()
    _OBJECT_STORE_STREAMS['calls'] += 1
    features_file = _features_file('resolve', f"call-{_OBJECT_STORE_STREAMS['calls']}")
    if local_rank == 0:
        dataset = dataset._resolve_features()
        _publish_features(features_file, dataset.features)
        return dataset
    import copy

    from datasets.iterable_dataset import IterableDataset as HfIterableDataset
    info = dataset.info.copy()
    info.features = _wait_for_features(features_file, 'a mapped stream')
    return HfIterableDataset(
        ex_iterable=dataset._ex_iterable,
        info=info,
        split=dataset._split,
        formatting=dataset._formatting,
        distributed=copy.deepcopy(dataset._distributed),
        token_per_repo_id=dataset._token_per_repo_id)


def _is_object_store(path: str) -> bool:
    from swift.dev.utils.storage import is_remote_url
    return is_remote_url(path)


def _features_file(builder: str, path: str) -> str:
    """Node-local file the leader publishes the resolved schema to, keyed by source and run.

    The run key must differ between runs, or a follower reads a previous run's schema before the leader
    rewrites it: TORCHELASTIC_RUN_ID is the literal 'none' without a rendezvous id, and the master
    address / port repeat. Every local rank of one launch is a child of the same torchrun agent, so the
    agent's pid (plus the elastic restart count) identifies this run on this node and no other.
    """
    import hashlib
    run = (f"{os.getppid()}|{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}|"
           f"{os.environ.get('TORCHELASTIC_RUN_ID', '')}")
    key = hashlib.sha1(f'{builder}|{path}|{run}'.encode()).hexdigest()
    root = os.environ.get('TWINKLE_REMOTE_CACHE_DIR') or os.path.expanduser('~/.cache/twinkle-remote-cache')
    os.makedirs(os.path.join(root, 'stream-features'), exist_ok=True)
    return os.path.join(root, 'stream-features', f'{key}.json')


# s3fs block size for streaming json / jsonl from S3 (see ``read_object_store_stream``).
_JSON_STREAM_BLOCK_SIZE = 8 << 20


def read_object_store_stream(builder: str, path: str, *, split: str = 'train', **kwargs) -> Any:
    """Stream ``path`` (an ``oss://`` / ``s3://`` file or glob) with the HF ``builder``, read in place.

    * The object-store options (region, ...) reach the fsspec filesystem HF opens.
    * Parquet streams with ``pre_buffer`` so a row group's column chunks are fetched together.
    * JSON lines stream from S3 with an 8 MiB s3fs block, so the file is downloaded about once.
    * Schema inference reads data (the json builder parses a file; resolving the features runs a first
      map batch), and every rank would repeat it. Only local rank 0 infers; it publishes the schema to a
      node-local file and the other ranks open the stream with ``features=`` set, which skips both
      probes. In a node-local-reader run those ranks never read the stream at all.
    """
    from datasets import load_dataset as hf_load_dataset

    from swift.dev.utils.storage import storage_options

    if not kwargs.get('streaming'):
        raise ValueError(f'{path}: object-store datasets are read through the local cache unless streaming.')
    _OBJECT_STORE_STREAMS['active'] = True
    scheme = path.split('://', 1)[0] + '://'
    options = storage_options(scheme)
    if builder == 'json' and scheme == 's3://':
        import fsspec.config

        # The json builder reads 10 MiB chunks, and s3fs's readahead cache (50 MiB blocks by default) re-fetches
        # the overlap on every refill: a 200 MiB jsonl downloads ~900 MiB. A block below the chunk size
        # keeps it at ~1x. A default_block_size in --storage_options or FSSPEC_S3 still overrides this.
        if 'default_block_size' not in options and 'default_block_size' not in (fsspec.config.conf.get('s3') or {}):
            options['default_block_size'] = _JSON_STREAM_BLOCK_SIZE
    if options and 'storage_options' not in kwargs:
        kwargs['storage_options'] = options
    if builder == 'parquet' and 'fragment_scan_options' not in kwargs:
        import pyarrow.dataset as pa_ds
        kwargs['fragment_scan_options'] = pa_ds.ParquetFragmentScanOptions(pre_buffer=True)
    local_rank = int(os.environ.get('LOCAL_RANK', '0') or 0)
    local_world = int(os.environ.get('LOCAL_WORLD_SIZE', '1') or 1)
    features_file = _features_file(builder, path)
    if local_world <= 1 or local_rank == 0 or kwargs.get('features') is not None:
        dataset = hf_load_dataset(builder, data_files=path, split=split, **kwargs)
        if dataset.features is None:
            dataset = dataset._resolve_features()
        if local_world > 1 and local_rank == 0 and dataset.features is not None:
            _publish_features(features_file, dataset.features)
        return dataset
    features = _wait_for_features(features_file, path)
    return hf_load_dataset(builder, data_files=path, split=split, features=features, **kwargs)


@register_storage
class ArrowStorage(DatasetStorage):
    """The ``save_to_disk`` store: a directory holding an Arrow table plus ``state.json``/``dataset_info.json``.

    The default ``--store_format`` for ``swift export --to_cached_dataset`` and what ``swift infer``
    writes: one table read back with ``load_from_disk``, directly trainable with no re-encoding.
    Detected by the ``state.json`` marker rather than an extension.
    """

    name = 'arrow'
    writable = True

    def read(self, path: str, *, split: str = 'train', **kwargs) -> Any:
        from datasets import load_from_disk
        # A save_to_disk store is one table with no splits; ``split`` and the loading kwargs
        # (num_proc, streaming, ...) are accepted for signature parity but do not apply.
        # A zero-row store is a degenerate but legal artifact (an export of an empty split);
        # load_from_disk itself IndexErrors on the zero shards, so answer 0 rows here.
        import glob
        if not glob.glob(os.path.join(path, '*.arrow')):
            from datasets import Dataset as HfDataset
            return HfDataset.from_list([])
        return load_from_disk(path)

    def write(self, data: DataType, path: str, *, fields: Optional[Sequence[str]] = None) -> str:
        from datasets import Dataset as HfDataset

        dataset = data if isinstance(data, HfDataset) else HfDataset.from_list(list(data))
        dataset = restrict_columns(dataset, fields)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        dataset.save_to_disk(path)
        logger.info(f'dataset_store: wrote arrow `{path}` ({len(dataset)} rows, columns={dataset.column_names})')
        return path


@register_storage
class JsonlStorage(DatasetStorage):
    """A plain ``.jsonl`` dump: one JSON object per line, portable and human-readable.

    The default ``--store_format`` for ``swift infer``, and the one incremental (line-appendable,
    resumable) format. Both a ``.jsonl`` and a ``.json`` single file read back through the ``json``
    builder, so they share this format.
    """

    name = 'jsonl'
    extensions = ('jsonl', 'json')
    writable = True
    incremental = True
    store_suffix = '.jsonl'

    def read(self, path: str, *, split: str = 'train', **kwargs) -> Any:
        from datasets import load_dataset as hf_load_dataset
        # An empty dump (a run that produced no rows) is degenerate but legal; the HF json
        # builder raises StopIteration on a 0-byte file, so answer 0 rows here.
        if _is_object_store(path):
            return read_object_store_stream('json', path, split=split, **kwargs)
        # An empty dump (a run that produced no rows) is degenerate but legal; the HF json
        # builder raises StopIteration on a 0-byte file, so answer 0 rows here.
        if os.path.getsize(path) == 0:
            from datasets import Dataset as HfDataset
            return HfDataset.from_list([])
        return hf_load_dataset('json', data_files=path, split=split, **kwargs)

    def iter_rows(self, path: str, **kwargs):
        """Line-wise tolerant read: the row stream of a possibly still-being-written jsonl.

        ``read`` goes through the HF json builder, which fails the whole file on one malformed line;
        an incremental producer (a running or crashed run) can leave exactly that -- a truncated
        final line, or a torn line mid-file -- so parse line by line and skip the unparseable.
        """
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    logger.warning(f'skipping an unparseable line in {path}')
                    continue

    def append(self, rows: Sequence[dict], path: str) -> None:
        """Append rows as JSON lines -- the write side of ``incremental``; used by StoreWriter."""
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, 'a', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')

    def write(self, data: DataType, path: str, *, fields: Optional[Sequence[str]] = None) -> str:
        from datasets import Dataset as HfDataset

        if isinstance(data, HfDataset):
            # Iterating an HF Dataset yields one row dict at a time, so a large store is not held in
            # memory.
            rows = restrict_columns(data, fields)
        else:
            rows = list(data)
            if fields is not None and rows:
                available = set().union(*[set(r.keys()) for r in rows])
                keep = validate_store_fields(fields, available)
                rows = [{k: r.get(k) for k in keep} for r in rows]
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        logger.info(f'dataset_store: wrote jsonl `{path}`')
        return path


@register_storage
class BinStorage(DatasetStorage):
    """The flat ``.bin``/``.idx`` memory-mapped pretraining layout -- reserved, not yet implemented.

    Both directions raise: there is nothing to read back either, and a user selecting ``bin`` gets a
    clear "later phase" rather than a silent no-op or a half-written store.
    """

    name = 'bin'

    def read(self, path: str, *, split: str = 'train', **kwargs) -> Any:
        raise NotImplementedError("store_format='bin' (the flat .bin/.idx mmap pretraining layout) is a later "
                                  "phase; use 'arrow' for a directly-trainable store or 'jsonl' for a portable dump.")

    def write(self, data: DataType, path: str, *, fields: Optional[Sequence[str]] = None) -> str:
        raise NotImplementedError("store_format='bin' (the flat .bin/.idx mmap pretraining layout) is a later "
                                  "phase; use 'arrow' for a directly-trainable store or 'jsonl' for a portable dump.")


@register_storage
class OrcStorage(DatasetStorage):
    """ORC, the one common columnar format ``datasets`` has no packaged builder for.

    Read through ``pyarrow.orc`` directly: a single file and a directory of ``*.orc`` shards both
    become one table, shards read in sorted order so the row order is stable across runs. Write is
    refused by the base class -- ORC is a lake source, not a store target.
    """

    name = 'orc'
    extensions = ('orc', )
    detect_directory = True

    def read(self, path: str, *, split: str = 'train', **kwargs) -> Any:
        import glob

        import pyarrow as pa
        import pyarrow.orc
        from datasets import Dataset as HfDataset

        files = sorted(glob.glob(os.path.join(path, '*.orc'))) if os.path.isdir(path) else [path]
        if not files:
            raise FileNotFoundError(f'No .orc files found under {path}')
        tables = [pa.orc.read_table(file) for file in files]
        table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
        dataset = HfDataset(table)
        # An ORC table carries no splits, so the rows are returned whole.
        return dataset.to_iterable_dataset() if kwargs.get('streaming', False) else dataset


@register_storage
class LanceStorage(DatasetStorage):
    """Lance, read through ``datasets``' own lance builder -- which is reached only by name.

    The builder exists but the folder scanner never picks it for a ``.lance`` directory, so it is
    called explicitly: a single file via ``data_files``, a directory via ``data_dir``. It needs
    ``pylance``; a missing install is reported as such. Write is refused by the base class.
    """

    name = 'lance'
    extensions = ('lance', )
    detect_directory = True

    def read(self, path: str, *, split: str = 'train', **kwargs) -> Any:
        from datasets import load_dataset as hf_load_dataset
        try:
            import lance  # noqa: F401
        except ImportError as exc:
            raise ImportError('Loading a lance dataset needs the `pylance` package. '
                              'Install it with `pip install pylance`.') from exc
        if os.path.isdir(path):
            return hf_load_dataset('lance', data_dir=path, split=split, **kwargs)
        return hf_load_dataset('lance', data_files=path, split=split, **kwargs)


@register_storage
class DatasetsBuilderStorage(DatasetStorage):
    """The generic fallback: any single file whose extension ``datasets`` has a packaged builder for.

    Covers csv, parquet, text, a loose ``.arrow`` file, and so on, behind the same registry so the
    loader has no per-format branch. The extension maps to the builder name (``jsonl``->``json``,
    ``txt``->``text``); ``csv`` needs ``na_filter=False`` so an empty cell stays an empty string
    instead of a float NaN that would reach the template where a string was meant.
    """

    name = 'builder'

    def read(self, path: str, *, split: str = 'train', **kwargs) -> Any:
        from datasets import load_dataset as hf_load_dataset

        extension = os.path.splitext(path)[1].lstrip('.') or 'json'
        extension = {'jsonl': 'json', 'txt': 'text'}.get(extension, extension)
        if _is_object_store(path):
            return read_object_store_stream(extension, path, split=split, **kwargs)
        if extension == 'csv':
            kwargs['na_filter'] = False
        return hf_load_dataset(extension, data_files=path, split=split, **kwargs)
