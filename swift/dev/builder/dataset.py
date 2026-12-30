# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import math
import platform
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Tuple

from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from twinkle import DeviceMesh

    from swift.dev.config import DatasetConfig, DistributedConfig, TemplateConfig, TrainConfig

logger = get_logger()


def build_dataloaders(dataset_config: DatasetConfig,
                      template: Any,
                      train_config: TrainConfig,
                      distributed_config: DistributedConfig,
                      *,
                      encode: bool = True,
                      template_config: Optional[TemplateConfig] = None,
                      device_mesh: Optional['DeviceMesh'] = None,
                      validate_raw: bool = False,
                      collate_fn: Optional[Callable] = None) -> Any:
    """Load, prepare, and assemble train/val DataLoaders.

    ``encode`` pre-tokenizes now (SFT) or defers to train/rollout time (GRPO/GKD: False);
    ``cached_dataset`` splits join after encoding and are never re-encoded (legacy SwiftSft).
    """
    from swift.dev.dataset import load_dataset, register_dataset_info

    # legacy base_args.py: a nonzero split ratio alongside val_dataset would carve a slice out of
    # --dataset that is neither trained on (train keeps only its remainder) nor evaluated.
    if dataset_config.val_dataset and dataset_config.split_dataset_ratio:
        raise ValueError(f'split_dataset_ratio={dataset_config.split_dataset_ratio} cannot be combined with '
                         'val_dataset: the ratio carves a val slice out of --dataset that is then neither trained '
                         'on (train keeps only its remainder) nor evaluated (val_dataset overrides it). Drop '
                         'split_dataset_ratio, or drop val_dataset to eval on the split-off slice instead.')
    for info_path in dataset_config.custom_dataset_info:
        register_dataset_info(info_path, exist_ok=True)

    load_kwargs = _load_kwargs(dataset_config)

    train_raw, val_raw = (None, None)
    if dataset_config.dataset:
        # load-time shuffle is dataset_shuffle (whole-dataset shuffle at load, legacy semantics)
        train_raw, val_raw = load_dataset(
            dataset_config.dataset,
            split_dataset_ratio=dataset_config.split_dataset_ratio,
            shuffle=dataset_config.dataset_shuffle,
            **load_kwargs)
    if dataset_config.val_dataset:
        # legacy base_args.py: val_dataset replaces any split-off val; interleave_prob is a
        # train-mixing knob and must not sample the val set.
        load_kwargs.pop('interleave_prob', None)
        _, val_raw = load_dataset(
            dataset_config.val_dataset,
            split_dataset_ratio=1.0,
            shuffle=dataset_config.val_dataset_shuffle,
            **load_kwargs)

    cached_train, cached_val = _load_cached_datasets(dataset_config, template_config)
    encode_mode = _encode_mode(dataset_config, template) if encode else None
    loaders = []
    for raw, cached, is_val in ((train_raw, cached_train, False), (val_raw, cached_val, True)):
        dataset = _prepare_split_dataset(
            raw,
            template,
            dataset_config,
            encode=encode,
            encode_mode=encode_mode,
            cached=cached,
            validate_raw=validate_raw)
        loaders.append(
            _build_split_dataloader(
                dataset,
                dataset_config,
                train_config,
                distributed_config,
                is_val=is_val,
                packed_decision=dataset_config.packing and template.task_type == 'decision',
                device_mesh=device_mesh,
                collate_fn=collate_fn))
    return tuple(loaders)


def _load_kwargs(dataset_config: DatasetConfig) -> dict:
    """Full load_dataset kwargs, mirroring legacy DataArguments.get_dataset_kwargs.

    remove_unused_columns / disable_auto_column_mapping are refused rather than forwarded: the dev
    dataset framework always drops consumed source columns and always applies declared renames.
    """
    if not dataset_config.remove_unused_columns:
        raise ValueError('remove_unused_columns=False is not supported by the dev dataset framework: its '
                         'preprocessors always drop the source columns they consumed. Drop the flag, or keep '
                         'the extra columns by loading the dataset without a preprocessor.')
    if dataset_config.disable_auto_column_mapping:
        raise ValueError('disable_auto_column_mapping=True is not supported by the dev dataset framework: a '
                         "dataset's `columns` renames are part of its loader declaration and always apply. "
                         'Pass `columns` to override individual names instead.')
    return dict(
        seed=dataset_config.data_seed,
        augment_configs=_augment_configs(dataset_config),
        num_proc=dataset_config.dataset_num_proc,
        load_from_cache_file=dataset_config.load_from_cache_file,
        streaming=dataset_config.streaming,
        interleave_prob=dataset_config.interleave_prob,
        stopping_strategy=dataset_config.stopping_strategy,
        shuffle_buffer_size=dataset_config.shuffle_buffer_size,
        use_hf=dataset_config.use_hf,
        hub_token=dataset_config.hub_token,
        trust_remote_code=dataset_config.trust_remote_code,
        download_mode=dataset_config.download_mode,
        columns=dataset_config.columns,
        strict=dataset_config.strict,
        model_name=dataset_config.model_name,
        model_author=dataset_config.model_author,
    )


def _augment_configs(dataset_config: DatasetConfig) -> Optional[Dict[str, Any]]:
    if (dataset_config.decision_drop_instructions <= 0 and dataset_config.decision_subsample_options <= 0
            and dataset_config.decision_state_as_text <= 0 and not dataset_config.decision_shuffle_fields):
        return None
    from swift.dev.dataset.preprocessor import DecisionAugmentConfig

    return {
        'decision':
        DecisionAugmentConfig(
            drop_instructions=dataset_config.decision_drop_instructions,
            subsample_options=dataset_config.decision_subsample_options,
            state_as_text=dataset_config.decision_state_as_text,
            shuffle_fields=dataset_config.decision_shuffle_fields,
        )
    }


def _load_cached_datasets(dataset_config: DatasetConfig, template_config: Any) -> tuple:
    """Load ``cached_dataset`` / ``cached_val_dataset`` from disk as ``(train_splits, val_splits)`` lists.

    DatasetLoader.load_cached_datasets owns the length->lengths rename, the delete-strategy length filter
    and the ``path#N`` subsampling; template_config is optional (None = no length filter applied).
    """
    if not dataset_config.cached_dataset and not dataset_config.cached_val_dataset:
        return [], []
    from swift.dev.dataset import DatasetLoader

    train_datasets, val_datasets = DatasetLoader.load_cached_datasets(
        dataset_config.cached_dataset,
        dataset_config.cached_val_dataset,
        max_length=getattr(template_config, 'max_length', None),
        truncation_strategy=getattr(template_config, 'truncation_strategy', None),
        data_seed=dataset_config.data_seed,
        shuffle=dataset_config.dataset_shuffle,
    )
    logger.info(f'cached_dataset: {len(train_datasets)} train split(s), {len(val_datasets)} val split(s)')
    return train_datasets, val_datasets


def _encode_mode(dataset_config: DatasetConfig, template: Any) -> Literal['stream', 'eager', 'lazy']:
    if dataset_config.streaming:
        return 'stream'
    lazy = dataset_config.lazy_tokenize
    # legacy default (dataset/utils.py): multimodal without cache/packing/length-grouping
    if lazy is None:
        lazy = (
            template.model_meta.is_multimodal and not dataset_config.cached_dataset
            and not dataset_config.cached_val_dataset and not dataset_config.packing
            and not dataset_config.group_by_length)
        logger.info(f'Setting lazy_tokenize: {lazy}')
    return 'lazy' if lazy else 'eager'


def _prepare_split_dataset(raw: Any,
                           template: Any,
                           dataset_config: DatasetConfig,
                           *,
                           encode: bool,
                           encode_mode: Optional[str],
                           cached: Optional[list] = None,
                           validate_raw: bool = False) -> Any:
    """Encode, merge cached splits, and pack one split without assembling its DataLoader."""
    if raw is None and not cached:
        return None

    if raw is None:
        enc = None
    elif not encode:
        enc = raw
        if validate_raw and not dataset_config.streaming:
            # The preference family defers encoding, so over-length rows would die mid-training;
            # validate at read time but hand back the RAW row the preference encoder still needs.
            from swift.dev.dataset import LazyLLMDataset

            def _validate_raw(row: Dict[str, Any], return_length: bool = False) -> Dict[str, Any]:
                template.encode(row)
                return row

            enc = LazyLLMDataset(raw, _validate_raw)
    else:
        enc = _encode(
            raw,
            template,
            mode=encode_mode,
            num_proc=dataset_config.dataset_num_proc,
            strict=dataset_config.strict,
            data_seed=dataset_config.data_seed)

    # cached splits are pre-encoded: merging AFTER encoding avoids re-running the preprocessor
    # (AddLengthPreprocessor would waste it; EncodePreprocessor would corrupt already-tokenized rows)
    if cached:
        enc = _concat_with_cached(enc, cached, encode_mode=encode_mode)

    # map-style packing reads a `lengths` column only eager encoding writes; the iterable packer
    # tokenizes raw rows itself, so packing+encode=False requires streaming (legacy forbids packing+lazy)
    if dataset_config.packing:
        if not encode and not dataset_config.streaming:
            raise ValueError('packing=True with encode=False requires streaming=True: map-style packing needs '
                             'the `lengths` column produced by encoding, which is skipped when encode=False.')
        enc = _pack(
            enc,
            template,
            streaming=dataset_config.streaming,
            packing_length=dataset_config.packing_length,
            packing_strategy=dataset_config.packing_strategy,
            num_proc=dataset_config.packing_num_proc,
            strict=dataset_config.strict,
            multiprocessing_context=dataset_config.dataloader_multiprocessing_context,
            data_seed=dataset_config.data_seed)
    return enc


def _collate_decision_packs(packs, *, width, tail_size, dataset, is_val):
    """Complete the last DP round without changing sampler order or checkpoint offsets."""
    from swift.dev.dataset.packing import unlabeled_decision_pack

    # The driver sees all packs. Local workers see only their slice, possibly empty.
    target = tail_size
    if width > 1:
        target = width if is_val else math.ceil(len(packs) / width) * width
    if len(packs) < target:
        source = packs[0] if packs else dataset[0]
        packs = list(packs) + [unlabeled_decision_pack(source) for _ in range(target - len(packs))]
    if is_val and width > 1:
        # Align option masks before Ray splits the batch. Heads pad missing options with False.
        max_opt = max((n for pack in packs for row in pack for n in row['decision_meta']['n_options']), default=0)
        return [[dict(row, decision_meta=dict(row['decision_meta'], max_opt=max_opt)) for row in pack]
                for pack in packs]
    return packs


def _build_split_dataloader(dataset: Any,
                            dataset_config: DatasetConfig,
                            train_config: TrainConfig,
                            distributed_config: DistributedConfig,
                            *,
                            is_val: bool,
                            packed_decision: bool = False,
                            device_mesh: Optional['DeviceMesh'] = None,
                            collate_fn: Optional[Callable] = None) -> Any:
    """Apply batch layout, sampler, worker, and collate options to one prepared Dataset."""
    if dataset is None:
        return None
    enc = dataset
    batch_size = (train_config.per_device_eval_batch_size if is_val else train_config.per_device_train_batch_size)
    dl_shuffle = (not is_val) and dataset_config.train_dataloader_shuffle
    # group_by_length: train split only (legacy disables it for eval); needs the eager `lengths` column
    group_by_length = dataset_config.group_by_length and (not is_val)
    lengths = _extract_lengths(enc) if group_by_length else None
    # data_sharding reshuffles the TRAIN order only; legacy downgrades it (with a warning) rather than
    # failing when group_by_length is also on, so those Megatron scripts keep running
    data_sharding = dataset_config.data_sharding and (not is_val)
    if data_sharding and group_by_length:
        logger.warning('`group_by_length=True` is incompatible with `data_sharding=True`. '
                       'Setting `data_sharding=False` to enable length grouping.')
        data_sharding = False

    global_batch_size, device_mesh = _twinkle_loader_layout(distributed_config, batch_size, device_mesh)

    from twinkle.dataloader import DataLoader

    # the loader is inherently resumable (skip_consumed_samples / get_state); the training loop decides
    # whether to skip -- eval never resumes
    num_workers = dataset_config.dataloader_num_workers
    if num_workers is None:
        # Unset: one worker, so a batch is prepared while the previous step runs.
        num_workers = 0 if platform.system() == 'Windows' else 1
        logger.info(f'Setting dataloader_num_workers: {num_workers}')
    if dataset_config.streaming and dataset_config.packing and num_workers > 0:
        logger.warning('Streaming packing uses one dataset reader; setting `dataloader_num_workers=0`. '
                       '`packing_num_proc` still controls parallel encoding.')
        num_workers = 0
    worker_kwargs = {}
    if num_workers > 0:
        worker_kwargs['persistent_workers'] = dataset_config.dataloader_persistent_workers
        if dataset_config.dataloader_prefetch_factor is not None:
            worker_kwargs['prefetch_factor'] = dataset_config.dataloader_prefetch_factor
    drop_last = dataset_config.dataloader_drop_last or _drop_last(distributed_config)
    dp = global_batch_size // batch_size
    if packed_decision and dp > 1:
        local = distributed_config.mode == 'local'
        if local and dataset_config.streaming:
            # StreamShardDataset slices before collation. Drop a short batch globally or give every rank work.
            if drop_last:
                worker_kwargs['min_batch_size'] = global_batch_size
            else:
                enc.decision_dp_size = dp
                if is_val:
                    enc.decision_eval_batch_size = global_batch_size
        elif not drop_last or (is_val and not local):
            tail = len(enc) % global_batch_size if local else 0
            worker_kwargs['min_batch_size'] = 1
            collate_fn = partial(
                _collate_decision_packs,
                width=1 if local else dp,
                is_val=is_val,
                tail_size=1 if is_val else math.ceil(tail / dp),
                dataset=enc if 0 < tail < dp else None)
    return DataLoader(
        enc,
        batch_size=global_batch_size,
        device_mesh=device_mesh,
        data_seed=dataset_config.data_seed,
        group_by_length=group_by_length,
        lengths=lengths,
        data_sharding=data_sharding,
        # MapRetryDataset substitutes an unencodable row, seeded so every rank and every resume pick the
        # same replacement; strict (max_retries=0) stops the run on the first failure instead
        retry_seed=dataset_config.data_seed,
        max_retries=0 if dataset_config.strict else 20,
        collate_fn=collate_fn or _identity_collate,
        shuffle=dl_shuffle and not dataset_config.streaming,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=dataset_config.dataloader_pin_memory,
        **worker_kwargs,
    )


def _identity_collate(batch):
    """Return rows unchanged when no worker collator is installed."""
    return list(batch)


def _twinkle_loader_layout(distributed_config: DistributedConfig,
                           per_device_batch_size: int,
                           device_mesh: Optional['DeviceMesh'] = None) -> tuple:
    """``(global_batch_size, loader_device_mesh)``: twinkle's DataLoader takes the GLOBAL batch and its
    ShardedBatchSampler slices it per DP rank, so the batch is scaled by the DP width.
    """
    if device_mesh is not None:
        # The sampler slices by data_world_size, so SP peers get identical samples; ray/remote
        # slice the global batch on the workers, so the client/driver loader stays unsharded.
        return per_device_batch_size * device_mesh.data_world_size, (None if distributed_config.mode
                                                                     in ('ray', 'remote') else device_mesh)
    if distributed_config.world_size is None:
        # plain transformers torchrun (world size lives in the env, not the config): scale by the same
        # source twinkle's local initialize reads; mesh stays None to inherit twinkle's global DP mesh
        from twinkle.utils import Platform
        return per_device_batch_size * Platform.get_world_size(), None
    # Megatron path: build_parallel_mesh sizes the DP layout off the trainer's card count; under ray the loader is
    # a bare driver loader and the DP scatter happens later in model.forward_backward('slice_dp')
    from swift.dev.builder.model import build_parallel_mesh
    mesh = build_parallel_mesh(distributed_config)
    return per_device_batch_size * mesh.data_world_size, (None if distributed_config.mode in ('ray',
                                                                                              'remote') else mesh)


def _concat_with_cached(enc: Any, cached: list, *, encode_mode: Optional[str]) -> Any:
    """Concatenate the freshly-encoded split with pre-encoded splits loaded from disk.

    lazy/stream wrappers cannot be concatenated with the map-style cache, so mixing `dataset` with
    `cached_dataset` is refused in those modes; a cache ALONE is fine in any mode.
    """
    from swift.dev.dataset import DatasetLoader

    if enc is None:
        _, cached = _align_features(None, cached)
        return DatasetLoader.concat_datasets(cached)
    if encode_mode in ('lazy', 'stream'):
        raise ValueError(
            f'cached_dataset cannot be combined with `dataset` when encode_mode={encode_mode!r}: the freshly '
            'loaded split is a lazy/iterable wrapper and cannot be concatenated with the map-style cached '
            'dataset. Either set DatasetConfig.lazy_tokenize=False (streaming=False) to encode eagerly, or '
            'pass only cached_dataset (already encoded on disk).')
    enc, cached = _align_features(enc, cached)
    return DatasetLoader.concat_datasets([enc] + cached)


def _align_features(enc: Any, cached: list) -> tuple:
    """Make ``enc`` and the cached splits share one Arrow schema, returning both sides aligned.

    list-of-dict columns come back struct or arrow.json depending on how the split was produced and
    cannot be concatenated mixed; pyarrow casts struct -> Json but not back, so both sides go CACHED.
    """
    cached = list(cached)
    if not cached:
        return enc, cached
    enc_features = getattr(enc, 'features', None)
    cache_features = getattr(cached[0], 'features', None)
    if enc_features is None or cache_features is None or enc_features == cache_features:
        return enc, cached
    if set(enc_features) != set(cache_features):
        raise ValueError(f'cached_dataset columns {sorted(cache_features)} do not match the training split '
                         f'{sorted(enc_features)}. The cache was produced with a different template/config; '
                         're-export it with the same TemplateConfig, or drop the mismatched path.')
    # Cast the fresh split onto the cache's schema (struct -> Json is castable; the reverse is not).
    try:
        enc = enc.cast(cache_features)
    except Exception as e:
        raise ValueError(f'cached_dataset could not be aligned with the training split: {e}. Re-export the '
                         'cache with the current TemplateConfig, or train on the cache alone.') from e
    aligned = []
    for ds in cached:
        features = getattr(ds, 'features', None)
        if features is not None and features != cache_features:
            ds = ds.cast(cache_features)
        aligned.append(ds)
    return enc, aligned


def _extract_lengths(enc: Any) -> list:
    column_names = getattr(enc, 'column_names', None)
    if column_names is not None and 'lengths' in column_names:
        return list(enc['lengths'])
    raise ValueError('group_by_length=True requires a `lengths` column, which is only produced by EAGER '
                     'encoding. Set DatasetConfig.lazy_tokenize=False (and use a non-streaming, map-style '
                     'dataset) so the length of every sample is precomputed. Legacy swift has the same '
                     'requirement (it reads train_dataset[\'lengths\']).')


def _drop_last(distributed_config: DistributedConfig) -> bool:
    """Keep the backend's existing micro-batch tail policy, independently of GA."""
    return distributed_config.backend == 'megatron'


def _encode(raw: Any,
            template: Any,
            *,
            mode: Literal['lazy', 'eager', 'stream'],
            num_proc: int,
            strict: bool,
            measure_only: bool = False,
            data_seed: Optional[int] = None) -> Any:
    """Encode a raw messages split into trainable samples.

    lazy -> LazyLLMDataset (encode at __getitem__). Eager/stream fully encode once, including
    `lengths`, so packing and length grouping read the same pass. ``measure_only`` keeps raw rows
    plus `lengths` for the raw cached-dataset store; 'split' still requires full encoding.
    """
    from swift.dev.dataset import EncodePreprocessor, LazyLLMDataset, MeasurePreprocessor

    truncation_strategy = getattr(template, 'truncation_strategy', None)
    if truncation_strategy == 'split' and mode != 'eager':
        raise ValueError(f"truncation_strategy='split' requires mode='eager', got mode='{mode}'. "
                         "The 'split' strategy may produce multiple samples per input.")

    if mode == 'lazy':
        return LazyLLMDataset(raw, template.encode)

    # 'split' emits multiple samples per input, so it cannot keep rows unencoded. Otherwise only
    # the raw cached-dataset store asks for measurement without tokenizing.
    preprocessor_kwargs = {} if data_seed is None else {'seed': data_seed}
    if truncation_strategy == 'split' or not measure_only:
        preprocessor = EncodePreprocessor(template, **preprocessor_kwargs)
    else:
        preprocessor = MeasurePreprocessor(template, **preprocessor_kwargs)
    return preprocessor(raw, num_proc=num_proc, strict=strict)


def _pack(dataset: Any,
          template: Any,
          *,
          streaming: bool,
          packing_length: Optional[int],
          packing_strategy: str,
          num_proc: int,
          strict: bool,
          multiprocessing_context: Optional[str] = None,
          data_seed: int = 0) -> Any:
    """Pack an encoded dataset for efficient training (map-style or iterable)."""
    from swift.dev.dataset import IterablePackingDataset, packing_dataset_class

    length = packing_length or template.max_length
    # Rows an earlier pass already encoded carry no messages; their pack is planned off the stored
    # `lengths` column (the streaming packer passes such rows through for the same reason).
    cls = IterablePackingDataset if streaming else packing_dataset_class(dataset)
    # data_seed is the streaming protocol's; the map-style PackingDataset forwards **kwargs to a
    # closed SwiftDataset signature, so it must not receive it (resume rides SampleIndex.epoch).
    seed_kwargs = {'data_seed': data_seed} if streaming else {}
    return cls(
        template,
        dataset,
        num_proc=num_proc,
        packing_length=length,
        packing_strategy=packing_strategy,
        strict=strict,
        multiprocessing_context=multiprocessing_context,
        **seed_kwargs)


def load_prompt_only_rows(dataset_config: DatasetConfig, max_rows: Optional[int], split_dataset_ratio: float) -> Any:
    """Load the raw prompt rows the rollout/sampling recipes (infer/gkd/grpo) drive generation from.

    ``val_dataset`` wins outright; otherwise only the eval slice of ``dataset`` is used (ratio=0
    runs all). Returns the loaded dataset itself, never a list: it is memory-mapped, so read it by
    index/len and hand it to :func:`build_prompt_dataloader` / :func:`build_lazy_dataloader`.
    """
    from swift.dev.dataset import load_dataset, register_dataset_info

    # Prompt-only readers address rows by index and count; a stream has neither, and reading it
    # whole would hold the dataset in memory after all.
    if dataset_config.streaming:
        raise ValueError(
            'streaming=True is not supported for a prompt-only load (infer, online RL, CHORD): the batch '
            'geometry, the resume position and the infer cache pass address rows by index and need the row '
            'count. Load the dataset without streaming (it is memory-mapped, not held in memory).')
    # Custom registrations must land before path/type resolution, as in build_dataloaders, or a path
    # registered only via --custom_dataset_info falls back to plain rows.
    for info_path in dataset_config.custom_dataset_info:
        register_dataset_info(info_path, exist_ok=True)
    kwargs = _load_kwargs(dataset_config)
    # legacy infer: val_dataset loads whole (its own shuffle flag; interleave_prob -- a train-mixing
    # knob -- popped); the eval slice of --dataset uses dataset_shuffle, before the max_rows cut
    if dataset_config.val_dataset:
        kwargs.pop('interleave_prob', None)
        _, rows = load_dataset(
            datasets=list(dataset_config.val_dataset),
            split_dataset_ratio=1.0,
            shuffle=dataset_config.val_dataset_shuffle,
            **kwargs)
    elif split_dataset_ratio:
        _, rows = load_dataset(
            datasets=list(dataset_config.dataset),
            split_dataset_ratio=split_dataset_ratio,
            shuffle=dataset_config.dataset_shuffle,
            **kwargs)
        logger.info(f'load_prompt_only_rows: using the eval split of --dataset (split_dataset_ratio='
                    f'{split_dataset_ratio}); pass split_dataset_ratio=0 to run over all of it.')
    else:
        rows, _ = load_dataset(
            datasets=list(dataset_config.dataset),
            split_dataset_ratio=0.0,
            shuffle=dataset_config.dataset_shuffle,
            **kwargs)

    if max_rows is not None and rows is not None:
        rows = rows.select(range(min(max_rows, len(rows))))
    return rows


def prompt_row(row: Dict[str, Any], system: Optional[str] = None) -> Dict[str, Any]:
    """One raw dataset row -> the prompt row contract a rollout reads.

    ``system`` replaces the row's own system turn and the trailing assistant turn (a reference answer)
    is moved off the prompt. The encoder's prompt columns stay top-level, and so does ``checks``
    (the terminal checks the rollout itself runs when an episode ends); every other column rides as
    packed ``user_data`` (a preprocessor's own ``user_data`` entries win and are never nested). A
    reward reads the result with ``twinkle.data_format.ground_truth(row, key)``.
    """
    from twinkle.data_format import pack_user_data

    from swift.dev.template.conventions import PROMPT_INPUT_KEYS

    messages = list(row.get('messages') or [])
    if system:
        messages = [{'role': 'system', 'content': system}] + [m for m in messages if m.get('role') != 'system']
    if messages and messages[-1].get('role') == 'assistant':
        messages = messages[:-1]
    shaped: Dict[str, Any] = {'messages': messages}
    labels: Dict[str, Any] = {}
    for key, value in row.items():
        if key != 'messages':
            (shaped if key in PROMPT_INPUT_KEYS or key == 'checks' else labels)[key] = value
    packed = dict(labels.pop('user_data', None) or [])
    if labels or packed:
        shaped['user_data'] = pack_user_data({**labels, **packed})
    return shaped


def build_lazy_dataloader(rows: Any,
                          encode_func: Callable[..., Any],
                          *,
                          seed: int,
                          shuffle: bool = True,
                          batch_size: int = 1) -> Any:
    """A twinkle ``DataLoader`` over ``rows`` (a loaded dataset or a list) that shapes each row as it is drawn.

    ``encode_func(row, return_length=True)`` runs in ``__getitem__``, so only the current batch's
    rows are ever held. One row per step by default keeps the resume position exact to the sample
    for consumers that draw whole blocks of their own width (``DataLoader.next_batch``).
    """
    from twinkle.dataloader import DataLoader

    from swift.dev.dataset import LazyLLMDataset

    if batch_size <= 0:
        raise ValueError(f'batch_size must be > 0, got {batch_size}.')
    return DataLoader(
        LazyLLMDataset(rows, encode_func),
        batch_size=batch_size,
        # A batch narrower than the configured width (a small dataset, or its last batch) is still
        # handed out: the consumers count it, none of them may silently drop rows.
        min_batch_size=1,
        data_seed=seed,
        num_workers=0,
        collate_fn=_identity_collate,
        shuffle=shuffle)


def build_prompt_dataloader(rows: Any,
                            *,
                            system: Optional[str] = None,
                            seed: int,
                            batch_size: int = 256,
                            shuffle: bool = True) -> Any:
    """A twinkle ``DataLoader`` over prompt rows: the prompt-side ``build_dataloaders``.

    Each row is shaped by :func:`prompt_row` when drawn -- no encoding (the rollout encodes each
    prompt itself), no prompt list built up front. ``shuffle=False`` preserves input order; the
    resume position is the loader's own (``get_state``).
    """
    if len(rows) == 0:
        raise ValueError('build_prompt_dataloader needs at least one prompt row.')
    return build_lazy_dataloader(
        rows,
        lambda row, return_length=False: prompt_row(row, system),
        seed=seed,
        shuffle=shuffle,
        batch_size=batch_size)


def to_trajectory(row: Dict[str, Any], messages: List[Dict[str, Any]],
                  template_config: 'TemplateConfig') -> Dict[str, Any]:
    """Build the twinkle Trajectory for one row.

    ``TemplateConfig.system`` REPLACES a system turn the row already has rather than stacking a second
    one, matching legacy: two system messages is not a supported prompt shape for most templates.
    """
    trajectory: Dict[str, Any] = {'messages': messages}
    system = getattr(template_config, 'system', None)
    if system:
        without_system = [message for message in messages if message.get('role') != 'system']
        trajectory['messages'] = [{'role': 'system', 'content': system}] + without_system
    for key in ('images', 'audios', 'videos', 'objects', 'tools'):
        if row.get(key):
            trajectory[key] = row[key]
    return trajectory


def split_prompt_and_reference(rows: List[Dict[str, Any]],
                               template_config: 'TemplateConfig') -> Tuple[List[Dict[str, Any]], List[Optional[str]]]:
    """rows -> ``(trajectories, references)``, with each row's trailing assistant turn moved aside.

    Generation must see a prompt that stops before the reference answer; the answer is needed
    afterwards as the metric label / reward ground truth.
    """
    trajectories, references = [], []
    for row in rows:
        messages = list(row['messages'])
        reference = messages.pop()['content'] if messages and messages[-1]['role'] == 'assistant' else None
        references.append(reference)
        trajectories.append(to_trajectory(row, messages, template_config))
    return trajectories, references
