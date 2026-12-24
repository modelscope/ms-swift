# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import glob
import os
import shutil
from typing import Any, List, Optional

__all__ = ['save_checkpoint']

_OVERWRITE_SIDECAR_FILES = ('preprocessor_config.json', )
_BACKFILL_SIDECAR_FILES = ('args.json', 'generation_config.json', 'chat_template.jinja', 'configuration.json')


def _copy_files_by_pattern(source_dir: str, dest_dir: str, pattern: str) -> None:
    for src_path in glob.glob(os.path.join(source_dir, pattern)):
        shutil.copy(src_path, os.path.join(dest_dir, os.path.basename(src_path)))


def _copy_sidecar_file(src_file: str, model_dirs: List[str], output_dir: str, *, overwrite: bool) -> None:
    tgt_path = os.path.join(output_dir, src_file)
    if not overwrite and os.path.exists(tgt_path):
        return
    for model_dir in model_dirs:
        if not model_dir:
            continue
        src_path = os.path.join(model_dir, src_file)
        if os.path.exists(tgt_path) and os.path.exists(src_path) and os.path.samefile(src_path, tgt_path):
            return
        if os.path.isfile(src_path):
            shutil.copy(src_path, tgt_path)
            return
        if os.path.isdir(src_path):
            shutil.copytree(src_path, tgt_path, dirs_exist_ok=True)
            return


def save_checkpoint(model: Optional[Any],
                    processor: Any,
                    output_dir: str,
                    *,
                    safe_serialization: bool = True,
                    max_shard_size: Any = '5GB',
                    model_dirs: List[str] = None,
                    additional_saved_files: Optional[List[str]] = None,
                    state_dict: Optional[Any] = None) -> None:
    """Write a model directory out: weights via ``save_pretrained``, then processor + sidecar files.

    ``model=None`` writes only the processor and copies sidecars -- the streaming transforms already
    wrote their weights and reuse this for the non-weight half. Each sidecar is searched first-come
    across ``model_dirs``: ``additional_saved_files`` and ``preprocessor_config.json`` overwrite any
    existing destination file, while ``args.json``, ``generation_config.json``,
    ``chat_template.jinja``, and ``configuration.json`` are backfilled only when missing from
    ``output_dir`` (preserving files already written by ``save_pretrained`` or the caller).
    ``state_dict`` passes through to ``save_pretrained`` verbatim (``None`` = the model's own); the
    merge component uses it to write a head-stripped dict for a decision-family base whose head
    rides its own sidecar.
    """
    if model is not None:
        if model.__class__.__name__ != 'SentenceTransformer':
            model.save_pretrained(
                output_dir, state_dict=state_dict, safe_serialization=safe_serialization, max_shard_size=max_shard_size)
        else:
            model.save_pretrained(output_dir, safe_serialization=safe_serialization)
            # SentenceTransformer keeps modules/configs as loose .py/.json files; carry them over.
            _copy_files_by_pattern(model.model_dir, output_dir, '*.py')
            _copy_files_by_pattern(model.model_dir, output_dir, '*.json')
    processor.save_pretrained(output_dir)

    if model_dirs is None:
        model_dirs = []
    else:
        model_dirs = model_dirs.copy()
    if model and model.model_dir and model.model_dir not in model_dirs:
        model_dirs.append(model.model_dir)
    for src_file in (*(additional_saved_files or ()), *_OVERWRITE_SIDECAR_FILES):
        _copy_sidecar_file(src_file, model_dirs, output_dir, overwrite=True)
    for src_file in _BACKFILL_SIDECAR_FILES:
        _copy_sidecar_file(src_file, model_dirs, output_dir, overwrite=False)

    if model is None:
        # The streaming merge writes the weights itself, so no save_pretrained copies the model's
        # remote-code files. config.auto_map still points at them (modeling_*.py), which would make
        # the merged directory unloadable. Files the config/processor already wrote are left alone.
        for model_dir in model_dirs:
            if not model_dir:
                continue
            for src_path in glob.glob(os.path.join(model_dir, '*.py')):
                tgt_path = os.path.join(output_dir, os.path.basename(src_path))
                if not os.path.exists(tgt_path):
                    shutil.copy(src_path, tgt_path)
