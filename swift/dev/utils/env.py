# Copyright (c) ModelScope Contributors. All rights reserved.
"""Named accessors for swift/dev's environment variables; reading only, no business logic."""
import os
from typing import Tuple


def _strtobool(val: str) -> int:
    """Parse a boolean env value: ``y/yes/t/true/on/1`` -> 1, ``n/no/f/false/off/0`` -> 0, else ValueError.

    Inlined to avoid importing transformers when reading an env flag.
    """
    val = val.lower()
    if val in ('y', 'yes', 't', 'true', 'on', '1'):
        return 1
    if val in ('n', 'no', 'f', 'false', 'off', '0'):
        return 0
    raise ValueError(f'invalid truth value {val!r}')


def use_hf_hub():
    """``USE_HF``: resolve models/datasets from HuggingFace Hub instead of ModelScope."""
    return _strtobool(os.environ.get('USE_HF', '0'))


def random_dataset_response() -> bool:
    """``RANDOM_DATASET_RESPONSE``: pick a random answer from a multi-answer response column."""
    return bool(_strtobool(os.environ.get('RANDOM_DATASET_RESPONSE', 'False')))


def dataset_offline() -> bool:
    """``HF_DATASETS_OFFLINE`` (falling back to ``HF_HUB_OFFLINE``): load datasets from local cache only.

    ``HF_DATASETS_OFFLINE`` takes precedence; unset/empty/malformed values read as False
    so a stray typo never aborts a run.
    """
    for key in ('HF_DATASETS_OFFLINE', 'HF_HUB_OFFLINE'):
        val = os.environ.get(key)
        if val is None or val == '':
            continue
        try:
            return bool(_strtobool(val))
        except ValueError:
            return False
    return False


def get_hf_endpoint():
    hf_endpoint = os.environ.get('HF_ENDPOINT', 'https://huggingface.co/')
    if hf_endpoint.endswith('/'):
        hf_endpoint = hf_endpoint[:-1]
    return hf_endpoint


def get_dist_setting() -> Tuple[int, int, int, int]:
    """return rank, local_rank, world_size, local_world_size"""
    rank = int(os.getenv('RANK', -1))
    # A blank/non-numeric LOCAL_RANK (a launcher script or Dockerfile leaving `LOCAL_RANK=`) must read as
    # unset: raising from here would break every entry point that calls get_dist_setting.
    try:
        local_rank = int(os.getenv('LOCAL_RANK', -1))
    except ValueError:
        local_rank = -1
    world_size = int(os.getenv('WORLD_SIZE') or os.getenv('_PATCH_WORLD_SIZE') or 1)
    # compat deepspeed launch
    local_world_size = int(os.getenv('LOCAL_WORLD_SIZE', None) or os.getenv('LOCAL_SIZE', 1))
    return rank, local_rank, world_size, local_world_size


def is_master():
    rank = get_dist_setting()[0]
    return rank in {-1, 0}


def is_dist():
    """Determine if the training is distributed"""
    rank, local_rank, _, _ = get_dist_setting()
    return rank >= 0 and local_rank >= 0


def log_level() -> str:
    """``LOG_LEVEL``: the level name dev's logger emits at (default ``INFO``)."""
    return os.environ.get('LOG_LEVEL', 'INFO').upper()


def log_only_master() -> bool:
    """``LOG_ONLY_MASTER``: quiet non-master ranks to ERROR (default true); false lets every
    rank emit at ``LOG_LEVEL``."""
    return bool(_strtobool(os.environ.get('LOG_ONLY_MASTER', 'True')))
