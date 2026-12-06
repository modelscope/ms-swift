# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Static-analysis-only bindings for IDEs/type checkers; runtime resolution stays lazy
    # via ``__getattr__`` below (this block never executes at runtime).
    from .env import get_dist_setting, get_hf_endpoint, is_dist, is_master, use_hf_hub
    from .hf_config import HfConfigFactory
    from .hub import get_hub, safe_snapshot_download
    from .logger import get_logger
    from .torch_utils import get_n_params_grads, to_device
    from .utils import (add_version_to_work_dir, append_to_jsonl, check_json_format, deep_getattr,
                        deepspeed_zero_stage, get_env_args, json_parse_to_dict, parse_args,
                        resolve_deepspeed_config, resolve_fsdp_config, seed_everything,
                        split_list, split_str_parts_by)

# Public name -> defining submodule; imports are deferred (PEP 562) so importing this package
# never eager-loads torch/hub/transformers-heavy submodules (swift.dev.config relies on this).
_LAZY_ATTRS = {
    'get_dist_setting': 'env',
    'get_hf_endpoint': 'env',
    'is_dist': 'env',
    'is_master': 'env',
    'use_hf_hub': 'env',
    'get_logger': 'logger',
    'HfConfigFactory': 'hf_config',
    'get_hub': 'hub',
    'safe_snapshot_download': 'hub',
    'get_n_params_grads': 'torch_utils',
    'to_device': 'torch_utils',
    'add_version_to_work_dir': 'utils',
    'append_to_jsonl': 'utils',
    'check_json_format': 'utils',
    'deep_getattr': 'utils',
    'deepspeed_zero_stage': 'utils',
    'get_env_args': 'utils',
    'json_parse_to_dict': 'utils',
    'parse_args': 'utils',
    'resolve_deepspeed_config': 'utils',
    'resolve_fsdp_config': 'utils',
    'seed_everything': 'utils',
    'split_list': 'utils',
    'split_str_parts_by': 'utils',
}

__all__ = [
    'get_logger',
    'get_dist_setting',
    'get_hf_endpoint',
    'is_dist',
    'is_master',
    'use_hf_hub',
    'to_device',
    'get_n_params_grads',
    'check_json_format',
    'deep_getattr',
    'deepspeed_zero_stage',
    'resolve_deepspeed_config',
    'resolve_fsdp_config',
    'get_env_args',
    'json_parse_to_dict',
    'parse_args',
    'split_list',
    'split_str_parts_by',
    'HfConfigFactory',
    'get_hub',
    'safe_snapshot_download',
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(importlib.import_module(f'.{module_name}', __name__), name)
    globals()[name] = value  # cache: resolve once, subsequent lookups skip __getattr__
    return value


def __dir__():
    return sorted(__all__)
