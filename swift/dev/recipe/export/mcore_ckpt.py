# Copyright (c) ModelScope Contributors. All rights reserved.
"""mcore ``torch_dist`` checkpoint kernels for the dev weight-transform conversions.

``parallel_meta`` (a JSON-safe parallel-layout dict) is stored under ``state_dict['args']`` as
an :class:`argparse.Namespace` and mirrored into ``args.json`` by the caller.
"""
from __future__ import annotations

import json
import os
import torch
from argparse import Namespace
from packaging import version
from typing import Any, Dict, List, Optional

from swift.dev.utils.logger import get_logger

logger = get_logger()


def _megatron_dist_checkpointing():
    import megatron.core
    from megatron.core import dist_checkpointing

    global _mcore_017
    if _mcore_017 is None:
        _mcore_017 = version.parse(megatron.core.__version__) >= version.parse('0.17.0rc0')
    return dist_checkpointing


_mcore_017: Optional[bool] = None


def _unwrap_models(models: List[Any]) -> List[Any]:
    """Strip DDP/Float16Module wrappers (megatron core's ``unwrap_model``), never the model itself."""
    from megatron.core.utils import unwrap_model

    return unwrap_model(models)


def _dp_group_with_cp():
    from megatron.core import mpu

    return mpu.get_data_parallel_group(with_context_parallel=True)


def _sharded_sd_metadata() -> Dict[str, Any]:
    """The metadata every ShardedTensor and the checkpoint's common state carry (no optimizer state is written)."""
    return {
        'singleton_local_shards': False,
        'chained_optim_avoid_prefix': True,
        'distrib_optim_sharding_type': 'dp_reshardable',
    }


def _preprocess_common_before_consistancy_check(common_state_dict):
    """Namespace -> dict and drop per-rank keys, so the cross-rank common-state check passes."""
    import copy

    preprocessed = copy.deepcopy(common_state_dict)
    preprocessed['args'] = vars(preprocessed['args'])
    preprocessed['args'].pop('local_rank', None)
    preprocessed['args'].pop('rank', None)
    return preprocessed


def patch_merge_fn(state_dict_model: Dict[str, Any]) -> None:
    """Replace mcore's ``apply_swiglu_sharded_factory`` merge with a shared-storage-aware one.

    Upstream concatenates SwiGLU gate/up shards even when they share one storage, which copies
    needlessly and breaks TP>1 resharding (NVIDIA/Megatron-LM#1380).
    """
    from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory

    def sh_ten_merge_fn(sub_state_dict):
        with torch.no_grad():
            shared_storage = sub_state_dict[0].untyped_storage()
            if all(shared_storage.data_ptr() == tensor.untyped_storage().data_ptr() for tensor in sub_state_dict):
                element_size = sub_state_dict[0].element_size()
                total_numel = sum(tensor.numel() for tensor in sub_state_dict)
                if shared_storage.nbytes() == total_numel * element_size:
                    dim_0 = sum(tensor.shape[0] for tensor in sub_state_dict)
                    shape = (dim_0, ) + sub_state_dict[0].shape[1:]
                    combined_tensor = torch.empty(
                        shape, dtype=sub_state_dict[0].dtype,
                        device=sub_state_dict[0].device).set_(shared_storage, 0, shape)
                    return combined_tensor
            return torch.cat(sub_state_dict)

    for v in state_dict_model.values():
        if isinstance(v, ShardedTensorFactory) and 'apply_swiglu_sharded_factory' in v.merge_fn.__qualname__:
            v.merge_fn = sh_ten_merge_fn


def _filter_adapter_state_dict(state_dict: Dict[str, Any], peft_format: bool, adapter_name: str = 'default') -> None:
    """Keep only the LoRA keys (``peft_format=True``) or only the base keys (``False``), in place.

    The ``False`` half also strips ``base_layer.`` / ``modules_to_save.{adapter}.`` path segments
    so a merged model loads as a plain one.
    """
    if 'model' in state_dict:
        n_models = 1
    else:
        n_models = 0
        while f'model{n_models}' in state_dict:
            n_models += 1

    for i in range(n_models):
        model_key = 'model' if i == 0 and n_models == 1 else f'model{i}'
        new_state_dict = {}
        state_dict_model = state_dict[model_key]
        for k, v in state_dict_model.items():
            if peft_format:
                adapter_modules = ('lora_A', 'lora_B', 'modules_to_save')
                if any(f'.{module}.' in k for module in adapter_modules):
                    if adapter_name != 'default':
                        # PEFT stores the adapter under `default` while the model looks it up under
                        # `adapter_name`; remap only the READ key (`v.key`), not the state-dict key.
                        for module in adapter_modules:
                            v.key = v.key.replace(f'.{module}.{adapter_name}.', f'.{module}.default.')
                    new_state_dict[k] = v
            else:
                if '.lora_A.' in k or '.lora_B.' in k or 'original_module.' in k:
                    continue
                k = k.replace('base_layer.', '')
                k = k.replace(f'modules_to_save.{adapter_name}.', '')
                v.key = v.key.replace('base_layer.', '')
                v.key = v.key.replace(f'modules_to_save.{adapter_name}.', '')
                new_state_dict[k] = v
        state_dict[model_key] = new_state_dict


def _wrapped_key_candidates(key: str) -> List[str]:
    """The peft-wrapped spellings a checkpoint may store a base parameter under."""
    if '.' not in key:
        return []
    module_key, param_key = key.rsplit('.', 1)
    return [
        f'{module_key}.base_layer.{param_key}',
        f'{module_key}.modules_to_save.default.{param_key}',
    ]


def _remap_object_read_key(value: Any, checkpoint_keys: set) -> bool:
    if value.unique_key in checkpoint_keys:
        return False
    suffix = value.unique_key[len(value.key):]  # '/shard_<offset>_<shape>'
    for cand in _wrapped_key_candidates(value.key):
        if cand + suffix in checkpoint_keys:
            value.key = cand
            return True
    return False


def _remap_factory_read_key(value: Any, checkpoint_keys: set) -> bool:
    # The swiglu factory's children share the factory key, or carry '_w'/'_v' suffixes under
    # singleton_local_shards; either form proves the wrapped tensor exists. build_fn derives
    # child keys from the (remapped) factory key.
    if value.key in checkpoint_keys:
        return False
    for cand in _wrapped_key_candidates(value.key):
        if cand in checkpoint_keys or f'{cand}_w' in checkpoint_keys:
            value.key = cand
            return True
    return False


def _remap_tensor_read_key(value: Any, checkpoint_keys: set) -> bool:
    if value.key in checkpoint_keys:
        return False
    for cand in _wrapped_key_candidates(value.key):
        if cand in checkpoint_keys:
            value.key = cand
            return True
    return False


def _remap_wrapped_read_keys(state_dict_model: Dict[str, Any], checkpoint_keys: set) -> int:
    """Point base-weight READ keys at the peft-wrapped names a LoRA checkpoint stores them under.

    A LoRA checkpoint keeps frozen base tensors (and TE ``_extra_state``) under ``base_layer.``;
    the bare model's read keys carry no wrapper segment. Only keys absent from the checkpoint
    are remapped, and only onto wrapped names it actually holds; local state-dict keys are
    untouched. Returns the number of remapped entries.
    """
    from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor, ShardedTensorFactory

    remapped = 0

    def _visit(value: Any) -> None:
        nonlocal remapped
        if isinstance(value, dict):
            for v in value.values():
                _visit(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                _visit(v)
        elif isinstance(value, ShardedObject):
            remapped += _remap_object_read_key(value, checkpoint_keys)
        elif isinstance(value, ShardedTensorFactory):
            remapped += _remap_factory_read_key(value, checkpoint_keys)
        elif isinstance(value, ShardedTensor):
            remapped += _remap_tensor_read_key(value, checkpoint_keys)

    _visit(state_dict_model)
    return remapped


def _remap_base_read_keys(sharded_state_dict: Dict[str, Any], checkpoint_dir: str, n_models: int,
                          peft_format: bool) -> None:
    """Base-weight loads only: translate read keys onto the names the checkpoint actually holds.

    A LoRA-training checkpoint stores base tensors under their peft wrapper names ('base_layer.',
    'modules_to_save.default.'); a full checkpoint already matches and this is a no-op.
    """
    if peft_format:
        return
    # load_sharded_metadata (in serialization) includes ShardedObjects; the tensors-only re-export
    # would miss the TE ``_extra_state`` keys a LoRA checkpoint stores under ``base_layer.``.
    from megatron.core.dist_checkpointing.serialization import load_sharded_metadata

    checkpoint_keys = set(load_sharded_metadata(checkpoint_dir))
    n_remapped = 0
    for key in _model_state_keys(n_models):
        n_remapped += _remap_wrapped_read_keys(sharded_state_dict[key], checkpoint_keys)
    if n_remapped:
        logger.info(f'Remapped {n_remapped} base-weight read keys onto the peft-wrapped names '
                    f'stored in {checkpoint_dir}.')


def _model_state_keys(n_models: int) -> List[str]:
    return ['model'] if n_models == 1 else [f'model{i}' for i in range(n_models)]


def save_mcore_dist_checkpoint(models: List[Any],
                               output_dir: str,
                               parallel_meta: Dict[str, Any],
                               iteration: int = 1) -> None:
    """Write bare mcore models as a ``torch_dist`` checkpoint under ``output_dir``.

    No optimizer/RNG state is written; layout is ``iter_{iteration:07d}/`` plus the
    ``latest_checkpointed_iteration.txt`` tracker written by the master rank.
    """
    dist_checkpointing = _megatron_dist_checkpointing()
    from megatron.core.dist_checkpointing.strategies.fully_parallel import FullyParallelSaveStrategyWrapper
    from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy

    models = _unwrap_models(models)
    checkpoint_dir = os.path.join(output_dir, f'iter_{iteration:07d}')
    metadata = _sharded_sd_metadata()
    os.makedirs(checkpoint_dir, exist_ok=True)

    state_dict: Dict[str, Any] = {
        'args': Namespace(**dict(parallel_meta)),
        'checkpoint_version': 3.0,
        'iteration': iteration,
    }
    for key, model in zip(_model_state_keys(len(models)), models):
        state_dict[key] = model.sharded_state_dict(metadata=metadata)

    if _mcore_017:
        save_strategy = TorchDistSaveShardedStrategy()
    else:
        from megatron.core.dist_checkpointing.serialization import get_default_save_sharded_strategy
        save_strategy = get_default_save_sharded_strategy()
    save_strategy = FullyParallelSaveStrategyWrapper(save_strategy, _dp_group_with_cp())
    dist_checkpointing.save(
        state_dict,
        checkpoint_dir,
        save_strategy,
        async_sharded_save=False,
        validate_access_integrity=True,
        preprocess_common_before_consistancy_check=_preprocess_common_before_consistancy_check,
        content_metadata=metadata)

    # Everyone must be done before the tracker is published.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    from swift.dev.utils import is_master

    if is_master():
        tracker_path = os.path.join(output_dir, 'latest_checkpointed_iteration.txt')
        with open(tracker_path, 'w') as f:
            f.write(str(iteration))
        logger.info(f'Successfully saved Megatron model weights in `{output_dir}`.')


def _load_iteration(tracker_path: str) -> int:
    """Read the tracker, then take the MAX across ranks so a partial mount degrades, not crashes."""
    from twinkle import Platform

    iteration = 0
    if os.path.exists(tracker_path):
        with open(tracker_path) as f:
            iteration = int(f.read().strip())
    if torch.distributed.is_initialized():
        iters_cuda = torch.tensor([iteration], dtype=torch.long, device=Platform.get_local_device())
        torch.distributed.all_reduce(iters_cuda, op=torch.distributed.ReduceOp.MAX)
        iteration = int(iters_cuda[0].item())
    return iteration


def load_mcore_dist_checkpoint(models: List[Any],
                               load_dir: str,
                               parallel_meta: Dict[str, Any],
                               *,
                               peft_format: bool = False,
                               adapter_name: str = 'default',
                               hf_model_dir: Optional[str] = None) -> int:
    """Load a ``torch_dist`` checkpoint into bare mcore models; returns the loaded iteration.

    TP/PP resharding is native to ``dist_checkpointing.load``; RNG is never restored by a
    conversion and ``finetune`` is always True. ``hf_model_dir`` repopulates the host-resident
    tensors a ``torch_dist`` checkpoint leaves out (CPU-offloaded PLE n-gram tables).
    """
    dist_checkpointing = _megatron_dist_checkpointing()
    from megatron.core.dist_checkpointing.strategies.fully_parallel import FullyParallelLoadStrategyWrapper
    from megatron.core.dist_checkpointing.strategies.torch import TorchDistLoadShardedStrategy

    models = _unwrap_models(models)
    tracker_path = os.path.join(load_dir, 'latest_checkpointed_iteration.txt')
    iteration = _load_iteration(tracker_path)
    checkpoint_dir = os.path.join(load_dir, f'iter_{iteration:07d}')
    state_dict = dist_checkpointing.load_common_state_dict(checkpoint_dir)

    ckpt_args = state_dict.get('args')
    if ckpt_args is None:
        # Twinkle-saved megatron checkpoints carry no 'args' in the common state: the layout the
        # sharded load needs lives in content_metadata, and there is nothing to compare here.
        ckpt_tp_pp = None
    else:
        ckpt_tp_pp = (
            ckpt_args.tensor_model_parallel_size,
            ckpt_args.pipeline_model_parallel_size,
        )
    run_tp_pp = (
        parallel_meta['tensor_model_parallel_size'],
        parallel_meta['pipeline_model_parallel_size'],
    )
    if ckpt_tp_pp != run_tp_pp:
        logger.info(f'(TP, PP) mismatch after resume ({run_tp_pp} vs {ckpt_tp_pp} from checkpoint): '
                    'RNG state will be ignored')

    # The load template must carry the checkpoint's own content_metadata so ShardedTensor
    # replica/shard expectations line up with how the checkpoint was written.
    metadata = state_dict.get('content_metadata')
    sharded_state_dict: Dict[str, Any] = {
        'args': Namespace(**dict(parallel_meta)),
        'checkpoint_version': 3.0,
        'iteration': iteration,
    }
    for key, model in zip(_model_state_keys(len(models)), models):
        sharded_state_dict[key] = model.sharded_state_dict(metadata=metadata)
    _filter_adapter_state_dict(sharded_state_dict, peft_format, adapter_name=adapter_name)
    _remap_base_read_keys(sharded_state_dict, checkpoint_dir, len(models), peft_format)
    for key in [k for k in sharded_state_dict if k.startswith('model')]:  # compat vpp
        patch_merge_fn(sharded_state_dict[key])

    if _mcore_017:
        load_strategy = TorchDistLoadShardedStrategy()
    else:
        from megatron.core.dist_checkpointing.serialization import get_default_load_sharded_strategy
        load_strategy = get_default_load_sharded_strategy(checkpoint_dir)
    load_strategy = FullyParallelLoadStrategyWrapper(load_strategy, _dp_group_with_cp())
    state_dict = dist_checkpointing.load(sharded_state_dict, checkpoint_dir, load_strategy)

    if len(models) == 1:
        # strict=False: the load template carries exactly the keys the checkpoint holds, so
        # strictness would only reject checkpoint/model drift twice.
        models[0].load_state_dict(state_dict['model'], strict=False)
    else:
        for i, model in enumerate(models):
            if f'model{i}' in state_dict:
                model.load_state_dict(state_dict[f'model{i}'])

    if hf_model_dir is not None:
        reload_offloaded_ple_tables(models, hf_model_dir)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    logger.info(f'Successfully loaded Megatron model weights from: {load_dir}')
    return iteration


def reload_offloaded_ple_tables(models: List[Any], hf_model_dir: str) -> None:
    """Repopulate the CPU-offloaded PLE n-gram host tables from the HF model directory.

    With ``NGRAM_EMBEDDING_CPU_OFFLOAD=1`` they are unregistered host tensors, so a Megatron
    checkpoint never carries them; the bridge of a model without such tables has no loader.
    """
    bridge = getattr(getattr(models[0], 'config', None), 'bridge', None)
    load_tables = getattr(bridge, 'load_offloaded_ple_tables', None)
    if load_tables is not None:
        load_tables(models, hf_model_dir)


#: Tuner keys plus the non-tuner keys a conversion consumes -- the args.json surface a source
#: mcore checkpoint may carry.
_SOURCE_TUNER_KEYS = (
    'tuner_type',
    'freeze_llm',
    'freeze_vit',
    'freeze_aligner',
    'freeze_parameters',
    'freeze_parameters_regex',
    'freeze_parameters_ratio',
    'trainable_parameters',
    'trainable_parameters_regex',
    'target_modules',
    'target_regex',
    'modules_to_save',
    'lora_rank',
    'lora_alpha',
    'lora_dropout',
    'lora_bias',
    'lora_dtype',
    'use_rslora',
)
TARGET_MODULE_KEYWORDS = ('all-linear', 'all-embedding', 'all-router')
_LORA_CONFIG_ALIASES = (
    ('lora_rank', 'r'),
    ('lora_alpha', 'lora_alpha'),
    ('lora_dropout', 'lora_dropout'),
    ('lora_bias', 'bias'),
    ('use_rslora', 'use_rslora'),
    ('target_modules', 'target_modules'),
    ('modules_to_save', 'modules_to_save'),
)


def _read_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_source_args(ckpt_dir: Optional[str]) -> Dict[str, Any]:
    """Read the tuner/task settings a source mcore checkpoint was trained with, from its args.json.

    Only the consumed keys are picked out; ``mcore_model`` is dropped for a full-parameter
    checkpoint so its stale self-reference never pins a later conversion's source. LoRA
    hyper-parameters absent from args.json are read from the checkpoint's adapter_config.json.
    """
    res: Dict[str, Any] = {}
    if ckpt_dir is None:
        return res
    old_args = _read_json(os.path.join(ckpt_dir, 'args.json'))
    keys = list(_SOURCE_TUNER_KEYS) + ['mcore_model', 'task_type', 'num_labels', 'bridge_backend']
    for key in keys:
        old_value = old_args.get(key)
        if old_value is not None:
            res[key] = old_value
    adapter_config = _read_json(os.path.join(ckpt_dir, 'adapter_config.json'))
    for key, source_key in _LORA_CONFIG_ALIASES:
        value = adapter_config.get(source_key)
        if value is None or key in res:
            continue
        if key == 'target_modules' and isinstance(value, str) and value not in TARGET_MODULE_KEYWORDS:
            res.setdefault('target_regex', value)
        else:
            res[key] = value
    if res.get('tuner_type') == 'full':
        res.pop('mcore_model', None)
    return res
