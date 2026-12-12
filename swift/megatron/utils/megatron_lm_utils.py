# Copyright (c) ModelScope Contributors. All rights reserved.
# Parts of the functions in this file are code borrowed from NVIDIA/Megatron-LM
import copy
import dataclasses
import importlib
import inspect
import numpy as np
import os
import random
import torch
from argparse import Namespace
from contextlib import contextmanager
from datetime import timedelta
from mcore_bridge import set_random_seed, split_cp_inputs
from megatron.core import dist_checkpointing, mpu, parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedObject
from megatron.core.dist_checkpointing.strategies.fully_parallel import (FullyParallelLoadStrategyWrapper,
                                                                        FullyParallelSaveStrategyWrapper)
from megatron.core.dist_checkpointing.strategies.torch import TorchDistLoadShardedStrategy, TorchDistSaveShardedStrategy
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed import FullyShardedDataParallel as megatron_FSDP
from megatron.core.fusions.fused_bias_dropout import bias_dropout_add_fused_train
from megatron.core.fusions.fused_bias_gelu import bias_gelu
from megatron.core.fusions.fused_bias_swiglu import bias_swiglu
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import get_torch_version, is_te_min_version, is_torch_min_version, unwrap_model
from transformers.utils import is_torch_npu_available
from typing import Any, Callable, Dict, Optional, Tuple

from swift.utils import check_json_format, get_logger, init_process_group, is_master, safe_snapshot_download, set_device
from . import megatron_fsdp_checkpoint as fsdp_checkpoint
from .patcher import patch_merge_fn

# async checkpoint is removed in https://github.com/NVIDIA/Megatron-LM/pull/7052

try:
    _async_utils = importlib.import_module('megatron.core.dist_checkpointing.strategies.async_utils')
    AsyncCallsQueue, AsyncRequest = _async_utils.AsyncCallsQueue, _async_utils.AsyncRequest
    HAVE_ASYNC_UTILS = True
except ImportError:
    AsyncCallsQueue = None
    AsyncRequest = None
    HAVE_ASYNC_UTILS = False

logger = get_logger()


@contextmanager
def _patch_megatron_timeout(distributed_timeout_minutes):
    origin_create_group = parallel_state.create_group

    def create_group(ranks=None, timeout=None, *_args, **kwargs):
        if timeout is None:
            timeout = timedelta(minutes=distributed_timeout_minutes)
        return origin_create_group(ranks, timeout, *_args, **kwargs)

    parallel_state.create_group = create_group
    try:
        yield
    finally:
        parallel_state.create_group = origin_create_group


def _initialize_mpu(args):
    """Initialize torch.distributed and core model parallel."""
    if not torch.distributed.is_initialized():
        set_device()
        init_process_group(args.ddp_backend, args.ddp_timeout)
    args.rank = torch.distributed.get_rank()
    args.world_size = torch.distributed.get_world_size()

    if mpu.model_parallel_is_initialized():
        logger.info('model parallel is already initialized')
    else:
        distributed_timeout_minutes = args.ddp_timeout // 60
        with _patch_megatron_timeout(distributed_timeout_minutes):
            mpu.initialize_model_parallel(
                args.tensor_model_parallel_size,
                args.pipeline_model_parallel_size,
                args.virtual_pipeline_model_parallel_size,
                context_parallel_size=args.context_parallel_size,
                expert_model_parallel_size=args.expert_model_parallel_size,
                expert_tensor_parallel_size=args.expert_tensor_parallel_size,
                distributed_timeout_minutes=distributed_timeout_minutes,
            )
        if is_master():
            logger.info(f'TP: {args.tensor_model_parallel_size}, PP: {args.pipeline_model_parallel_size}, '
                        f'VPP: {args.virtual_pipeline_model_parallel_size}, CP: {args.context_parallel_size}, '
                        f'EP: {args.expert_model_parallel_size}, ETP: {args.expert_tensor_parallel_size}')


def initialize_megatron(args):
    # Pytorch distributed.
    _initialize_mpu(args)

    # Random seeds for reproducibility.
    logger.info(f'Setting random seeds to {args.seed}.')
    set_random_seed(args.seed, args.data_parallel_random_init, args.te_rng_tracker)

    # Setup MoE aux loss scale value.
    if args.model_info.is_moe_model:
        from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler
        MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device=torch.cuda.current_device()))


def _get_rng_state(
    fsdp_dtensor: bool = False,
    data_parallel_random_init: bool = False,
    shard_by_dp_cp: bool = True,
    ckpt_dp_cp_size: Optional[int] = None,
):
    """Collect rng state across parallel ranks.

    When ``shard_by_dp_cp=True`` (default), each ``(PP, TP, DPxCP)`` rank saves its own
    ``ShardedObject`` shard with ``replica_id=0`` so per-rank RNG divergence (e.g. under
    Context Parallelism, multimodal ViT dropout, variable-length packing, or
    ``data_parallel_random_init``) is preserved bit-exactly on resume without an
    ``all_gather_object`` across DP ranks.

    When loading a ``dp_cp`` checkpoint under a different ``DPxCP`` world size
    (``ckpt_dp_cp_size != dp_cp_size``), shards are mapped modulo ``ckpt_dp_cp_size``
    while preserving full non-overlapping main-replica coverage for
    ``dist_checkpointing`` integrity validation. ``shard_by_dp_cp=False`` builds the
    legacy 2D ``(PP, TP)`` layout for backward-compatible loading of older checkpoints.

    Note: Older ``ms-swift`` releases that only expect 2D ``(PP, TP)`` RNG keys must pass
    ``--no_load_rng`` when loading checkpoints saved with ``swift_rng_sharding='dp_cp'``.
    """
    rng_state = {
        'random_rng_state': random.getstate(),
        'np_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state(),
        'rng_tracker_states': tensor_parallel.get_cuda_rng_tracker().get_states()
    }

    if fsdp_dtensor:
        return fsdp_checkpoint.build_rng_state(
            rng_state,
            data_parallel_random_init=data_parallel_random_init,
        )

    pp_rank = mpu.get_pipeline_model_parallel_rank()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    dp_cp_rank = mpu.get_data_parallel_rank(with_context_parallel=True)
    dp_cp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)

    if shard_by_dp_cp:
        target_dp_cp_size = dp_cp_size if ckpt_dp_cp_size is None else ckpt_dp_cp_size
        if dp_cp_size >= target_dp_cp_size:
            return ShardedObject(
                'rng_state',
                [rng_state],
                (pp_size, tp_size, target_dp_cp_size),
                (pp_rank, tp_rank, dp_cp_rank % target_dp_cp_size),
                replica_id=dp_cp_rank // target_dp_cp_size,
            )
        # Scale-down (dp_cp_size < target_dp_cp_size): cover every checkpoint shard across
        # active ranks with replica_id=0 so validate_sharding_integrity succeeds; index 0
        # holds shard `dp_cp_rank` for this rank's own RNG restore.
        return {
            idx:
            ShardedObject(
                'rng_state',
                [rng_state],
                (pp_size, tp_size, target_dp_cp_size),
                (pp_rank, tp_rank, shard_idx),
                replica_id=0,
            )
            for idx, shard_idx in enumerate(range(dp_cp_rank, target_dp_cp_size, dp_cp_size))
        }

    if (data_parallel_random_init and torch.distributed.is_initialized() and mpu.get_data_parallel_world_size() > 1):
        rng_state_list = [None for _ in range(mpu.get_data_parallel_world_size())]
        torch.distributed.all_gather_object(
            rng_state_list,
            rng_state,
            group=mpu.get_data_parallel_group(),
        )
    else:
        rng_state_list = [rng_state]

    return ShardedObject('rng_state', rng_state_list, (pp_size, tp_size), (pp_rank, tp_rank), replica_id=dp_cp_rank)


def _is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _resolve_ckpt_rng_topology(
    ckpt_args,
    content_metadata: Dict[str, Any],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return ``(dp_cp_size, dp_size, cp_size)`` for a ``swift_rng_sharding='dp_cp'`` checkpoint."""
    dp_size = content_metadata.get('swift_rng_dp_size')
    cp_size = content_metadata.get('swift_rng_cp_size')
    if _is_pos_int(dp_size) and _is_pos_int(cp_size):
        return dp_size * cp_size, dp_size, cp_size
    world_size = getattr(ckpt_args, 'world_size', None)
    tp_size = getattr(ckpt_args, 'tensor_model_parallel_size', None)
    pp_size = getattr(ckpt_args, 'pipeline_model_parallel_size', None)
    mp_size = tp_size * pp_size if _is_pos_int(tp_size) and _is_pos_int(pp_size) else 0
    if _is_pos_int(world_size) and mp_size > 0 and world_size % mp_size == 0:
        dp_cp_size = world_size // mp_size
        arg_cp = getattr(ckpt_args, 'context_parallel_size', None)
        if _is_pos_int(arg_cp) and dp_cp_size % arg_cp == 0:
            return dp_cp_size, dp_cp_size // arg_cp, arg_cp
        return dp_cp_size, None, None
    return None, None, None


def _generate_state_dict(args,
                         models,
                         optimizer=None,
                         opt_param_scheduler=None,
                         rng_state=None,
                         iteration=None,
                         model_sd_kwargs=None,
                         optim_sd_kwargs=None,
                         fsdp_dtensor: bool = False):
    if fsdp_dtensor and len(models) != 1:
        raise NotImplementedError(
            f'Megatron-FSDP fsdp_dtensor checkpointing supports exactly one model chunk, got {len(models)}. '
            'Virtual pipeline parallel checkpointing is not supported yet.')
    model_sd_kwargs = model_sd_kwargs or {}
    state_dict = {
        'args': Namespace(**check_json_format(vars(args))),
        'checkpoint_version': 3.0,
    }
    if iteration is not None:
        state_dict['iteration'] = iteration
    for i, m in enumerate(models):
        key = 'model'
        if len(models) > 1:
            key = f'model{i}'
        if fsdp_dtensor:
            model_sd = models[i].state_dict_for_save_checkpoint()
        else:
            model_sd = models[i].sharded_state_dict(**model_sd_kwargs)
        state_dict[key] = model_sd

    if not args.no_save_optim:
        if optimizer is not None and not getattr(optimizer, 'is_stub_optimizer', False):
            state_dict['optimizer'] = _optimizer_sharded_state_dict(optimizer, state_dict, optim_sd_kwargs or {})
        if opt_param_scheduler is not None:
            state_dict['opt_param_scheduler'] = opt_param_scheduler.state_dict()

    if not args.no_save_rng and rng_state is not None:
        state_dict['rng_state'] = rng_state
    return state_dict


def _optimizer_sharded_state_dict(optimizer, state_dict, optim_sd_kwargs):
    if is_torch_npu_available():
        from swift.model.npu_patch.megatron_checkpoint import optimizer_sharded_state_dict
        return optimizer_sharded_state_dict(optimizer, state_dict, **optim_sd_kwargs)
    return optimizer.sharded_state_dict(state_dict, **optim_sd_kwargs)


def _load_optimizer_state_dict(optimizer, state_dict):
    optimizer.load_state_dict(state_dict)


def _filter_adapter_state_dict(state_dict, peft_format: bool, adapter_name: str = 'default'):
    """
    When peft_format is True, keep only the requested PEFT adapter and map its
    checkpoint lookup keys from the default adapter slot;
    when False, remove the PEFT format state_dict.

    This function ensures it is called when tuner_type != 'full'.
    """
    if 'model' in state_dict:
        n_models = 1
    else:
        n_models = 0
        while f'model{n_models}' in state_dict:
            n_models += 1

    for i in range(n_models):
        if i == 0 and n_models == 1:
            model_key = 'model'
        else:
            model_key = f'model{i}'
        new_state_dict = {}
        state_dict_model = state_dict[model_key]
        for k, v in state_dict_model.items():
            if peft_format:
                adapter_modules = ('lora_A', 'lora_B', 'modules_to_save')
                if any(f'.{module}.{adapter_name}.' in k for module in adapter_modules):
                    if adapter_name != 'default':
                        # Keep the state-dict key for the target adapter, but read the tensor from the
                        # default adapter slot used by the source checkpoint.
                        for module in adapter_modules:
                            v.key = v.key.replace(f'.{module}.{adapter_name}.', f'.{module}.default.')
                    new_state_dict[k] = v
            else:
                if '.lora_A.' in k or '.lora_B.' in k or 'original_module.' in k:
                    continue
                k = k.replace('base_layer.', '')
                k = k.replace(f'modules_to_save.{adapter_name}.', '')
                if hasattr(v, 'key'):
                    v.key = v.key.replace('base_layer.', '')
                    v.key = v.key.replace(f'modules_to_save.{adapter_name}.', '')
                new_state_dict[k] = v
        state_dict[model_key] = new_state_dict


def _preprocess_common_before_consistancy_check(common_state_dict):
    # Convert args key of type namespace to dictionary
    preprocessed_common_state_dict = copy.deepcopy(common_state_dict)
    preprocessed_common_state_dict['args'] = vars(preprocessed_common_state_dict['args'])
    # Remove rank and local rank from state dict if it exists, since they are expected to be different
    preprocessed_common_state_dict['args'].pop('local_rank', None)
    preprocessed_common_state_dict['args'].pop('rank', None)
    return preprocessed_common_state_dict


def get_sharded_sd_metadata(args):
    sharded_sd_metadata = {'singleton_local_shards': False, 'chained_optim_avoid_prefix': True}
    if getattr(args, 'use_megatron_fsdp', False):
        # Megatron-FSDP shards the distributed optimizer state as DTensors.
        sharded_sd_metadata['distrib_optim_sharding_type'] = 'fsdp_dtensor'
        return sharded_sd_metadata
    force_pre_mcore_014 = not is_torch_min_version('2.6a0')
    if force_pre_mcore_014 and not args.dist_ckpt_save_pre_mcore_014:
        args.dist_ckpt_save_pre_mcore_014 = True
        logger.warning(f'PyTorch version {get_torch_version()} below 2.6 detected.'
                       f' Forcing dist_ckpt_save_pre_mcore_014 behavior.')

    if args.dist_ckpt_save_pre_mcore_014:
        sharded_sd_metadata['distrib_optim_sharding_type'] = 'fully_sharded_model_space'
    else:
        if args.dist_ckpt_optim_fully_reshardable:
            sharded_sd_metadata['distrib_optim_sharding_type'] = 'fully_reshardable'
            sharded_sd_metadata[
                'distrib_optim_fully_reshardable_mem_efficient'] = args.distrib_optim_fully_reshardable_mem_efficient
        else:
            sharded_sd_metadata['distrib_optim_sharding_type'] = 'dp_reshardable'
    return sharded_sd_metadata


def _get_async_strategy_kwargs(async_save: bool) -> Dict[str, Any]:
    """Pick an async save strategy the installed environment can actually run.

    mcore defaults to the `nvrx` strategy, which needs a recent `nvidia-resiliency-ext`; without it the save
    raises, so fall back to mcore's own (deprecated but self-contained) async implementation. mcore versions
    that have no `async_strategy` argument are left alone.
    """
    if not async_save or 'async_strategy' not in inspect.signature(dist_checkpointing.save).parameters:
        return {}
    try:
        from megatron.core.dist_checkpointing.strategies.torch import HAVE_NVRX
    except ImportError:
        HAVE_NVRX = False
    if HAVE_NVRX:
        return {}
    logger.info_once('A compatible `nvidia-resiliency-ext` is unavailable, '
                     'falling back to `async_strategy="mcore"` for `--async_save`.')
    return {'async_strategy': 'mcore'}


def _resolve_async_save(async_save: bool) -> bool:
    """Disable async save when the installed mcore has no async checkpointing subsystem."""
    if async_save and not HAVE_ASYNC_UTILS:
        logger.warning_once('async checkpointing is unavailable in this megatron-core build '
                            '(`dist_checkpointing.strategies.async_utils` is gone in 0.20+, where it '
                            'moved to the nvrx-backed `megatron.training.async_utils`); ignoring '
                            '`--async_save` and saving synchronously.')
        return False
    return async_save


def save_mcore_checkpoint(
    args,
    models,
    optimizer=None,
    opt_param_scheduler=None,
    iteration=1,
    output_dir: Optional[str] = None,
    peft_format: bool = False,
    async_finalize_fn: Optional[Callable] = None,
) -> bool:
    """Save a mcore checkpoint and return whether the weights are still being written asynchronously.

    `async_finalize_fn` runs once an asynchronous save has actually landed on disk; it is ignored for
    synchronous saves, where the caller can simply act after this function returns (see the return value).
    """
    if output_dir is None:
        output_dir = args.output_dir
    models = unwrap_model(models)
    fsdp_dtensor = bool(models) and getattr(args, 'use_megatron_fsdp', False)
    if fsdp_dtensor and args.async_save:
        raise ValueError('Megatron-FSDP fsdp_dtensor checkpoint does not support async_save.')
    rng_state = (
        _get_rng_state(
            fsdp_dtensor=fsdp_dtensor,
            data_parallel_random_init=args.data_parallel_random_init,
        ) if models else None)
    checkpoint_dir = os.path.join(output_dir, f'iter_{iteration:07d}')
    sharded_sd_metadata = get_sharded_sd_metadata(args)
    os.makedirs(checkpoint_dir, exist_ok=True)

    state_dict = _generate_state_dict(
        args,
        models,
        optimizer,
        opt_param_scheduler,
        rng_state,
        iteration=iteration,
        model_sd_kwargs={'metadata': sharded_sd_metadata},
        optim_sd_kwargs={'metadata': sharded_sd_metadata},
        fsdp_dtensor=fsdp_dtensor,
    )
    _filter_adapter_state_dict(state_dict, peft_format)
    # sharded_state_dict() adds dp_cp_group (a ProcessGroup) to the metadata in-place, and it can't be pickled.
    # Megatron-LM drops it the same way (_clean_metadata_for_serialization) before saving.
    content_metadata = {k: v for k, v in sharded_sd_metadata.items() if k != 'dp_cp_group'}
    if not args.no_save_rng and rng_state is not None and not fsdp_dtensor:
        content_metadata['swift_rng_sharding'] = 'dp_cp'
        content_metadata['swift_rng_dp_size'] = mpu.get_data_parallel_world_size(with_context_parallel=False)
        content_metadata['swift_rng_cp_size'] = mpu.get_context_parallel_world_size()
    kwargs = {'content_metadata': content_metadata}
    async_save = _resolve_async_save(args.async_save)
    if not models:  # save GPU memory
        assert 'optimizer' not in state_dict
        async_save = False
        common_path = os.path.join(checkpoint_dir, 'common.pt')
        if is_master():
            state_dict.update(kwargs)
            torch.save(state_dict, common_path)
        async_save_request = None
    elif fsdp_dtensor:
        fsdp_checkpoint.save_checkpoint(args, state_dict, models[0], checkpoint_dir)
        async_save_request = None
    else:
        save_strategy = TorchDistSaveShardedStrategy()
        save_strategy = FullyParallelSaveStrategyWrapper(
            save_strategy,
            mpu.get_data_parallel_group(with_context_parallel=True),
        )
        async_save_request = dist_checkpointing.save(
            state_dict,
            checkpoint_dir,
            save_strategy,
            async_sharded_save=async_save,
            validate_access_integrity=True,
            preprocess_common_before_consistancy_check=_preprocess_common_before_consistancy_check,
            **_get_async_strategy_kwargs(async_save),
            **kwargs)

    if not async_save:
        assert async_save_request is None
        # Wait so everyone is done (necessary)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    if is_master():

        tracker_path = os.path.join(output_dir, 'latest_checkpointed_iteration.txt')
        try:
            # `open_file` was dropped in 0.19; later releases only ship the MultiStorageClient helpers.
            from megatron.core.msc_utils import open_file
        except ImportError:
            open_file = open
        with open_file(tracker_path, 'w') as f:
            f.write(str(iteration))

        def iter_finalize_fn():
            logger.info(f'Successfully saved Megatron model weights in `{output_dir}`.')

        if async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(iter_finalize_fn)
            if async_finalize_fn is not None:
                async_save_request.add_finalize_fn(async_finalize_fn)
        else:
            iter_finalize_fn()

    if async_save:
        schedule_async_save(async_save_request)
    return async_save


# Singleton manager of async calls
# The default is `TemporalAsyncCaller`
_async_calls_queue = AsyncCallsQueue() if HAVE_ASYNC_UTILS else None


def init_persistent_async_worker():
    global _async_calls_queue
    if not HAVE_ASYNC_UTILS:
        return
    # Recreate the async_calls_queue for persistent worker
    # This duplicate step is for backward compatiblity
    _async_calls_queue = AsyncCallsQueue(persistent=True)


def schedule_async_save(async_request: 'AsyncRequest'):
    """Schedule the async save request.

    Args:
        async_request (AsyncRequest): the async save request.
    """
    assert _async_calls_queue is not None, 'async save is disabled without async_utils'
    _async_calls_queue.schedule_async_request(async_request)


def maybe_finalize_async_save(args, blocking: bool = False, terminate=False):
    """Finalizes active async save calls.

    Args:
        blocking (bool, optional): if True, will wait until all active requests
            are done. Otherwise, finalizes only the async request that already
            finished. Defaults to False.
        terminate (bool, optional): if True, the asynchronous queue will
                be closed as the last action of this function.
    """
    if not args.async_save or not HAVE_ASYNC_UTILS:
        return

    _async_calls_queue.maybe_finalize_async_calls(blocking, no_dist=False)

    if terminate:
        _async_calls_queue.close()


def is_empty_async_queue() -> bool:
    """Check if async calls queue is empty. This result is consistent across ranks."""
    if not HAVE_ASYNC_UTILS:
        return True
    return _async_calls_queue.get_num_unfinalized_calls() == 0


def _load_iteration(tracker_path: str):
    if not os.path.exists(tracker_path):
        return 0
    with open(tracker_path, 'r') as f:
        iteration = int(f.read())
    # Get the max iteration retrieved across the ranks.
    if torch.distributed.is_initialized():
        iters_cuda = torch.tensor([iteration], dtype=torch.long, device='cuda')
        torch.distributed.all_reduce(iters_cuda, op=torch.distributed.ReduceOp.MAX)
        iteration = iters_cuda[0].item()
    return iteration


def _reload_offloaded_ple_tables(args, models, load_arg: str = 'mcore_model') -> int:
    """Reload frozen CPU-offloaded PLE n-gram host tables from HF dir after Megatron distcp load."""
    if not models:
        return 0
    bridge = getattr(getattr(models[0], 'config', None), 'bridge', None)
    if not hasattr(bridge, 'load_offloaded_ple_tables'):
        return 0
    expected_ple_targets = 0
    for mg_model in models:
        for module in mg_model.modules():
            ple = getattr(module, 'ple', None)
            ple_emb = getattr(ple, 'ple_embedding', None) if ple is not None else None
            if (ple_emb is not None and getattr(ple_emb, 'cpu_offload', False)
                    and not getattr(ple_emb, '_host_table_loaded', True)
                    and getattr(module, 'layer_number', None) is not None):
                expected_ple_targets += 1
    if expected_ple_targets == 0:
        return 0
    model_dir = getattr(args, 'model_dir', None)
    if not model_dir:
        model_info = getattr(args, 'model_info', None)
        model_dir = getattr(model_info, 'model_dir', None)
    if load_arg == 'mcore_ref_model' and getattr(args, 'ref_model', None):
        ref_model = args.ref_model
        if os.path.isdir(ref_model):
            model_dir = ref_model
        elif ref_model != getattr(args, 'model', None):
            model_dir = safe_snapshot_download(
                ref_model,
                use_hf=getattr(args, 'use_hf', None),
                hub_token=getattr(args, 'hub_token', None),
            )
    if not model_dir:
        raise RuntimeError(f'Found {expected_ple_targets} unloaded CPU-offloaded PLE table(s) after loading '
                           f'Megatron checkpoint ({load_arg}), but could not resolve an HF model directory '
                           '(`args.model_dir` / `args.model_info.model_dir`) to reload them from.')
    loaded_ple_tables = bridge.load_offloaded_ple_tables(models, model_dir)
    if loaded_ple_tables < expected_ple_targets:
        raise RuntimeError(f'Expected to reload {expected_ple_targets} CPU-offloaded PLE table(s) from '
                           f'{model_dir!r}, but `load_offloaded_ple_tables` only loaded {loaded_ple_tables}.')
    return loaded_ple_tables


def load_mcore_checkpoint(args,
                          ddp_models: list,
                          optimizer=None,
                          opt_param_scheduler=None,
                          load_arg: str = 'mcore_model',
                          adapter_name: str = 'default'):
    if load_arg in {'mcore_adapter', 'mcore_ref_adapter'}:
        peft_format = True
    else:
        # 'mcore_model', 'mcore_ref_model'
        peft_format = False
    load_dir = getattr(args, load_arg)

    no_load_optim = args.no_load_optim
    no_load_rng = args.no_load_rng
    finetune = args.finetune
    if not peft_format and args.tuner_type != 'full':
        # When training with LoRA and loading the base model
        no_load_optim = True
        no_load_rng = True
        finetune = True
    models = unwrap_model(ddp_models)
    tracker_path = os.path.join(load_dir, 'latest_checkpointed_iteration.txt')
    iteration = _load_iteration(tracker_path)
    checkpoint_dir = os.path.join(load_dir, f'iter_{iteration:07d}')
    fsdp_dtensor = getattr(args, 'use_megatron_fsdp', False) and fsdp_checkpoint.is_checkpoint(checkpoint_dir)
    if fsdp_dtensor:
        state_dict = fsdp_checkpoint.load_common_state_dict(checkpoint_dir)
        checkpoint_uses_fsdp = getattr(state_dict['args'], 'use_megatron_fsdp', False)
        if not checkpoint_uses_fsdp:
            raise ValueError(f'Checkpoint `{checkpoint_dir}` uses PyTorch DCP storage but was not saved as a '
                             'Megatron-FSDP fsdp_dtensor checkpoint.')
    else:
        state_dict = dist_checkpointing.load_common_state_dict(checkpoint_dir)

    ckpt_tp_pp = (
        state_dict['args'].tensor_model_parallel_size,
        state_dict['args'].pipeline_model_parallel_size,
    )
    run_tp_pp = (
        args.tensor_model_parallel_size,
        args.pipeline_model_parallel_size,
    )
    mismatch_msg = f'(TP, PP) mismatch after resume ({run_tp_pp} vs {ckpt_tp_pp} from checkpoint)'
    # Determine if RNG state will be loaded
    use_3d_rng = False
    if not finetune and not no_load_rng and not getattr(state_dict['args'], 'no_save_rng', False):
        if fsdp_dtensor:
            gen_sd_rng_state = _get_rng_state(
                fsdp_dtensor=True,
                data_parallel_random_init=args.data_parallel_random_init,
            )
        elif ckpt_tp_pp == run_tp_pp:
            content_metadata = state_dict.get('content_metadata')
            if content_metadata is None or (isinstance(content_metadata, dict)
                                            and 'swift_rng_sharding' not in content_metadata):
                gen_sd_rng_state = _get_rng_state(
                    fsdp_dtensor=False,
                    data_parallel_random_init=args.data_parallel_random_init,
                    shard_by_dp_cp=False,
                )
            elif not isinstance(content_metadata, dict):
                gen_sd_rng_state = None
                logger.warning(f'Invalid checkpoint content_metadata type ({type(content_metadata).__name__}); '
                               'RNG state will be ignored.')
            elif content_metadata.get('swift_rng_sharding') == 'dp_cp':
                run_dp_cp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)
                run_dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
                run_cp_size = mpu.get_context_parallel_world_size()
                ckpt_dp_cp_size, ckpt_dp_size, ckpt_cp_size = _resolve_ckpt_rng_topology(
                    state_dict.get('args'), content_metadata)
                if ckpt_dp_cp_size is None:
                    gen_sd_rng_state = None
                    logger.warning('Cannot determine checkpoint DPxCP world size for swift_rng_sharding="dp_cp"; '
                                   'RNG state will be ignored.')
                else:
                    if ckpt_dp_cp_size != run_dp_cp_size:
                        logger.warning(
                            f'DPxCP world size changed after resume ((DP={run_dp_size}, CP={run_cp_size}, '
                            f'DPxCP={run_dp_cp_size}) vs (DP={ckpt_dp_size}, CP={ckpt_cp_size}, '
                            f'DPxCP={ckpt_dp_cp_size}) from checkpoint); degrading RNG restore by mapping ranks '
                            'modulo checkpoint DPxCP shards.')
                    elif ckpt_cp_size is not None and ckpt_cp_size != run_cp_size:
                        logger.warning(
                            f'(DP, CP) topology changed after resume ((DP={run_dp_size}, CP={run_cp_size}) vs '
                            f'(DP={ckpt_dp_size}, CP={ckpt_cp_size}) from checkpoint with identical '
                            f'DPxCP={run_dp_cp_size}); per-rank RNG shards will map across reshaped (DP, CP) '
                            'coordinates and will not be bit-exact.')
                    use_3d_rng = True
                    gen_sd_rng_state = _get_rng_state(
                        fsdp_dtensor=False,
                        data_parallel_random_init=args.data_parallel_random_init,
                        shard_by_dp_cp=True,
                        ckpt_dp_cp_size=ckpt_dp_cp_size,
                    )
            else:
                gen_sd_rng_state = None
                logger.warning(
                    f'Unsupported checkpoint swift_rng_sharding={content_metadata.get("swift_rng_sharding")!r}; '
                    'RNG state will be ignored.')
        else:
            gen_sd_rng_state = None
            logger.info(f'{mismatch_msg}: RNG state will be ignored')
    else:
        gen_sd_rng_state = None
        if ckpt_tp_pp != run_tp_pp:
            logger.info(f'{mismatch_msg}: RNG state will be ignored')
    if fsdp_dtensor:
        sharded_sd_metadata = get_sharded_sd_metadata(args)
    else:
        raw_content_metadata = state_dict.get('content_metadata')
        sharded_sd_metadata = ({
            k: v
            for k, v in raw_content_metadata.items() if not k.startswith('swift_')
        } if isinstance(raw_content_metadata, dict) else raw_content_metadata)
    if (not finetune and not no_load_optim and not getattr(state_dict['args'], 'no_save_optim', False)):
        gen_sd_optim = optimizer
        gen_sd_opt_param_scheduler = opt_param_scheduler

        if (args.use_distributed_optimizer and ckpt_tp_pp != run_tp_pp
                and (sharded_sd_metadata or {}).get('distrib_optim_sharding_type') not in {
                    'fully_reshardable',
                    'fully_sharded_model_space',
                    'fsdp_dtensor',
                }):
            raise RuntimeError(f'{mismatch_msg}: not supported for DistributedOptimizer')
    else:
        gen_sd_optim, gen_sd_opt_param_scheduler = None, None
    optim_sd_kwargs = dict(metadata=sharded_sd_metadata, is_loading=True)
    model_sd_kwargs = dict(metadata=sharded_sd_metadata)
    # TODO: check no_save_optim
    sharded_state_dict = _generate_state_dict(
        args,
        models,
        gen_sd_optim,
        gen_sd_opt_param_scheduler,
        gen_sd_rng_state,
        iteration=iteration,
        model_sd_kwargs=model_sd_kwargs,
        optim_sd_kwargs=optim_sd_kwargs,
        fsdp_dtensor=fsdp_dtensor)
    _filter_adapter_state_dict(sharded_state_dict, peft_format, adapter_name=adapter_name)
    model_keys = [k for k in sharded_state_dict.keys() if k.startswith('model')]  # compat vpp
    for k in model_keys:
        patch_merge_fn(sharded_state_dict[k])
    if fsdp_dtensor:
        state_dict = fsdp_checkpoint.load_checkpoint(args, sharded_state_dict, models[0], checkpoint_dir)
    else:
        load_strategy = TorchDistLoadShardedStrategy()

        load_strategy = FullyParallelLoadStrategyWrapper(load_strategy,
                                                         mpu.get_data_parallel_group(with_context_parallel=True))
        state_dict = dist_checkpointing.load(sharded_state_dict, checkpoint_dir, load_strategy)

    if finetune:
        iteration = 0
    if 'args' in state_dict and not finetune:
        args.consumed_train_samples = getattr(state_dict['args'], 'consumed_train_samples', 0)

    if len(ddp_models) == 1:
        ddp_models[0].load_state_dict(state_dict['model'], strict=False)
    else:
        for i, m in enumerate(ddp_models):
            if f'model{i}' not in state_dict:
                continue
            m.load_state_dict(state_dict[f'model{i}'])

    if not peft_format and models:
        _reload_offloaded_ple_tables(args, models, load_arg=load_arg)

    if not finetune and not no_load_optim:
        if optimizer is not None:
            _load_optimizer_state_dict(optimizer, state_dict['optimizer'])
        if opt_param_scheduler is not None:
            opt_param_scheduler.load_state_dict(state_dict['opt_param_scheduler'])
    elif (args.fp16 or args.bf16) and optimizer is not None:
        optimizer.reload_model_params()

    if not finetune and not no_load_rng:
        if 'rng_state' in state_dict:
            rng_states = state_dict['rng_state']
            if isinstance(rng_states, dict):
                rng_states = rng_states[0]
            if fsdp_dtensor:
                rng_state = fsdp_checkpoint.select_rng_state(
                    rng_states,
                    args.data_parallel_random_init,
                )
            elif not use_3d_rng and args.data_parallel_random_init:
                dp_rank = mpu.get_data_parallel_rank()
                if dp_rank >= len(rng_states):
                    logger.warning(
                        f'DP world size increased with data_parallel_random_init ({len(rng_states)} in checkpoint -> '
                        f'{mpu.get_data_parallel_world_size()} in current run); rank dp_rank={dp_rank} will reuse '
                        f'checkpoint RNG shard {dp_rank % len(rng_states)}.')
                rng_state = rng_states[dp_rank % len(rng_states)]
            else:
                rng_state = rng_states[0]
            random.setstate(rng_state['random_rng_state'])
            np.random.set_state(rng_state['np_rng_state'])
            torch.set_rng_state(rng_state['torch_rng_state'])
            torch.cuda.set_rng_state(rng_state['cuda_rng_state'])
            tensor_parallel.get_cuda_rng_tracker().set_states(rng_state['rng_tracker_states'])
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    logger.info(f'Successfully loaded Megatron model weights from: {load_dir}')
    return iteration


def _set_fsdp_tensor_parallel_attributes(param, partition_dim: int) -> None:
    if not hasattr(param, 'tensor_model_parallel'):
        param.tensor_model_parallel = True
    if not hasattr(param, 'partition_dim'):
        param.partition_dim = partition_dim


def _ensure_fsdp_tensor_parallel_attributes(args, model) -> None:
    """Restore TP metadata omitted when MCore builds parameters without initialization."""
    if not getattr(args, 'use_megatron_fsdp', False):
        return

    from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding

    for module in model.modules():
        weight = getattr(module, 'weight', None)
        if isinstance(module, (VocabParallelEmbedding, ColumnParallelLinear)) and weight is not None:
            _set_fsdp_tensor_parallel_attributes(weight, 0)
        elif isinstance(module, RowParallelLinear) and weight is not None:
            _set_fsdp_tensor_parallel_attributes(weight, 1)
        if isinstance(module, ColumnParallelLinear):
            bias = getattr(module, 'bias', None)
            if bias is not None:
                _set_fsdp_tensor_parallel_attributes(bias, 0)

    if getattr(args, 'expert_tensor_parallel_size', 1) > 1:
        for name, param in model.named_parameters():
            if not (name.startswith('experts.') or '.experts.' in name):
                continue
            if 'linear_fc1.weight' in name or 'linear_fc1.bias' in name:
                _set_fsdp_tensor_parallel_attributes(param, 0)
            elif 'linear_fc2.weight' in name:
                _set_fsdp_tensor_parallel_attributes(param, 1)


def wrap_model(args, models, wrap_with_ddp: bool = True):
    if getattr(args, 'use_megatron_fsdp', False) and is_torch_npu_available():
        from swift.model.npu_patch.megatron_fsdp import patch_megatron_fsdp_optimizer
        patch_megatron_fsdp_optimizer(
            use_precision_aware_optimizer=getattr(args, 'use_precision_aware_optimizer', False))

    # Set tensor model parallel attributes if not set.
    # Only parameters that are already tensor model parallel have these
    # attributes set for them. We should make sure the default attributes
    # are set for all params so the optimizer can use them.
    for m in models:
        _ensure_fsdp_tensor_parallel_attributes(args, m)
        for param in m.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(param)
        m.cuda(torch.cuda.current_device())
    # Fp16
    config = models[0].config
    if args.fp16 or args.bf16:
        models = [Float16Module(config, model_module) for model_module in models]

    # DDP
    if not wrap_with_ddp:
        return models

    kwargs = {}
    for f in dataclasses.fields(DistributedDataParallelConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)

    # compat: SWIFT keeps the user-facing Megatron-LM arg name, while MCore
    # DistributedDataParallelConfig expects grad_reduce_in_fp32.
    if hasattr(args, 'accumulate_allreduce_grads_in_fp32'):
        kwargs['grad_reduce_in_fp32'] = args.accumulate_allreduce_grads_in_fp32
    kwargs['check_for_nan_in_grad'] = True
    ddp_config = DistributedDataParallelConfig(**kwargs)

    # In the Megatron FSDP and DDP use path, we need to initialize the bucket size.
    # If bucket_size is not provided as an input, use sane default.
    # If using very large dp_sizes, make buckets larger to ensure that chunks used in NCCL
    # ring-reduce implementations are large enough to remain bandwidth-bound rather than
    # latency-bound.
    if ddp_config.bucket_size is None:
        ddp_config.bucket_size = max(40000000, 1000000 * mpu.get_data_parallel_world_size(with_context_parallel=True))
    # Set bucket_size to infinity if overlap_grad_reduce is False.
    if not ddp_config.overlap_grad_reduce:
        ddp_config.bucket_size = None

    # Setup stream for DDP initialization with proper synchronization.
    ddp_stream = torch.cuda.Stream()
    ddp_stream.wait_stream(torch.cuda.current_stream())
    if getattr(args, 'use_megatron_fsdp', False):
        DP = megatron_FSDP
    else:
        DP = DDP
    with torch.cuda.stream(ddp_stream):
        models = [
            DP(
                config=config,
                ddp_config=ddp_config,
                module=model_chunk,
                # Turn off bucketing for model_chunk 2 onwards, since communication for these
                # model chunks is overlapped with compute anyway.
                disable_bucketing=(model_chunk_idx > 0) or args.overlap_param_gather_with_optimizer_step,
            ) for (model_chunk_idx, model_chunk) in enumerate(models)
        ]
    # Ensure DDP initialization completes before proceeding on the default stream.
    torch.cuda.current_stream().wait_stream(ddp_stream)

    # Broadcast params from data parallel src rank to other data parallel ranks.
    if args.data_parallel_random_init:
        for m in models:
            m.broadcast_params()

    return models


def get_optimizer_param_scheduler(args, optimizer):
    # Iteration-based training.
    if args.lr_decay_iters is None:
        args.lr_decay_iters = args.train_iters
    lr_decay_steps = args.lr_decay_iters * args.global_batch_size
    wd_incr_steps = args.train_iters * args.global_batch_size
    wsd_decay_steps = None
    if args.lr_wsd_decay_iters is not None:
        wsd_decay_steps = args.lr_wsd_decay_iters * args.global_batch_size
    if args.lr_warmup_fraction is not None:
        lr_warmup_steps = args.lr_warmup_fraction * lr_decay_steps
    else:
        lr_warmup_steps = args.lr_warmup_iters * args.global_batch_size

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=args.lr_warmup_init,
        max_lr=args.lr,
        min_lr=args.min_lr,
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=args.lr_decay_style,
        start_wd=args.start_weight_decay,
        end_wd=args.end_weight_decay,
        wd_incr_steps=wd_incr_steps,
        wd_incr_style=args.weight_decay_incr_style,
        wsd_decay_steps=wsd_decay_steps,
        lr_wsd_decay_style=args.lr_wsd_decay_style,
    )

    return opt_param_scheduler


def should_disable_forward_pre_hook(args):
    """Block forward pre-hook for certain configurations."""
    # Megatron-FSDP manages its own param all-gather, so the distributed optimizer's
    # forward pre-hook must not be disabled/enabled for it.
    return (not getattr(args, 'use_megatron_fsdp', False) and args.use_distributed_optimizer
            and args.overlap_param_gather)


def enable_forward_pre_hook(model_chunks):
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks, param_sync=True):
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def initialize_tp_communicators(args, config):
    """initializing the communicators with user buffers for high-performance tensor-model-parallel
    communication overlap"""
    from transformer_engine.pytorch import module as te_module
    input_shape = [
        (args.seq_length * args.micro_batch_size) // args.context_parallel_size,
        config.hidden_size,
    ]

    if is_te_min_version('2.7.0'):
        UserBufferQuantizationMode = te_module.base.UserBufferQuantizationMode
        quantization_modes = [UserBufferQuantizationMode.FP8 if args.fp8 else UserBufferQuantizationMode.NONE]
        if args.fp8 is not None and args.first_last_layers_bf16 and (args.num_layers_at_start_in_bf16 > 0
                                                                     or args.num_layers_at_end_in_bf16 > 0):
            quantization_modes.append(UserBufferQuantizationMode.NONE)
        # The process group with the target bootstrap backend is created in Transformer Engine.
        te_module.base.initialize_ub(
            shape=input_shape,
            tp_size=args.tensor_model_parallel_size,
            quantization_modes=quantization_modes,
        )
    elif is_te_min_version('1.9.0'):
        # The process group with the target bootstrap backend is created in Transformer Engine.
        te_module.base.initialize_ub(
            shape=input_shape,
            tp_size=args.tensor_model_parallel_size,
            use_fp8=(args.fp8 is not None),
        )


def warmup_jit_function(config, args):
    if args.bf16:
        dtype = torch.bfloat16
    elif args.fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32

    bias = torch.rand(config.ffn_hidden_size // config.tensor_model_parallel_size, dtype=dtype, device='cuda')
    input_tensor = torch.rand(
        (
            args.seq_length // config.context_parallel_size,
            args.micro_batch_size,
            config.ffn_hidden_size // config.tensor_model_parallel_size,
        ),
        dtype=dtype,
        device='cuda',
    )
    # Warmup JIT fusions with the input_tensor grad_enable state of both forward
    # prop and recomputation
    for bias_grad, input_grad in zip([True, True], [False, True]):
        bias.requires_grad, input_tensor.requires_grad = bias_grad, input_grad
        for _ in range(5):
            if config.swiglu:
                output = bias_swiglu(input_tensor, bias)
            else:
                output = bias_gelu(bias, input_tensor)
    del bias, input_tensor, output

    # Warmup fused bias+dropout+add
    if config.sequence_parallel:
        seq_length = args.seq_length // mpu.get_tensor_model_parallel_world_size()
    else:
        seq_length = args.seq_length
    input_tensor = torch.rand(
        (seq_length // config.context_parallel_size, args.micro_batch_size, config.hidden_size),
        dtype=dtype,
        device='cuda',
    )
    residual = torch.rand(
        (seq_length // config.context_parallel_size, args.micro_batch_size, config.hidden_size),
        dtype=dtype,
        device='cuda',
    )
    bias = torch.rand((config.hidden_size), dtype=dtype, device='cuda').expand_as(residual)
    dropout_rate = 0.1
    # Warmup JIT fusions with the input_tensor grad_enable state of both forward
    # prop and recomputation
    for input_grad, bias_grad, residual_grad in zip([False, True], [True, True], [True, True]):
        input_tensor.requires_grad = input_grad
        bias.requires_grad = bias_grad
        residual.requires_grad = residual_grad
        for _ in range(5):
            output = bias_dropout_add_fused_train([input_tensor, bias], residual, dropout_rate)
    del bias, input_tensor, residual, output
    torch.cuda.empty_cache()


def get_batch_on_this_cp_rank(args, batch: Dict[str, Any]):
    """Slice batch input along sequence dimension into multiple chunks,
    which are parallelized across GPUs in a context parallel group.
    """

    # With causal masking, each token only attends to its prior tokens. Simply split
    # sequence into CP chunks can result in severe load imbalance. That's to say, chunks
    # at the end of sequence have bigger workload than others. To address this issue,
    # we split sequence into 2*CP ranks. Assuming CP=2, we then get 4 chunks, chunk_0
    # and chunk_3 are assigned to GPU0, chunk_1 and chunk_2 are assigned to GPU1, so
    # that we can get balanced workload among GPUs in a context parallel group.
    cp_size = mpu.get_context_parallel_world_size()
    if cp_size > 1:
        keys = ['labels', 'position_ids', 'loss_scale']
        if not args.is_multimodal:
            # Multimodal models will handle CP in input_embeds.
            keys.append('input_ids')

        packed_seq_params = batch.get('packed_seq_params')
        cp_partition_mode = getattr(args, 'cp_partition_mode', 'zigzag')
        kwargs = {}
        if cp_partition_mode == 'contiguous':
            kwargs['cp_partition_mode'] = 'contiguous'
        for key, val in batch.items():
            if key not in keys:
                continue
            if args.task_type in ('seq_cls', 'embedding', 'generative_reranker') and key == 'labels':
                continue
            if val is not None:
                batch[key] = split_cp_inputs(val, getattr(packed_seq_params, 'cu_seqlens_q', None), -1, **kwargs)
        attention_mask = batch.get('attention_mask')
        if is_torch_npu_available() and attention_mask is not None and attention_mask.ndim >= 4:
            batch['attention_mask'] = split_cp_inputs(attention_mask, getattr(packed_seq_params, 'cu_seqlens_q', None),
                                                      -2, **kwargs)

    return batch
