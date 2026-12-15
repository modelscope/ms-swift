# Copyright (c) ModelScope Contributors. All rights reserved.
"""Qwen4 PLE host offload and checkpoint integration.

The frozen n-gram table stays unregistered so sharders and ``state_dict()`` never see it.
Full checkpoints merge it explicitly; deferred FSDP2 ranks read it from the base checkpoint.
"""
from __future__ import annotations

import json
import os
import re
import torch
from contextlib import ExitStack
from peft import PeftModel
from safetensors import safe_open
from torch import nn
from transformers import PreTrainedModel
from transformers.integrations import is_deepspeed_zero3_enabled
from typing import Dict, Iterator, Optional, Tuple

from swift.utils import get_env_args, get_logger

logger = get_logger()

_SHARD_PATTERN = re.compile(r'^shard_(\d+)\.weight$')
_TABLE_KEY_PATTERN = re.compile(r'layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(?P<rest>.+)$')


class HostEmbedding(nn.Module):
    """A frozen embedding table that lives on CPU and is invisible to sharders.

    The wrapped ``nn.Embedding`` is deliberately not registered (``object.__setattr__``),
    so it never reaches ``named_parameters``, the optimizer or ``state_dict()``.
    Staging through a pinned buffer lets the host-to-device copy overlap with compute.
    """

    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        embedding.to('cpu')
        object.__setattr__(self, '_embedding', embedding)
        object.__setattr__(self, '_staging', None)

    @property
    def weight(self) -> torch.Tensor:
        return self._embedding.weight

    def _staging_buffer(self, n: int, use_event: bool):
        table = self._embedding.weight
        buffer, event = self._staging or (None, None)
        if buffer is None or buffer.shape[0] < n:
            if event is not None:
                event.synchronize()  # an in-flight copy may still be reading the old buffer
            buffer = torch.empty(n, table.shape[-1], dtype=table.dtype, pin_memory=torch.cuda.is_available())
            event = torch.cuda.Event() if use_event and buffer.is_pinned() else None
            object.__setattr__(self, '_staging', (buffer, event))
        return buffer[:n], event

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        table = self._embedding.weight
        if table.device.type != 'cpu':
            return self._embedding(input_ids.to(table.device)).to(input_ids.device)
        if input_ids.device.type == 'cpu':
            return self._embedding(input_ids)
        ids = input_ids.detach().to('cpu', copy=False)
        # `torch.cuda.Event` only orders streams on CUDA devices.
        buffer, event = self._staging_buffer(ids.numel(), use_event=input_ids.device.type == 'cuda')
        if event is not None:
            event.synchronize()  # the previous asynchronous copy must land before refilling
        torch.index_select(table, 0, ids.reshape(-1).long(), out=buffer)
        rows = buffer.to(input_ids.device, non_blocking=event is not None)
        if event is not None:
            event.record()
        return rows.view(*input_ids.shape, table.shape[-1])

    def collect_host_state(self, prefix: str = '') -> Dict[str, torch.Tensor]:
        return {f'{prefix}weight': self.weight}

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        # Backward compatibility: checkpoints written while the table was still exposed
        # through `state_dict()` carry it. Restore on CPU and consume the key so strict
        # loads do not report it as unexpected.
        key = prefix + 'weight'
        if key in state_dict:
            weight = state_dict.pop(key)
            if weight.shape != self.weight.shape or weight.dtype != self.weight.dtype:
                error_msgs.append(f'{key}: host table shape or dtype does not match the model.')
            else:
                self.weight.data.copy_(weight.to(self.weight.device))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)


def iter_ple_tables(model: nn.Module) -> Iterator[Tuple[int, nn.Module, nn.Embedding]]:
    """Yield ``(layer_index, ple_embedding, ngram_table)`` for every PLE layer."""
    language_model = getattr(getattr(model, 'model', None), 'language_model', None)
    if language_model is None or not hasattr(language_model, 'layers'):
        return
    for layer_index, layer in enumerate(language_model.layers):
        ple = getattr(layer, 'ple', None)
        if ple is None:
            continue
        table = getattr(getattr(ple, 'ple_embedding', None), 'ngram_embedding', None)
        if isinstance(table, nn.Embedding):
            yield layer_index, ple, table


def parse_cpu_offload() -> bool:
    """Offload the PLE n-gram table to host memory; on by default.

    A host-resident table cannot receive gradients, so offloading freezes it -- including
    under full fine-tuning. Set `NGRAM_EMBEDDING_CPU_OFFLOAD=0` to keep the table trainable.
    """
    if 'NGRAM_EMBEDDING_CPU_OFFLOAD' in os.environ:
        return get_env_args('NGRAM_EMBEDDING_CPU_OFFLOAD', bool, True)
    if 'PLE_CPU_OFFLOAD' in os.environ:
        logger.warning_once('`PLE_CPU_OFFLOAD` is deprecated; use `NGRAM_EMBEDDING_CPU_OFFLOAD`.')
        return get_env_args('PLE_CPU_OFFLOAD', bool, True)
    return True


def maybe_offload(model: PreTrainedModel) -> None:
    """Replace each PLE table with a host-resident :class:`HostEmbedding` (idempotent).

    `NGRAM_EMBEDDING_CPU_OFFLOAD=0` leaves the table as a regular trainable parameter.
    """
    offload = parse_cpu_offload()

    pinned = kept = 0
    for _, ple, table in iter_ple_tables(model):
        weight = table.weight
        if not offload:
            kept += 1
            continue
        if weight.device.type == 'meta':
            # A structure-only (dummy) model has no storage to move.
            continue
        if weight.dim() != 2:
            # Already flattened by a partitioner (e.g. DeepSpeed zero.Init).
            logger.warning('Skipping PLE host offload: the n-gram table was flattened by the partitioner.')
            continue
        if weight.requires_grad:
            weight.requires_grad_(False)
            logger.warning('NGRAM_EMBEDDING_CPU_OFFLOAD: the PLE n-gram table is offloaded to host CPU '
                           'and frozen, so it will not be trained.')
        ple.ple_embedding.ngram_embedding = HostEmbedding(table)
        pinned += 1

    if pinned:
        logger.info('Pinned Qwen4Exp PLE n-gram embedding(s) on host CPU and excluded them from the '
                    'optimizer/sharding.')
    if kept:
        logger.info('NGRAM_EMBEDDING_CPU_OFFLOAD is disabled: the PLE n-gram table stays on the accelerator.')


def prepare_qwen4_exp_ple_model(args, model):
    if args.model_type not in {'qwen4_exp', 'qwen4_moe'}:
        return model
    if is_deepspeed_zero3_enabled():
        logger.warning('The PLE n-gram table cannot be offloaded under DeepSpeed: `zero.Init()` flattens it '
                       'before it can be moved to host memory. Use `--fsdp fsdp2` to train this model with '
                       'the table offloaded.')
    elif args.tuner_type == 'full' and parse_cpu_offload():
        logger.warning('The PLE n-gram table is offloaded to host memory and frozen. '
                       'Set NGRAM_EMBEDDING_CPU_OFFLOAD=0 to train it on the accelerator.')
    if isinstance(model, PeftModel):
        model = model.model
    maybe_offload(model)
    return model


def build_offload_device_map(model: nn.Module, target_device: str) -> Optional[Dict[str, str]]:
    """Put the PLE table on CPU and every other weight on `target_device`.

    The two sets must be exclusive and cover all tensors, or `dispatch_model` leaves
    entries on `meta` or drags the table back to the accelerator.
    """
    ngram_ids = {id(mod) for _, _, mod in iter_ple_tables(model)}
    cpu_paths = {name for name, mod in model.named_modules() if id(mod) in ngram_ids}
    if not cpu_paths:
        return None
    device_map: Dict[str, str] = {}

    def _walk(module: nn.Module, prefix: str = '') -> None:
        if prefix in cpu_paths:
            device_map[prefix] = 'cpu'
            return
        # `prefix=''` always has descendants to inspect; a named one only when it is
        # an ancestor of a CPU-placed table.
        if prefix and not any(path.startswith(f'{prefix}.') for path in cpu_paths):
            device_map[prefix] = target_device
            return
        for child_name, child in module.named_children():
            _walk(child, f'{prefix}.{child_name}' if prefix else child_name)
        for param_name, _ in module.named_parameters(recurse=False):
            device_map[f'{prefix}.{param_name}' if prefix else param_name] = target_device
        for buffer_name, _ in module.named_buffers(recurse=False):
            device_map[f'{prefix}.{buffer_name}' if prefix else buffer_name] = target_device

    _walk(model)
    return device_map


def attach_host_tables(model: PreTrainedModel, model_dir: str) -> int:
    """Materialize meta PLE tables from the checkpoint shards on deferred ranks.

    Under FSDP2 `cpu_ram_efficient_loading`, non-source ranks skip reading the
    checkpoint and hold meta tensors until Accelerate broadcasts rank 0's state. The
    host table cannot take part in that broadcast, so it is read directly from the
    model directory on every such rank -- the checkpoint being the only source it has.
    """
    if not parse_cpu_offload():
        return 0  # a device-resident table is a normal parameter and is broadcast normally
    loaded = 0
    for layer_index, ple, table in iter_ple_tables(model):
        if not table.weight.is_meta:
            continue
        weight = _read_table_from_checkpoint(model_dir, layer_index, table.weight.shape, table.weight.dtype)
        table.weight = nn.Parameter(weight, requires_grad=table.weight.requires_grad)
        loaded += 1
    if loaded:
        logger.info(f'Loaded {loaded} Qwen4Exp PLE n-gram table(s) from {model_dir}.')
    return loaded


def _read_table_from_checkpoint(model_dir: str, layer_index: int, shape, dtype) -> torch.Tensor:
    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)['weight_map']
    else:
        single_path = os.path.join(model_dir, 'model.safetensors')
        if not os.path.isfile(single_path):
            raise FileNotFoundError(f'No safetensors checkpoint found under {model_dir!r}.')
        with safe_open(single_path, framework='pt', device='cpu') as f:
            weight_map = {key: 'model.safetensors' for key in f.keys()}
    prefix = f'layers.{layer_index}.ple.ple_embedding.ngram_embedding.'

    numbered, single, scale_entry = {}, None, None
    for key, filename in weight_map.items():
        match = _TABLE_KEY_PATTERN.search(key)
        if match is None or int(match.group(1)) != layer_index:
            continue
        rest = match.group('rest')
        shard = _SHARD_PATTERN.match(rest)
        if shard is not None:
            numbered[int(shard.group(1))] = (key, filename)
        elif rest == 'weight':
            single = (key, filename)
        elif rest.endswith('weight_scale'):
            scale_entry = (key, filename)
    if numbered:
        shards = [numbered[i] for i in sorted(numbered)]
    elif single is not None:
        shards = [single]
    else:
        raise ValueError(f'No PLE n-gram table shards for layer {layer_index} in the checkpoint index.')

    table = torch.empty(tuple(shape), dtype=dtype)
    row = 0
    with ExitStack() as stack:
        handles = {}

        def read(key, filename):
            if filename not in handles:
                handles[filename] = stack.enter_context(
                    safe_open(os.path.join(model_dir, filename), framework='pt', device='cpu'))
            return handles[filename].get_tensor(key)

        scale = None
        if scale_entry is not None:
            scale = read(*scale_entry).to(torch.float32)
        for key, filename in shards:
            tensor = read(key, filename)
            if tensor.dtype == torch.float8_e4m3fn:
                if scale is None:
                    raise ValueError(f'{key} is fp8 but {prefix}weight_scale is missing from the checkpoint.')
                tensor = (tensor.to(torch.float32) * scale).to(dtype)
            else:
                tensor = tensor.to(dtype)
            if row + tensor.shape[0] > table.shape[0]:
                raise ValueError(f'{key} overflows the PLE table: checkpoint has more than {table.shape[0]} rows.')
            table[row:row + tensor.shape[0]] = tensor
            row += tensor.shape[0]
    if row != table.shape[0]:
        raise ValueError(f'PLE table for layer {layer_index} has {row} rows in the checkpoint, '
                         f'model expects {table.shape[0]}.')
    return table
