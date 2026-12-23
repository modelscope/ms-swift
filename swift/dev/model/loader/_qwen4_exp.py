# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import json
import os
import re
import torch
from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from safetensors import safe_open
from torch import nn
from transformers import PreTrainedModel
from twinkle.model.host_embedding import HostEmbedding
from types import MethodType

from swift.dev.utils import get_env_args, get_logger

logger = get_logger()
_QWEN4_EXP_PLE_INPUT_IDS = ContextVar('qwen4_exp_ple_input_ids', default=None)
_SHARD_PATTERN = re.compile(r'^shard_(\d+)\.weight$')
_TABLE_KEY_PATTERN = re.compile(r'layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(?P<rest>.+)$')


def iter_ple_tables(model: PreTrainedModel):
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
    """Offload the PLE table to host memory; on by default."""
    if 'NGRAM_EMBEDDING_CPU_OFFLOAD' in os.environ:
        return get_env_args('NGRAM_EMBEDDING_CPU_OFFLOAD', bool, True)
    if 'PLE_CPU_OFFLOAD' in os.environ:
        logger.warning_once('`PLE_CPU_OFFLOAD` is deprecated; use `NGRAM_EMBEDDING_CPU_OFFLOAD`.')
        return get_env_args('PLE_CPU_OFFLOAD', bool, True)
    return True


def maybe_offload(model: PreTrainedModel) -> None:
    """Keep PLE tables out of sharders and optimizers when offload is enabled."""
    offload = parse_cpu_offload()
    pinned = kept = 0
    for _, ple, table in iter_ple_tables(model):
        weight = table.weight
        if not offload:
            kept += 1
            continue
        if weight.device.type == 'meta':
            continue
        if weight.dim() != 2:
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


def attach_host_tables(model: PreTrainedModel, model_dir: str) -> int:
    """Materialize deferred PLE tables directly from the base checkpoint."""
    if not parse_cpu_offload():
        return 0
    loaded = 0
    for layer_index, _, table in iter_ple_tables(model):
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
        raise ValueError(f'No PLE n-gram table shards for layer {layer_index} in the checkpoint.')

    table = torch.empty(tuple(shape), dtype=dtype)
    row = 0
    with ExitStack() as stack:
        handles = {}

        def read(key, filename):
            if filename not in handles:
                handles[filename] = stack.enter_context(
                    safe_open(os.path.join(model_dir, filename), framework='pt', device='cpu'))
            return handles[filename].get_tensor(key)

        scale = read(*scale_entry).to(torch.float32) if scale_entry is not None else None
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


def _patch_qwen4_exp_ple_input_ids(model) -> None:
    """Supply PLE ids for precomputed multimodal embeddings without reverse lookup."""
    if not getattr(model.config.text_config, 'ple_layer_ids', None):
        return
    core = model.model
    if getattr(core, '_swift_ple_input_ids_patched', False):
        return
    forward = core.forward
    if 'ple_input_ids' in inspect.signature(forward).parameters:
        return
    language_model = core.language_model

    @wraps(getattr(language_model.reverse_embedding, '__func__', language_model.reverse_embedding))
    def _reverse_embedding(self, inputs_embeds):
        context = _QWEN4_EXP_PLE_INPUT_IDS.get()
        if context is not None and context[0] is self and context[1] is not None:
            return context[1]
        return self._swift_reverse_embedding(inputs_embeds)

    @wraps(getattr(forward, '__func__', forward))
    def _forward(self, *args, ple_input_ids=None, **kwargs):
        inputs_embeds = kwargs.get('inputs_embeds')
        if ple_input_ids is not None and inputs_embeds is not None:
            if ple_input_ids.shape != inputs_embeds.shape[:2]:
                raise ValueError('ple_input_ids must match the batch and sequence dimensions of inputs_embeds.')
        token = _QWEN4_EXP_PLE_INPUT_IDS.set((self.language_model, ple_input_ids))
        try:
            return self._swift_ple_forward(*args, **kwargs)
        finally:
            _QWEN4_EXP_PLE_INPUT_IDS.reset(token)

    language_model._swift_reverse_embedding = language_model.reverse_embedding
    language_model.reverse_embedding = MethodType(_reverse_embedding, language_model)
    core._swift_ple_forward = forward
    core.forward = MethodType(_forward, core)
    core._swift_ple_input_ids_patched = True
