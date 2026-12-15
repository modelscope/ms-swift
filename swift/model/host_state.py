# Copyright (c) ModelScope Contributors. All rights reserved.
"""Host-resident tensors that must stay out of ``nn.Module.state_dict()``."""
from __future__ import annotations

import torch
from torch import nn
from typing import Dict, Optional, Protocol, runtime_checkable


class HostEmbedding(nn.Module):
    """A frozen embedding table that lives on CPU and is invisible to sharders."""

    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        if embedding.weight.requires_grad or embedding.weight.is_meta:
            raise ValueError('HostEmbedding requires a materialized, frozen embedding table.')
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
            # Later training steps also write into buffers allocated during inference.
            with torch.inference_mode(False):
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
        return {f'{prefix}weight': self.weight.detach()}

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


_CHECKPOINT_WRAPPER = '_checkpoint_wrapped_module.'


@runtime_checkable
class HostStateProtocol(Protocol):

    def collect_host_state(self, prefix: str = '') -> Dict[str, torch.Tensor]:
        """Tensors a full checkpoint must carry, keyed by state-dict name."""
        ...


def merge_host_state(model: torch.nn.Module,
                     state_dict: Optional[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
    """Add every host-state module's tensors to a full checkpoint dict (no-op if none)."""
    modules = [(name, module) for name, module in model.named_modules() if isinstance(module, HostStateProtocol)]
    if not modules:
        return state_dict
    state_dict = dict(model.state_dict() if state_dict is None else state_dict)
    for name, module in modules:
        # Activation checkpointing strips this prefix from `state_dict()` keys.
        name = name.replace(_CHECKPOINT_WRAPPER, '')
        state_dict.update(module.collect_host_state(f'{name}.' if name else ''))
    return state_dict
