# Copyright (c) ModelScope Contributors. All rights reserved.
"""Host-resident tensors that must stay out of ``nn.Module.state_dict()``."""
from __future__ import annotations

from typing import Dict, Optional, Protocol, runtime_checkable

import torch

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
