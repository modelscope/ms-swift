# Copyright (c) ModelScope Contributors. All rights reserved.
"""External sampler plugin: select it by pointing ``--sampler`` AT THIS FILE (not ``@register``).

Constructor contract: ``Cls(model, *, engine_args, device_mesh, template, remote_group)``;
``engine_args`` is passed verbatim for a custom sampler.
"""
from __future__ import annotations

import logging
from typing import Any, List

from twinkle.sampler import TransformersSampler

logger = logging.getLogger(__name__)


class LoggingTransformersSampler(TransformersSampler):
    """The transformers engine plus one log line per ``sample``; ``__init__`` is inherited from the base."""

    def sample(self, trajectories: Any, *args, **kwargs) -> List[Any]:
        count = len(trajectories) if hasattr(trajectories, '__len__') else 1
        logger.info(f'[custom_sampler] LoggingTransformersSampler sampling {count} trajector(y/ies)')
        return super().sample(trajectories, *args, **kwargs)
