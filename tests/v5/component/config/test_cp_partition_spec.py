# Copyright (c) ModelScope Contributors. All rights reserved.
"""An explicitly requested CP layout must reach the model: the processor splits the batch in it and
every gather in the model undoes it, so a layout silently dropped on the way to the worker would
scramble the sequence. The CP width is irrelevant to that (``parallel_spec='dp1cp2'`` leaves the size
field at its default), and the default layout is not forwarded so the baseline kwargs stay as they
were.
"""
from __future__ import annotations

from swift.dev.builder.model import _distributed_model_kwargs
from swift.dev.config import DistributedConfig


def _layout(dist: DistributedConfig) -> tuple:
    kwargs = _distributed_model_kwargs(dist)
    strict = kwargs.pop('_strict_distributed_kwargs', ())
    return kwargs.get('cp_partition_mode'), 'cp_partition_mode' in strict


def test_requested_layout_reaches_the_model_regardless_of_how_cp_is_spelled():
    for dist in (
            DistributedConfig(backend='megatron', cp_partition_mode='contiguous'),
            DistributedConfig(backend='megatron', parallel_spec='dp1cp2', cp_partition_mode='contiguous'),
    ):
        assert _layout(dist) == ('contiguous', True)


def test_default_layout_is_not_forwarded():
    assert _layout(DistributedConfig(backend='megatron', context_parallel_size=2)) == (None, False)
