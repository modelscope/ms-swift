# Copyright (c) ModelScope Contributors. All rights reserved.
"""`_check_cp_partition_mode` must read the CP width through `_context_parallel_size`: the spec
spelling (`parallel_spec='dp1cp2'`) leaves the size field at its default, so a size-field-only
gate lets a contiguous CP training layout walk past it.
"""
from __future__ import annotations

import pytest

from swift.dev.config import DistributedConfig
from swift.dev.config.validate import _check_cp_partition_mode


def test_contiguous_cp_refused_when_cp_is_spelled_only_in_the_spec():
    # size field stays 1; the cp axis lives only in the DeviceMesh string.
    dist = DistributedConfig(backend='megatron', parallel_spec='dp1cp2', cp_partition_mode='contiguous')
    assert (dist.context_parallel_size or 1) == 1
    with pytest.raises(NotImplementedError, match='cp_partition_mode="contiguous"'):
        _check_cp_partition_mode(dist, True)


def test_contiguous_partition_stays_legal_without_any_cp():
    # No CP anywhere (spec has no cp axis): the checkpoint-repartition spelling is fine.
    dist = DistributedConfig(backend='megatron', parallel_spec='dp2', cp_partition_mode='contiguous')
    _check_cp_partition_mode(dist, True)
