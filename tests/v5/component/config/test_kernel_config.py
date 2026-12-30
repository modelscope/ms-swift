# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import pytest

from swift.dev.config import DistributedConfig, ModelConfig


def test_kernel_disabled_by_default():
    config = ModelConfig(model='dummy')

    assert config.enable_kernel is False


def test_kernel_can_be_enabled():
    config = ModelConfig(
        model='dummy',
        enable_kernel=True,
    )

    assert config.enable_kernel is True


@pytest.mark.parametrize(
    'distributed, is_megatron, match',
    [
        (DistributedConfig(mode='ray'), False, "cannot run under mode='ray'"),
        (DistributedConfig(backend='megatron'), True, 'not supported on the Megatron backend'),
    ],
)
def test_kernel_refuses_shapes_it_silently_no_ops_on(distributed, is_megatron, match):
    """The surgery patches the real HF module in place: a Ray proxy stub or the Megatron build never
    reaches the kernelize call, so both are refused instead of ignoring --enable_kernel."""
    from swift.dev.config.validate import _check_enable_kernel

    with pytest.raises(ValueError, match=match):
        _check_enable_kernel(ModelConfig(model='dummy', enable_kernel=True), distributed, is_megatron)
    # The transformers backend under local/ray-internal modes keeps the knob effective.
    _check_enable_kernel(
        ModelConfig(model='dummy', enable_kernel=True), DistributedConfig(mode='local'), is_megatron=False)
