# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations


def test_kernel_disabled_by_default():
    from swift.dev.config import ModelConfig

    config = ModelConfig(model='dummy')

    assert config.kernels is None


def test_kernel_mapping_config():
    from swift.dev.config import ModelConfig

    config = ModelConfig(
        model='dummy',
        kernels={'pkg.Norm': {
            'op': 'rms_norm',
            'backends': ['npu']
        }},
    )

    assert config.kernels['pkg.Norm']['backends'] == ['npu']
