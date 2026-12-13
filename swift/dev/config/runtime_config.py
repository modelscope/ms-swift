# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass

from .base import Config


@dataclass
class RuntimeConfig(Config):
    """Side-effectful run settings that do not belong to a business recipe."""

    seed: int = 42
    # Data-parallel workers the MERGE weight transform splits its key-space across; throughput only,
    # output identical for any value. The load-time quantize transform does not read this.
    weight_transform_parallel_size: int = 1
