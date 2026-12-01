# Copyright (c) ModelScope Contributors. All rights reserved.
# The distillation family (gkd / opsd / mopd): assembly builds the cluster, run_distill trains.
from __future__ import annotations

from swift.dev.recipe.distill.assembly import (
    DISTILL_SIGNALS,
    build_distill_driver,
    distill_dataset_rows,
    distill_group_requests,
    distill_sampling_params,
    initialize_distill_cluster,
)
from swift.dev.recipe.distill.run_distill import run_distill, run_gkd, run_mopd, run_opsd, train_distill_rows
from swift.dev.recipe.distill.signal import teacher_signal
from swift.dev.recipe.resources import DistillResources
from swift.dev.utils.scoring import response_ids_from_feature

__all__ = [
    "DISTILL_SIGNALS",
    "DistillResources",
    "build_distill_driver",
    "distill_dataset_rows",
    "distill_group_requests",
    "distill_sampling_params",
    "initialize_distill_cluster",
    "response_ids_from_feature",
    "run_distill",
    "run_gkd",
    "run_mopd",
    "run_opsd",
    "train_distill_rows",
]
