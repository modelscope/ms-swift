# Copyright (c) ModelScope Contributors. All rights reserved.
"""Spawn-safe entrypoint for Swift's vLLM-Ascend compatibility patches."""
from vllm_ascend.worker.worker import NPUWorker


class SwiftNPUWorker(NPUWorker):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Ascend's constructor loads its platform/worker patches first. Repair
        # captured model aliases before load_model constructs any MoE layers.
        from .vllm_ascend import patch_vllm_ascend_runtime
        patch_vllm_ascend_runtime()
