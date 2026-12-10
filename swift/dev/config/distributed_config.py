# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union

from .base import Config


@dataclass
class DistributedConfig(Config):
    """Distributed training and parallelism settings."""

    # === DeepSpeed ===
    deepspeed: Optional[str] = None
    zero_hpz_partition_size: Optional[int] = None
    deepspeed_autotp_size: Optional[int] = None

    # === FSDP ===
    fsdp: Optional[str] = None
    # FSDP's own settings (wrapping policy, sharding, offload) as a JSON object/file.
    fsdp_config: Optional[Dict[str, Any]] = None

    # === Launch ===
    # 'remote' drives a twinkle-server (model = served id, backend = server engine); 'ray' (default)
    # runs actors in DeviceGroups; 'local' is in-process -- a torchrun driver must not use mode='ray'.
    mode: Literal['ray', 'local', 'remote'] = 'ray'
    # Run name handed to twinkle.initialize(name=...); only read in mode='ray'.
    ray_exp_name: Optional[str] = None
    # Gateway root of the twinkle-server to drive in mode='remote' (required there, ignored
    # otherwise). twinkle_client appends '/api/v1' itself, so pass the gateway base WITHOUT it.
    server_base_url: Optional[str] = None
    # Bearer token for the twinkle-server gateway in mode='remote'; None = unauthenticated.
    server_api_key: Optional[str] = None

    # === DDP ===
    # Collective timeout (transformers backend); a long first step can trip the default.
    ddp_timeout: Optional[int] = None
    ddp_find_unused_parameters: Optional[bool] = None
    # Broadcast buffers from rank 0 each forward; off is a throughput win when there are none.
    ddp_broadcast_buffers: Optional[bool] = None
    # All-reduce bucket size; larger overlaps communication better, delays the first reduction.
    ddp_bucket_cap_mb: Optional[int] = None
    # Fixed reduction order; faster but wrong when the active parameter set varies per step.
    ddp_static_graph: Optional[bool] = None
    # This process's rank, supplied by the launcher (-1 = not launched distributed); set by torchrun.
    local_rank: int = -1

    # === Backend ===
    # 'unsloth' rides transformers construction (LoRA/full-param); None/'hf' is plain transformers.
    backend: Optional[Literal['megatron', 'hf', 'unsloth']] = None
    # Megatron-only: which bridge converts mcore checkpoints (training load + export).
    bridge_backend: Literal['mcore-bridge', 'megatron-bridge'] = 'mcore-bridge'

    # === Parallel layout (backend-agnostic) ===
    # 'dp4tp2pp2' via DeviceMesh.from_spec (dp/fsdp/tp/pp/cp/ep/etp/epfsdp/vpp + 'sp'); both read it.
    # A bare positive integer N is the same as 'dpN' (N cards, data parallel only).
    parallel_spec: Optional[str] = None

    @property
    def world_size(self) -> Optional[int]:
        """The trainer's card count; ``None`` when nothing declares it (a plain local run).

        The count is never a separate input: ``parallel_spec`` names it through its axes. Without a
        spec a ray driver takes ``NPROC_PER_NODE``, else every device it sees (CUDA_VISIBLE_DEVICES /
        ASCEND_RT_VISIBLE_DEVICES already filter it); that fallback is resolved once and kept, because
        a worker actor only sees its own card(s). A torchrun-launched Megatron trainer builds its
        DeviceMesh up front and declares the count in ``WORLD_SIZE``; the transformers backend in
        local mode keeps ``None`` and reads the process group when it builds.
        """
        if self.parallel_spec:
            from twinkle import DeviceMesh

            return DeviceMesh.from_spec(self.parallel_spec).mesh.size
        if self.backend == 'megatron':
            launcher_world = int(os.environ.get('WORLD_SIZE') or 0)
            if launcher_world:
                return launcher_world
        if self.mode != 'ray':
            return None
        if '_visible_world_size' not in self.__dict__:
            from swift.dev.builder.model import _visible_device_count

            self._visible_world_size = max(int(os.environ.get('NPROC_PER_NODE') or 0) or _visible_device_count(), 1)
        return self._visible_world_size

    # === Megatron ===
    # Distributed subset of legacy MegatronArguments; None keeps Megatron's own default.
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    context_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    # Megatron TP-SP (activations split along the sequence inside TP regions); distinct from
    # TemplateConfig.sequence_parallel_size (transformers Ulysses). Only effective when tp > 1.
    sequence_parallel: bool = False
    use_distributed_optimizer: bool = True
    # Shard parameters with Megatron-FSDP (NOT the transformers backend's ``fsdp`` above);
    # requires use_distributed_optimizer, incompatible with context_parallel_size > 1 (validate).
    use_megatron_fsdp: bool = False
    # Defaults to 'selective' (mirrors gradient_checkpointing=True on transformers); explicit
    # 'none' means off (normalized to None in process).
    recompute_granularity: Optional[Literal['selective', 'full', 'none']] = 'selective'
    recompute_method: Optional[Literal['uniform', 'block']] = None
    recompute_num_layers: Optional[int] = None
    # Which submodules are recomputed ('core_attn'/'mlp'/'moe'); finer than recompute_granularity.
    recompute_modules: List[str] = field(default_factory=lambda: ['core_attn'])

    # === Megatron: expert & context parallel detail ===
    # TP width inside expert layers, which may differ from the dense tp size.
    expert_tensor_parallel_size: int = 1
    # How CP ranks exchange keys/values ('p2p'/'a2a'/'allgather', or a per-layer list).
    cp_comm_type: Optional[Union[str, List[str]]] = None
    # 'zigzag' interleaves so every rank gets early and late positions (even causal-attention
    # work); 'contiguous' gives each rank one block and leaves the first rank less to do.
    cp_partition_mode: Literal['zigzag', 'contiguous'] = 'zigzag'
    # What the DP optimizer shards; 'optim_grads_params' is ZeRO-3-equivalent.
    data_parallel_sharding_strategy: Literal['no_shard', 'optim', 'optim_grads',
                                             'optim_grads_params'] = ('optim_grads_params')

    # === Megatron: pipeline layout ===
    # Interleaved (virtual) stages per rank: shrinks the bubble, costs an activation set per stage.
    virtual_pipeline_model_parallel_size: Optional[int] = None
    # Explicit layer-to-stage assignment overriding the even split.
    pipeline_model_parallel_layout: Optional[str] = None
    # First/last stage layer counts (those two stages also carry the embedding and the loss).
    decoder_first_pipeline_num_layers: Optional[int] = None
    decoder_last_pipeline_num_layers: Optional[int] = None
    # Count the embedding / the loss as a layer when splitting.
    account_for_embedding_in_pipeline_split: bool = False
    account_for_loss_in_pipeline_split: bool = False

    # === Megatron: communication overlap ===
    # Refused by plain 'muon' (whole parameters); 'dist_muon' accepts them.
    overlap_grad_reduce: bool = False
    overlap_param_gather: bool = False
    # Overlap the parameter gather with the optimizer step itself; requires overlap_param_gather.
    overlap_param_gather_with_optimizer_step: bool = False
    overlap_p2p_comm: bool = True
    # Batch the pipeline's send+receive into one call; None takes Megatron's default.
    batch_p2p_comm: Optional[bool] = None
    # Pad buckets so every rank reduces/gathers at the same offsets; without it the overlaps
    # stop overlapping.
    align_grad_reduce: bool = True
    align_param_gather: bool = True
    # TP communication/GEMM overlap; needs Transformer Engine and a userbuffer configuration.
    tp_comm_overlap: bool = False
    # Warm-up collective on every NCCL communicator so the first real step pays no setup cost.
    nccl_comm_warmup: bool = False
