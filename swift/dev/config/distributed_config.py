# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union

from .base import Config

CARD_COUNT_RULE = 'a bare card count must be a positive integer (4 means dp4: 4 cards, data parallel only).'

#: Role FSDP values that explicitly turn FSDP off for one role while the trainer keeps its own.
_ROLE_FSDP_DISABLED = frozenset({'none', 'off'})


def is_role_fsdp_disabled(value: Optional[str]) -> bool:
    return isinstance(value, str) and value.strip().lower() in _ROLE_FSDP_DISABLED


def resolve_role_fsdp(
    role_fsdp: Optional[str],
    distributed_config: 'DistributedConfig',
    *,
    deepspeed: Optional[str] = None,
) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Resolve one role's ``(fsdp, fsdp_config)`` from the trainer's engine settings.

    Unset (``None``) inherits the trainer's ``--fsdp`` and ``--fsdp_config``; ``'none'``/``'off'``
    disables FSDP for the role; any other value selects the role's own FSDP preset/config file while
    keeping the trainer's ``fsdp_config`` override. An explicit role ``deepspeed`` wins over an
    inherited FSDP selection so the role never carries both engines.
    """
    if deepspeed:
        return None, None
    if role_fsdp is None:
        return distributed_config.fsdp, distributed_config.fsdp_config
    if is_role_fsdp_disabled(role_fsdp):
        return None, None
    return role_fsdp, distributed_config.fsdp_config


def bare_card_count(value: Any) -> Optional[int]:
    """The card count a bare layout value names; ``None`` for a named layout, left to the DeviceMesh
    parser (its keys start with a letter)."""
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f'{value!r}: {CARD_COUNT_RULE}')
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            # Neither a count nor a layout name. Returning None here would hand it to the mesh parser
            # as "a named layout", and every downstream falsy check then reads it as "unset" -- so an
            # explicitly empty --parallel_spec would silently size the run from the visible cards.
            raise ValueError(f'{value!r}: an empty parallel_spec is not a layout. Pass a card count '
                             '(4 means dp4) or a named layout such as tp2dp2, or omit the flag entirely.')
        if text.isdigit():
            return int(text)
        # A leading digit or minus is meant as a count: never a layout the parser should spell out.
        if not (text[0].isdigit() or text[0] == '-'):
            return None
        raise ValueError(f'{value!r}: {CARD_COUNT_RULE}')
    # Another spelling (a mapping) is the DeviceMesh parser's to accept or refuse.
    return None


def normalize_parallel_spec(value: Any) -> Any:
    """The DeviceMesh spelling of a layout value: a bare card count becomes ``'dpN'``.

    ``4`` and ``'4'`` both name the pure data-parallel layout on 4 cards. A bool, a non-positive or a
    fractional count is refused rather than guessed at; a named layout is left to the DeviceMesh
    parser. Idempotent.
    """
    count = bare_card_count(value)
    if count is None:
        return value
    if count < 1:
        raise ValueError(f'{value!r}: {CARD_COUNT_RULE}')
    return f'dp{count}'


#: The per-axis size fields, each paired with the DeviceMesh axis it spells in a layout.
_AXIS_SIZE_FIELDS = (
    ('tensor_model_parallel_size', 'tp_size'),
    ('pipeline_model_parallel_size', 'pp_size'),
    ('context_parallel_size', 'cp_size'),
    ('expert_model_parallel_size', 'ep_size'),
    ('expert_tensor_parallel_size', 'etp_size'),
    ('virtual_pipeline_model_parallel_size', 'vpp_size'),
)
_AXIS_NAMES = {'tp_size': 'tp', 'pp_size': 'pp', 'cp_size': 'cp', 'ep_size': 'ep', 'etp_size': 'etp', 'vpp_size': 'vpp'}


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
    # Under remote an unset backend is auto-detected from the gateway capabilities response
    # (supported_models[].training_backend), falling back to the 'hf' branch when unknown.
    backend: Optional[Literal['megatron', 'hf', 'unsloth']] = None
    # Megatron-only: which bridge converts mcore checkpoints (training load + export).
    bridge_backend: Literal['mcore-bridge', 'megatron-bridge'] = 'mcore-bridge'

    # === Parallel layout (backend-agnostic) ===
    # 'dp4tp2pp2' via DeviceMesh.from_spec (dp/fsdp/tp/pp/cp/ep/etp/epfsdp/vpp + 'sp'); both read it.
    # A bare positive integer N is the same as 'dpN' (N cards, data parallel only).
    parallel_spec: Optional[str] = None

    def __post_init__(self) -> None:
        # Every reader (world_size, the mesh builders, the Megatron shim that runs before
        # process_configs) must see the canonical spelling, so the layout is normalized here.
        self.parallel_spec = normalize_parallel_spec(self.parallel_spec)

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
            from swift.dev.utils.torch_utils import visible_device_count

            self._visible_world_size = max(int(os.environ.get('NPROC_PER_NODE') or 0) or visible_device_count(), 1)
        return self._visible_world_size

    @property
    def is_megatron(self) -> bool:
        """Whether the model is built through the Megatron stack.

        ``'unsloth'`` rides the transformers family: it swaps the construction class, not the
        strategy/parallel machinery, so every megatron-only guard keeps rejecting it.
        """
        if self.backend in (None, 'hf', 'unsloth'):
            return False
        if self.backend == 'megatron':
            return True
        raise ValueError(f"DistributedConfig.backend must be one of {{'megatron', 'hf', 'unsloth'}}, got "
                         f'{self.backend!r}.')

    @property
    def parallel_axes(self) -> Dict[str, Any]:
        """The layout as DeviceMesh axes, read from the one place it is declared.

        ``parallel_spec`` when it is given, else the per-axis size fields; only widths above 1 are
        listed, plus ``sequence_parallel`` when it is on. The data-parallel width is not among them:
        it is whatever ranks the other axes leave.
        """
        from twinkle import DeviceMesh

        if self.parallel_spec:
            axes = DeviceMesh.parse_spec(self.parallel_spec)
            # The explicit sequence_parallel flag must still take effect with a parallel_spec (parse_spec only
            # sees 'sp' inside the spec string), so merge the flag here or MoE+TP rejects the layout.
            if self.sequence_parallel:
                axes['sequence_parallel'] = True
            return axes
        axes: Dict[str, Any] = {}
        for field_name, axis in _AXIS_SIZE_FIELDS:
            size = getattr(self, field_name)
            if size is not None and size > 1:
                axes[axis] = size
        if self.sequence_parallel:
            axes['sequence_parallel'] = True
        return axes

    @property
    def layout_spec(self) -> str:
        """The layout as one DeviceMesh spec: ``parallel_spec``, else the size fields spelled out
        (``tp2pp2``) plus the data-parallel width the card count leaves (``dp2``) when it is known.
        With nothing else declared every card is one replica (``dpN``)."""
        if self.parallel_spec:
            return self.parallel_spec
        axes = self.parallel_axes
        parts = [_AXIS_NAMES[axis] + str(axes[axis]) for axis in _AXIS_NAMES if axis in axes]
        # EP/ETP shard experts inside the TP/DP grid and VPP subdivides PP stages: only TP/PP/CP
        # take ranks away from data parallelism.
        occupied = 1
        for axis in ('tp_size', 'pp_size', 'cp_size'):
            occupied *= int(axes.get(axis, 1))
        dp_size = (self.world_size or 0) // occupied
        if dp_size > 1:
            parts.append(f'dp{dp_size}')
        if axes.get('sequence_parallel'):
            parts.append('sp')
        return ''.join(parts) or f'dp{self.world_size or 1}'

    @property
    def replica_spec(self) -> str:
        """``parallel_spec`` when it is given, else ``dpN``: one data-parallel replica per card. The
        layout a role that shares the trainer's cards takes when it names no layout of its own."""
        return self.parallel_spec or f'dp{self.world_size or 1}'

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
