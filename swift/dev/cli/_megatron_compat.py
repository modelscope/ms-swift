# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations
import os
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from swift.dev.config import DistributedConfig, ModelConfig, TrainConfig, TunerConfig


def peek_backend(argv: Sequence[str]) -> Optional[str]:
    """Read ``--backend`` straight from raw argv, before the Configs are parsed.

    The backend selects which legacy-flag contract applies (Megatron and Transformers expose
    different knobs), so it has to be known before ``reject_legacy_only_flags`` runs.
    """
    from swift.dev.cli.parser import _scan_flag

    for index, token in enumerate(argv):
        if not token.startswith('--'):
            continue
        option, value, _, _ = _scan_flag(argv, index)
        if option.replace('-', '_') != 'backend':
            continue
        return value
    return None


def is_megatron_argv(argv: Sequence[str]) -> bool:
    """Whether raw argv selects the Megatron backend via ``--backend megatron``."""
    return peek_backend(argv) == 'megatron'


def enter_megatron_backend(distributed_config: 'DistributedConfig') -> None:
    """Pin the runtime prerequisites every Megatron run needs, regardless of the command."""
    os.environ.setdefault('CUDA_DEVICE_MAX_CONNECTIONS', '1')
    distributed_config.backend = 'megatron'
    # WORLD_SIZE is set by the torchrun launcher. Since megatron defaults to ray there is usually no
    # torchrun child, so fall back to NPROC_PER_NODE (the launcher knob every megatron example uses)
    # and then to the visible device count, exactly as process_configs does for the ray DeviceGroup.
    # Defaulting straight to 1 pinned nproc_per_node=1: the tp*pp*cp divisibility check then refused
    # every multi-rank megatron launch, and because the field was no longer None the later ray
    # derivation in process_configs could not correct it either.
    from swift.dev.builder.model import _visible_device_count

    distributed_config.nproc_per_node = (distributed_config.nproc_per_node
                                         or int(os.environ.get('WORLD_SIZE') or 0)
                                         or int(os.environ.get('NPROC_PER_NODE') or 0)
                                         or _visible_device_count() or 1)


def _fix_mtp(model_config: 'ModelConfig') -> None:
    if model_config.mtp_num_layers is None:
        model_config.mtp_loss_scaling_factor = None


def _derive_megatron_ga(train_config: 'TrainConfig', distributed_config: 'DistributedConfig', world_size: int) -> None:
    """Run the shared GA derivation against the launcher's effective world size.

    ``_derive_gradient_accumulation_steps`` reads WORLD_SIZE first and falls back to nproc_per_node,
    but the fallback would under-count a multi-node run where nproc is per-node -- so the launcher
    value is handed in explicitly. nproc_per_node is swapped only for the call and restored after,
    keeping its per-node semantics intact.
    """
    if train_config.global_batch_size is None:
        return
    from swift.dev.config.process import _derive_gradient_accumulation_steps

    original_nproc = distributed_config.nproc_per_node
    distributed_config.nproc_per_node = world_size
    try:
        _derive_gradient_accumulation_steps(train_config, distributed_config, True)
    finally:
        distributed_config.nproc_per_node = original_nproc


def _select_megatron_tuner(tuner: 'TunerConfig') -> Optional['TunerConfig']:
    # Select the tuner for the Megatron backend. The shared base default ('lora') is honoured as-is:
    # an argv with no --tuner trains LoRA under BOTH backends. The old flip-to-full here reproduced
    # legacy MegatronArguments' own default, which silently disagreed with the transformers backend
    # on the same argv; that legacy parity is deliberately dropped -- pass --tuner full explicitly.
    # trainable_tokens and friends are refused: mcore cannot consume those adapters.
    if tuner.tuner == 'full':
        # Keep explicit freeze_* knobs for the full-param tower freeze (same rule as select_tuner);
        # a default full config still folds to None.
        if {"freeze_llm", "freeze_vit", "freeze_aligner"} & set(getattr(tuner, "_explicit_fields", ()) or ()):
            return tuner
        return None
    if tuner.tuner == 'lora':
        return tuner
    raise NotImplementedError(f'dev Megatron training supports tuner in {{full, lora}}, got {tuner.tuner!r}.')


def configure_megatron(model_config: 'ModelConfig', train_config: 'TrainConfig',
                       distributed_config: 'DistributedConfig',
                       tuner_config: 'TunerConfig') -> Optional['TunerConfig']:
    """Apply the Megatron training shim in place; return the selected tuner (None for full-param)."""
    enter_megatron_backend(distributed_config)
    # Same fallback order as _derive_gradient_accumulation_steps: WORLD_SIZE (torchrun child) first,
    # else nproc_per_node (python-direct driver spawns those workers itself). Reading WORLD_SIZE alone
    # derived GA for world_size=1 here, the later re-derive in process_configs saw nproc_per_node,
    # and the two disagreed -> a spurious "conflicts with global_batch_size" hard error.
    world_size = int(os.environ.get('WORLD_SIZE') or distributed_config.nproc_per_node or 1)
    _fix_mtp(model_config)
    if train_config.weight_decay_incr_style == 'constant':
        train_config.start_weight_decay = None
        train_config.end_weight_decay = None
    _derive_megatron_ga(train_config, distributed_config, world_size)
    return _select_megatron_tuner(tuner_config)
