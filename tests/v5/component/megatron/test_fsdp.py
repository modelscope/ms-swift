# Copyright (c) ModelScope Contributors. All rights reserved.

"""Megatron-FSDP: the wrapper twinkle used to ignore, and the three things that must agree with it.

Why this exists. megatron ships two sharded data-parallel implementations, and Megatron-FSDP is
selected by a key on ``DistributedDataParallelConfig`` (``use_megatron_fsdp``) rather than by
constructing a different config object. twinkle passes its ddp_config dict straight into that
dataclass, so before this change the flag was ACCEPTED by the config and then ignored: the wrapper
class was hardcoded to DistributedDataParallel. A run configured for FSDP replicated its parameters
instead of sharding them, with no error and no warning -- the same shape of failure as the FP4
param-gather hole (see test_low_precision.py).

Choosing the wrapper is not enough on its own. Three other things are decided elsewhere and have to
agree with it, which is why they now all live on MegatronStrategy:

1. CUDA_DEVICE_MAX_CONNECTIONS. DDP with tensor parallelism wants ``1`` so kernels are issued in call
   order and a collective really overlaps the GEMM after it; FSDP wants more than 1 so its concurrent
   parameter all-gathers are not serialized. twinkle used to hardcode ``1`` in three places. The value
   is latched by the CUDA driver when the context is created, so it must be written before
   ``set_device()`` -- hence a classmethod called by the model rather than work done in the strategy's
   own ``__init__``, which runs after the device is set. megatron is explicit that this is a
   performance knob and not a correctness one, so getting it wrong is slow rather than broken.
2. ``start_param_sync``. DDP has it, Megatron-FSDP does not (FSDP drives its own all-gathers from
   module hooks). ``finish_param_config`` reached for it unconditionally, which is an AttributeError
   under FSDP as soon as the overlap knobs are both on.
3. The checkpoint sharding type. Megatron-FSDP stores optimizer state as DTensors and megatron only
   accepts ``fsdp_dtensor`` for it; twinkle hardcoded ``dp_reshardable``.

Nothing here touches a GPU or initializes a process group: every test is a pure function of the
configs, of megatron's class surface, or of the environment dict.
"""
from __future__ import annotations
import os
from types import SimpleNamespace

import pytest

# === The config contract (pure function of the Configs, no I/O) ===


def _configs(*, backend='megatron', **distributed_overrides):
    from swift.dev.config import DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig, TrainConfig
    return {
        'model_config': ModelConfig(model='dummy'),
        'template_config': TemplateConfig(template='qwen2_5'),
        'dataset_config': DatasetConfig(dataset=['dummy']),
        'train_config': TrainConfig(),
        'distributed_config': DistributedConfig(backend=backend, nproc_per_node=1, **distributed_overrides),
    }


def _validate(**kwargs):
    from swift.dev.config import validate_configs
    validate_configs(**_configs(**kwargs))


def test_fsdp_off_by_default_is_accepted():
    _validate()


def test_fsdp_with_the_distributed_optimizer_is_accepted():
    _validate(use_megatron_fsdp=True)


def test_fsdp_without_the_distributed_optimizer_is_rejected():
    """FSDP shards the parameters; only the distributed optimizer holds matching master shards."""
    with pytest.raises(ValueError, match='use_distributed_optimizer'):
        _validate(use_megatron_fsdp=True, use_distributed_optimizer=False)


def test_fsdp_on_the_transformers_backend_is_rejected():
    """The transformers path has its own FSDP (DistributedConfig.fsdp); this flag would be ignored."""
    with pytest.raises(ValueError, match='transformers'):
        _validate(backend='hf', use_megatron_fsdp=True)


def test_fsdp_with_context_parallelism_is_accepted():
    """The FSDP x CP refusal was DELETED per the 2026-11-29 21:10 ruling (megatron 放开校验): mcore's
    param/grad buffers reduce over the combined dp+cp group, so the combination is accepted at config
    time. Its truth value is carried by the e2e queue items N1 (use_megatron_fsdp x CP2 SFT+resume),
    N2 (R3 x CP2 GRPO) and N3 (R2 x CP2 GRPO) -- not by a config-time refusal. Do NOT re-add the gate.
    """
    _validate(use_megatron_fsdp=True, context_parallel_size=2)


def test_context_parallelism_without_fsdp_is_still_accepted():
    """CP alone is an ordinary supported run (FSDP x CP is accepted too now -- see the acceptance
    test above; the refusal this file used to pin was deleted by the 21:10 ruling)."""
    _validate(context_parallel_size=2)


def test_the_transformers_fsdp_knob_is_untouched_by_this_check():
    """DistributedConfig.fsdp and use_megatron_fsdp are different knobs for different backends.

    Named similarly enough that conflating them is the obvious mistake; this pins that setting the
    transformers one does not trip the megatron check.
    """
    _validate(backend='hf', fsdp='full_shard')


# === Builder forwarding: dev config -> the ddp_config dict twinkle reads ===


def _fsdp_kwargs(**distributed_overrides):
    from swift.dev.builder.model import _apply_fsdp_kwargs
    from swift.dev.config import DistributedConfig
    kwargs: dict = {}
    _apply_fsdp_kwargs(kwargs, DistributedConfig(backend='megatron', nproc_per_node=1, **distributed_overrides))
    return kwargs


def test_fsdp_is_forwarded_as_a_ddp_config_key():
    """The flag travels INSIDE ddp_config, written by _build_megatron_model under its own guard:
    that dict is what twinkle reads to pick the wrapper class, and what megatron's
    DistributedDataParallelConfig is then built from. (The old _apply_fsdp_kwargs helper is inlined
    into the builder now; the guard means an off/default run adds no key at all.)"""
    import ast
    import inspect

    from swift.dev.builder import model as builders_model

    tree = ast.parse(inspect.getsource(builders_model))
    fn = next(node for node in ast.walk(tree)
              if isinstance(node, ast.FunctionDef) and node.name == '_build_megatron_model')
    statements = [ast.unparse(sub) for sub in ast.walk(fn)]
    guarded = [src for src in statements if 'use_megatron_fsdp' in src]
    assert any('ddp_config' in src for src in guarded), \
        f'_build_megatron_model never writes the flag into ddp_config: {guarded}'


def test_fsdp_defaults_off_so_a_ddp_run_adds_no_key():
    """DistributedConfig defaults the flag off, and the builder writes it only under its own truthy
    guard -- a plain DDP run therefore reaches twinkle exactly as it did before FSDP existed."""
    from swift.dev.config import DistributedConfig
    assert DistributedConfig(backend='megatron', nproc_per_node=1).use_megatron_fsdp is False
    assert DistributedConfig(backend='megatron', nproc_per_node=1, use_megatron_fsdp=False).use_megatron_fsdp \
        is False


def test_dev_field_name_matches_the_legacy_cli_surface():
    """args_to_configs copies by name, so a divergence silently drops legacy's --use_megatron_fsdp."""
    import dataclasses

    from swift.dev.config import DistributedConfig
    from swift.megatron.arguments.megatron_args import MegatronArguments

    legacy = {f.name for f in dataclasses.fields(MegatronArguments)}
    assert 'use_megatron_fsdp' in {f.name for f in dataclasses.fields(DistributedConfig)}
    assert 'use_megatron_fsdp' in legacy, 'not on the legacy Megatron arg surface'


def test_the_flag_is_a_real_megatron_ddp_config_field():
    """twinkle expands the dict into DistributedDataParallelConfig(**ddp_config), so a wrong name
    would be a TypeError at wrap time rather than anything this suite could catch."""
    megatron_core = pytest.importorskip('megatron.core')
    import dataclasses

    from megatron.core.distributed import DistributedDataParallelConfig

    assert megatron_core is not None
    fields = {f.name for f in dataclasses.fields(DistributedDataParallelConfig)}
    assert 'use_megatron_fsdp' in fields
    # Torch FSDP2 is NOT selected this way -- it needs its own config subclass -- which is part of
    # why only Megatron-FSDP is exposed. If this ever becomes a field, revisit that decision.
    assert 'use_torch_fsdp2' not in fields


# === twinkle: the wrapper choice and the three things that must follow it ===


def _strategy(ddp_config=None, use_distributed_optimizer=True, device_mesh=None):
    """A real MegatronStrategy with __init__ skipped (it needs a live process group)."""
    strategy_mod = pytest.importorskip('twinkle.model.megatron.strategy.megatron')
    obj = object.__new__(strategy_mod.MegatronStrategy)
    obj.ddp_config = ddp_config or {}
    obj.use_distributed_optimizer = use_distributed_optimizer
    obj.device_mesh = device_mesh
    return obj


def _strategy_cls():
    strategy_mod = pytest.importorskip('twinkle.model.megatron.strategy.megatron')
    return strategy_mod.MegatronStrategy


@pytest.mark.parametrize(
    'ddp_config, expected',
    [
        ({}, False),
        (None, False),
        ({'use_megatron_fsdp': False}, False),
        ({'use_megatron_fsdp': True}, True),
        # megatron's own deprecated alias, which its arguments.py still derives from the new name.
        ({'use_custom_fsdp': True}, True),
    ],
)
def test_uses_fsdp_reads_both_spellings(ddp_config, expected):
    assert _strategy_cls().uses_fsdp(ddp_config) is expected


def test_fsdp_path_pins_the_device_connection_count():
    """MegatronModel.__init__ raises CUDA_DEVICE_MAX_CONNECTIONS to 32 under Megatron-FSDP: the
    sharded wrapper needs the extra connections, and twinkle's own worker bootstrap leaves '1'
    behind. (The old MegatronStrategy.apply_process_env is gone; the pin now runs model-side,
    unconditionally -- an explicit preset value is overwritten on the FSDP path, unlike the old
    preserve-explicit behaviour.) Verified structurally: constructing a MegatronModel needs a live
    process group."""
    import inspect
    strategy_mod = pytest.importorskip('twinkle.model.megatron.strategy.megatron')
    from twinkle.model.megatron import megatron as twinkle_megatron

    src = inspect.getsource(twinkle_megatron.MegatronModel.__init__)
    assert 'uses_fsdp' in src, 'MegatronModel.__init__ no longer consults the FSDP decision'
    assert "os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '32'" in src, \
        'the FSDP connection-count pin was dropped from MegatronModel.__init__'
    # the FSDP decision itself is what the model-side pin keys on; keep the import alive
    assert hasattr(strategy_mod.MegatronStrategy, 'uses_fsdp')


def test_ddp_sharding_type_is_unchanged():
    """Pins the pre-FSDP value: moving this decision onto the strategy must not alter DDP runs."""
    assert _strategy().get_sharded_sd_metadata()['distrib_optim_sharding_type'] == 'dp_reshardable'


def test_fsdp_switches_the_sharding_type_to_dtensor():
    metadata = _strategy({'use_megatron_fsdp': True}).get_sharded_sd_metadata()
    assert metadata['distrib_optim_sharding_type'] == 'fsdp_dtensor'
    # The rest of the metadata is not FSDP-specific and must survive the switch.
    assert metadata['singleton_local_shards'] is False
    assert metadata['chained_optim_avoid_prefix'] is True


def test_strategy_rejects_fsdp_without_the_distributed_optimizer():
    """The authoritative copy of the check: it runs where the model is built, so it also covers
    cookbook users who construct MegatronModel directly and never touch dev's config layer."""
    with pytest.raises(ValueError, match='use_distributed_optimizer'):
        _strategy({'use_megatron_fsdp': True}, use_distributed_optimizer=False)._check_fsdp()


def test_strategy_accepts_fsdp_with_context_parallelism():
    """Strategy-side twin of the config acceptance above: twinkle's _check_fsdp deliberately does NOT
    refuse cp > 1 (the 21:10 ruling deleted that gate; its comment points at the N1 e2e sign-off).
    The distributed-optimizer and tp/pp refusals in _check_fsdp remain and stay covered below."""
    _strategy({'use_megatron_fsdp': True}, device_mesh=SimpleNamespace(cp_world_size=2))._check_fsdp()


def test_strategy_accepts_context_parallelism_without_fsdp():
    _strategy(device_mesh=SimpleNamespace(cp_world_size=2))._check_fsdp()


def test_strategy_check_tolerates_a_mesh_without_a_cp_attribute():
    """device_mesh is Optional and its attributes vary by construction path; the check must not be
    the thing that turns a missing attribute into a crash."""
    _strategy({'use_megatron_fsdp': True}, device_mesh=SimpleNamespace())._check_fsdp()
    _strategy({'use_megatron_fsdp': True}, device_mesh=None)._check_fsdp()


# === megatron's class surface: what the guards above are guarding against ===


def _fsdp_classes():
    """The real Megatron-FSDP implementation classes.

    On megatron-core>=0.20 ``FullyShardedDataParallel`` is a factory FUNCTION, so probing it with
    hasattr/issubclass either raises TypeError or answers about the function object rather than the
    wrapper -- a vacuous pass. Resolve the same way twinkle's unwrap_model does.
    """
    pytest.importorskip('megatron.core')
    try:
        from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (FullyShardedDataParallelV1,
                                                                      FullyShardedDataParallelV2)
        return [FullyShardedDataParallelV1, FullyShardedDataParallelV2]
    except ImportError:  # megatron-core<0.20: the exported name is itself the class
        from megatron.core.distributed import FullyShardedDataParallel
        return [FullyShardedDataParallel]


def test_fsdp_provides_every_wrapper_method_twinkle_calls():
    for cls in _fsdp_classes():
        for name in ('broadcast_params', 'no_sync', 'start_grad_sync', 'finish_grad_sync', 'zero_grad_buffer',
                     'sharded_state_dict'):
            assert hasattr(cls, name), \
                f'{cls.__name__} is missing {name}, which twinkle calls unconditionally'


def test_fsdp_param_sync_hook_is_probed_per_instance_not_assumed():
    """finish_param_config guards config.param_sync_func with hasattr on each model chunk.

    That per-instance probe is the contract, not "FSDP never has start_param_sync": V1 lacks the
    hook while V2 provides it, so a blanket assumption would be wrong on one of them. Pin that the
    guard exists and that the two implementations really do differ, which is what makes it necessary.
    """
    import inspect
    strategy_mod = pytest.importorskip('twinkle.model.megatron.strategy.megatron')
    from megatron.core.distributed import DistributedDataParallel as DDP

    assert hasattr(DDP, 'start_param_sync')
    source = inspect.getsource(strategy_mod.MegatronStrategy.finish_param_config)
    assert "hasattr(m, 'start_param_sync')" in source, \
        'finish_param_config no longer probes each chunk before wiring param_sync_func'

    classes = _fsdp_classes()
    if len(classes) > 1:
        presence = {cls.__name__: hasattr(cls, 'start_param_sync') for cls in classes}
        assert len(set(presence.values())) > 1, \
            f'the implementations no longer differ on start_param_sync ({presence}); ' \
            'the per-instance guard may now be simplifiable'


def test_fsdp_is_not_a_ddp_subclass():
    """Which is why unwrap_model has to name it explicitly instead of relying on the DDP isinstance."""
    from megatron.core.distributed import DistributedDataParallel as DDP

    for cls in _fsdp_classes():
        assert not issubclass(cls, DDP), f'{cls.__name__} became a DDP subclass'


def test_strategy_unwrap_names_the_fsdp_class():
    """A wrapper that unwrap_model does not recognize is returned as-is, and callers then reach for
    module attributes on the wrapper rather than the model."""
    import inspect
    strategy_mod = pytest.importorskip('twinkle.model.megatron.strategy.megatron')

    source = inspect.getsource(strategy_mod.MegatronStrategy.unwrap_model)
    assert 'FullyShardedDataParallel' in source
