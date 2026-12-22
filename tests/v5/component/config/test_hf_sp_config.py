# Copyright (c) ModelScope Contributors. All rights reserved.
"""Ulysses sequence parallelism (TemplateConfig.sequence_parallel_size) on the HF backend.

validate_configs must reject every combination where the mesh would be meaningless or the
twinkle SP strategy would crash at first forward -- an accepted-but-unwired sp>1 silently
trains with SP=1. The guard matrix needs no process group; the accepted case and the mesh math
need world_size>=2 and run under torchrun with a gloo (CPU) group via the hf_sp_mesh runner.
"""

from __future__ import annotations

import json
import os
import pytest
import sys

from ..._runners import Runners

# Port bases are pid-seeded so two concurrent invocations of this file cannot join each
# other's rendezvous (kept below the ephemeral range).
_PORT_BASE = 20000 + (os.getpid() % 500) * 20


def _master_port(offset: int) -> int:
    return _PORT_BASE + offset


def _run_torchrun(cmd, *, timeout=1800):
    """(stdout, stderr) from a bounded torchrun launch -- see ``Runners.launch`` for why it is bounded."""
    proc = Runners.launch(cmd, timeout=timeout)
    return proc.stdout, proc.stderr


def _configs(*, rl_type=None, **overrides):
    """HF-backend config dict for validate_configs; overrides key on 'field=value' via setattrs."""
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)

    configs = {
        'model_config': ModelConfig(model='dummy'),
        'template_config': TemplateConfig(template='qwen2_5'),
        'dataset_config': DatasetConfig(dataset=['dummy']),
        'train_config': TrainConfig(),
        'distributed_config': DistributedConfig(mode='local'),
        'checkpoint_config': CheckpointConfig(),
    }
    if rl_type is not None:
        from swift.dev.config import RewardConfig, RLConfig

        configs['rl_config'] = RLConfig(rl_type=rl_type)
        # The ppo/grpo reward-channel guard runs before the SP checks; a dummy channel keeps these
        # cases testing the SP surface (the guard itself has its own tests in test_s2_validate).
        configs['reward_config'] = RewardConfig(orm=['dummy'])
    for dotted, value in overrides.items():
        holder_name, _, attr = dotted.partition('.')
        setattr(configs[holder_name], attr, value)
    return configs


def _validate(**overrides):
    from swift.dev.config import validate_configs

    validate_configs(**_configs(**overrides))


def test_sp_off_by_default_is_accepted():
    """sp=1 must pass with no process group at all -- the guard returns before touching dist."""
    _validate()


def test_sp_on_megatron_backend_is_rejected():
    """Megatron SP is DistributedConfig.sequence_parallel (TP-SP), a different feature."""
    with pytest.raises(ValueError, match='only applies to the transformers backend'):
        _validate(
            **{
                'template_config.sequence_parallel_size': 2,
                'distributed_config.backend': 'megatron',
                'distributed_config.parallel_spec': 'dp2',
            })


@pytest.mark.parametrize('rl_type', ['kto'])
def test_sp_with_unwired_rl_type_is_rejected(rl_type):
    """Reject RL recipes that do not wire the policy Ulysses mesh."""
    with pytest.raises(ValueError, match='does not support sequence_parallel_size'):
        _validate(
            rl_type=rl_type,
            **{
                'template_config.sequence_parallel_size': 2,
                'distributed_config.parallel_spec': 'dp2',
            },
        )


def test_sp_with_ppo_is_accepted_because_the_critic_uses_its_own_mesh():
    """PPO accepts SP: the critic forwards the whole batch through its own mesh and per-sample
    values line up with the policy's by sample order; pinned as accepted."""
    _validate(
        rl_type='ppo',
        **{
            'template_config.sequence_parallel_size': 2,
            'distributed_config.parallel_spec': 'dp2',
        },
    )


@pytest.mark.parametrize('rl_type', ['dpo', 'grpo', 'rft'])
def test_sp_with_wired_rl_types_is_accepted(rl_type):
    """DPO, GRPO and RFT accept a policy Ulysses mesh with at least two ranks."""
    _validate(
        rl_type=rl_type,
        **{
            'template_config.sequence_parallel_size': 2,
            'distributed_config.parallel_spec': 'dp2',
        },
    )


def test_sp_in_ray_mode_is_rejected():
    """Ray passes a pure data-parallel mesh (_apply_ray_placement); SP would silently not apply."""
    with pytest.raises(NotImplementedError, match='mode="local"'):
        _validate(**{
            'template_config.sequence_parallel_size': 2,
            'distributed_config.mode': 'ray',
        })


def test_sft_sp_with_fsdp_is_accepted(monkeypatch):
    """Local SFT accepts FSDP+SP when the launcher provides enough ranks."""
    monkeypatch.setattr('twinkle.utils.Platform.get_world_size', staticmethod(lambda: 2))
    _validate(**{
        'template_config.sequence_parallel_size': 2,
        'distributed_config.fsdp': 'full_shard',
    })


def test_sft_sp_with_fsdp_requires_multiple_ranks(monkeypatch):
    monkeypatch.setattr('twinkle.utils.Platform.get_world_size', staticmethod(lambda: 1))
    with pytest.raises(ValueError, match='WORLD_SIZE>=2'):
        _validate(**{
            'template_config.sequence_parallel_size': 2,
            'distributed_config.fsdp': 'full_shard',
        })


@pytest.mark.parametrize('rl_type', ['dpo', 'grpo'])
def test_wired_rl_fsdp_sp_is_accepted(rl_type):
    _validate(
        rl_type=rl_type,
        **{
            'template_config.sequence_parallel_size': 2,
            'distributed_config.mode': 'ray',
            'distributed_config.parallel_spec': 'dp2',
            'distributed_config.fsdp': 'full_shard',
        })


def test_rft_fsdp_sp_is_accepted_because_they_are_two_mesh_dimensions():
    """FSDP and Ulysses compose as fsdp_size x ulysses_size (build_dp_mesh); rft builds that
    same mesh."""
    _validate(
        rl_type='rft',
        **{
            'template_config.sequence_parallel_size': 2,
            'distributed_config.mode': 'ray',
            'distributed_config.parallel_spec': 'dp2',
            'distributed_config.fsdp': 'full_shard',
        })


def test_sp_with_left_padding_is_rejected():
    """The SP collator's per-row position_ids assume right padding (legacy asserts at collate time)."""
    with pytest.raises(ValueError, match='padding_side'):
        _validate(**{
            'template_config.sequence_parallel_size': 2,
            'template_config.padding_side': 'left',
        })


def test_sp_padding_free_without_flash_attn_is_rejected():
    """twinkle's SP strategy rejects the variable-length layout without FA2/3 at first forward."""
    with pytest.raises(ValueError, match='flash attention'):
        _validate(
            **{
                'template_config.sequence_parallel_size': 2,
                'template_config.padding_free': True,
                'model_config.attn_impl': 'sdpa',
            })


def test_sp_padding_free_with_unset_attn_impl_is_rejected():
    """attn_impl=None lands on the default (non-flash) kernel, so it is rejected too."""
    with pytest.raises(ValueError, match='flash attention'):
        _validate(**{
            'template_config.sequence_parallel_size': 2,
            'template_config.padding_free': True,
        })


def test_sp_packing_inherits_the_flash_attn_requirement():
    """_check_packing forces padding_free=True before this guard runs, so packing+SP+sdpa must fail."""
    with pytest.raises(ValueError, match='flash attention'):
        _validate(**{
            'template_config.sequence_parallel_size': 2,
            'dataset_config.packing': True,
            'model_config.attn_impl': 'sdpa',
        })


def test_sp_attn_impl_resolution_matches_the_builder():
    """Validation judges the kernel the build runs: the shared resolver prefers attn_impl,
    falls back to the model_kwargs attn_implementation the build keeps, else None (default)."""
    from swift.dev.builder.model import resolve_effective_attn_impl
    from swift.dev.config import ModelConfig

    assert resolve_effective_attn_impl(ModelConfig(attn_impl='flash_attn')) == 'flash_attention_2'
    assert resolve_effective_attn_impl(ModelConfig(attn_impl='flash_attention_2')) == 'flash_attention_2'
    assert resolve_effective_attn_impl(
        ModelConfig(model_kwargs={'attn_implementation': 'flash_attention_2'})) == 'flash_attention_2'
    assert resolve_effective_attn_impl(ModelConfig()) is None
    # Precedence documents the builder's conflict guard: these two together fail at build time
    # (model_kwargs disagrees with the explicit kwarg), so 'sdpa' never silently loses here.
    assert resolve_effective_attn_impl(
        ModelConfig(attn_impl='sdpa', model_kwargs={'attn_implementation': 'flash_attention_2'})) == 'sdpa'


def test_sp_honors_model_kwargs_fa2():
    """FA2 via model_kwargs alone (attn_impl unset) must pass the padding_free guard: the build
    keeps that kwarg, so a truly unset attention stays the only rejected spelling here. The
    torchrun error proves the call proceeded past the attention gate."""
    with pytest.raises(ValueError, match='torchrun'):
        _validate(**{
            'template_config.sequence_parallel_size': 2,
            'template_config.padding_free': True,
            'model_config.model_kwargs': {'attn_implementation': 'flash_attention_2'},
        })


def test_sp_npu_nonpacked_honors_model_kwargs_fa2(monkeypatch):
    """On NPU the non-packed guard must judge the kernel the build runs, not the raw (unset)
    attn_impl: FA2 through model_kwargs alone passes the gate."""
    monkeypatch.setattr('swift.dev.config.validate._on_npu', lambda: True)
    with pytest.raises(ValueError, match='torchrun'):
        _validate(**{
            'template_config.sequence_parallel_size': 2,
            'model_config.model_kwargs': {'attn_implementation': 'flash_attention_2'},
        })


def test_sp_npu_nonpacked_offers_two_working_paths(monkeypatch):
    """The NPU non-packed guard names the TWO configurations that actually run -- FA2+SP, or
    SP=1 with the sdpa/eager config kept -- instead of suggesting packing (packing implies
    padding_free, rejected by the padding_free guard for the same kernel) or listing FA3/FA4
    (FA3 is CUDA-only in twinkle SP, FA4 is not wired for Ulysses)."""
    monkeypatch.setattr('swift.dev.config.validate._on_npu', lambda: True)
    with pytest.raises(ValueError, match='--attn_impl flash_attention_2'):
        _validate(**{'template_config.sequence_parallel_size': 2, 'model_config.attn_impl': 'sdpa'})
    with pytest.raises(ValueError, match='--sequence_parallel_size 1'):
        _validate(**{'template_config.sequence_parallel_size': 2, 'model_config.attn_impl': 'eager'})
    with pytest.raises(ValueError, match='packing is NOT an alternative'):
        _validate(**{'template_config.sequence_parallel_size': 2})
    # The guard is NPU-gated: on CUDA the attention gate must not reject (the torchrun error
    # proves the call proceeded past it) -- CUDA behavior stays unchanged.
    monkeypatch.setattr('swift.dev.config.validate._on_npu', lambda: False)
    with pytest.raises(ValueError, match='torchrun'):
        _validate(**{'template_config.sequence_parallel_size': 2, 'model_config.attn_impl': 'sdpa'})


def test_sp_without_torchrun_is_rejected():
    """Single process: no ranks to split a sequence across (WORLD_SIZE is unset here)."""
    with pytest.raises(ValueError, match='torchrun'):
        _validate(**{'template_config.sequence_parallel_size': 2})


def test_mesh_builder_returns_none_when_sp_is_off(monkeypatch):
    """sp=1 must reach TransformersModel with NO mesh -- the deliberate default-mesh local path."""
    from swift.dev.builder import build_dp_mesh
    from swift.dev.config import DistributedConfig

    assert build_dp_mesh(DistributedConfig(mode='local'), 1) is None
    # Ray mode now BUILDS the dp x ulysses mesh (the online-RL SP path reads it), with dp
    # spanning every trainer card and ulysses at the requested sp size. The cards come from
    # NPROC_PER_NODE (no launcher, no layout).
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    monkeypatch.setenv('NPROC_PER_NODE', '4')
    mesh = build_dp_mesh(DistributedConfig(mode='ray'), 2)
    assert mesh is not None and mesh.ulysses_size == 2


def test_mesh_builder_without_torchrun_raises():
    """Plain pytest process: WORLD_SIZE unset -> world=1 -> the world-size requirement fires."""
    from swift.dev.builder import build_dp_mesh
    from swift.dev.config import DistributedConfig

    with pytest.raises(ValueError, match='WORLD_SIZE>=2'):
        build_dp_mesh(DistributedConfig(mode='local'), 2)


@pytest.mark.slow
def test_hf_sp_mesh_and_validate_over_gloo(tmp_path):
    """2-proc gloo: sp=2 is ACCEPTED with all guards satisfied, and the mesh math holds.

    The one combination the matrix above cannot cover: passing the divisibility guard needs a real
    process group with world_size >= sp. gloo keeps it CPU-only. Asserts, per rank:
      - validate_configs accepts sp=world with padding_free + flash_attention_2;
      - the mesh reports ulysses_size=world and data_world_size=1 (world/ulysses);
      - sp=world+1 raises on divisibility.
    """
    runner = Runners.path('hf_sp_mesh')
    result_prefix = str(tmp_path / 'gloo')
    cmd = [
        sys.executable,
        '-m',
        'torch.distributed.run',
        '--nproc_per_node=2',
        f'--master_port={_master_port(10)}',
        runner,
        '--out',
        result_prefix,
    ]
    out, err = _run_torchrun(cmd)

    for rank in range(2):
        path = f'{result_prefix}.rank{rank}.json'
        if not os.path.exists(path):
            raise AssertionError(f'gloo runner produced no result for rank {rank}. stdout tail:\n{out[-2000:]}\n'
                                 f'stderr tail:\n{err[-3000:]}')
        with open(path) as f:
            r = json.load(f)
        assert r['world'] == 2
        assert r['validate_ok'], f'rank {rank}: sp=world with all guards satisfied must validate'
        assert r['ulysses_size'] == 2, f"rank {rank}: mesh ulysses_size={r['ulysses_size']}, not 2"
        assert r['data_world_size'] == 1, f"rank {rank}: data_world_size={r['data_world_size']}, not world/ulysses=1"
        assert r['divisibility_raised'], f'rank {rank}: sp=world+1 must raise on divisibility'
