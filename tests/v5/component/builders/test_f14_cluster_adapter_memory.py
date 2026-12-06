# Copyright (c) ModelScope Contributors. All rights reserved.
"""``build_cluster_adapter`` forwards the rollout engine's card fraction through twinkle's real
``engine_memory_fraction``: vLLM's ``vllm_gpu_memory_utilization`` or SGLang's
``sglang_mem_fraction_static`` -- not a hardcoded value or the wrong engine's field.
ClusterAdapter is monkeypatched to a recorder so the forwarded kwarg is observable. CPU-only L1.
"""
from types import SimpleNamespace

import pytest

from swift.dev.config import RolloutConfig


def _resource_plan():
    return SimpleNamespace(trainer=SimpleNamespace(ranks=[0, 1]), flex_ranks=[2],
                           sampler=SimpleNamespace(gpus_per_worker=1))


def _checkpoint_manager():
    return SimpleNamespace(warm=lambda *a: None, prepare_for_lending=lambda *a: None,
                           restore_after_lending=lambda *a: None)


@pytest.fixture
def recorded_kwargs(monkeypatch):
    import twinkle_agentic.async_rl as arl
    captured = {}

    class _Recorder:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(arl, 'ClusterAdapter', _Recorder)
    return captured


def _build(rollout_config):
    from swift.dev.builder.streaming import build_cluster_adapter
    return build_cluster_adapter(
        _resource_plan(), rollout_config, model=object(), sampler=object(),
        checkpoint_manager=_checkpoint_manager())


def test_r8_vllm_fraction_forwarded(recorded_kwargs):
    _build(RolloutConfig(rollout_sampler='vllm', vllm_gpu_memory_utilization=0.35))
    assert recorded_kwargs['engine_memory_fraction'] == 0.35


def test_r8_sglang_fraction_forwarded(recorded_kwargs):
    _build(RolloutConfig(rollout_sampler='sglang', sglang_mem_fraction_static=0.6))
    assert recorded_kwargs['engine_memory_fraction'] == 0.6


def test_r8_reverse_each_engine_reads_only_its_own_field(recorded_kwargs):
    """Discriminant: vLLM ignores the sglang field and vice versa (a hardcoded or cross-wired
    mapping would forward the wrong number)."""
    _build(RolloutConfig(rollout_sampler='vllm', vllm_gpu_memory_utilization=0.35, sglang_mem_fraction_static=0.6))
    assert recorded_kwargs['engine_memory_fraction'] == 0.35  # not 0.6
    _build(RolloutConfig(rollout_sampler='sglang', vllm_gpu_memory_utilization=0.35, sglang_mem_fraction_static=0.6))
    assert recorded_kwargs['engine_memory_fraction'] == 0.6  # not 0.35
