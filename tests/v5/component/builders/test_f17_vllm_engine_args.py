# Copyright (c) ModelScope Contributors. All rights reserved.
"""build_engine_args judges unknown vllm knobs against the public probe: default-valued unknown
keys are dropped while user-changed values survive; oracle is the RolloutConfig dataclass defaults.
"""
import dataclasses


def _patch_probe(monkeypatch, names):
    import twinkle.sampler.vllm_sampler as pkg
    monkeypatch.setattr(pkg, 'vllm_engine_arg_names', lambda: names)


def test_default_valued_unknown_knobs_are_dropped_but_user_choices_survive(monkeypatch):
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import RolloutConfig
    _patch_probe(monkeypatch, {'gpu_memory_utilization', 'tensor_parallel_size'})
    args = build_engine_args('vllm', None, RolloutConfig(vllm_enforce_eager=True))
    assert args['enforce_eager'] is True  # user-changed: kept for the sampler's fail-loud
    assert 'disable_cascade_attn' not in args  # still at its dataclass default: dropped
    assert args['tensor_parallel_size'] == 1  # accepted knob, never dropped


def test_accepted_knobs_pass_through(monkeypatch):
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import RolloutConfig
    _patch_probe(monkeypatch, {'gpu_memory_utilization'})
    args = build_engine_args('vllm', None, RolloutConfig(vllm_gpu_memory_utilization=0.6))
    assert args['gpu_memory_utilization'] == 0.6


def test_none_probe_leaves_the_args_untouched(monkeypatch):
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import RolloutConfig
    _patch_probe(monkeypatch, None)
    args = build_engine_args('vllm', None, RolloutConfig())
    defaults = {
        field.name[len('vllm_'):]: field.default
        for field in dataclasses.fields(RolloutConfig) if field.name.startswith('vllm_')
    }
    # every non-None default survives when the probe cannot run (e.g. vllm absent)
    assert args['disable_cascade_attn'] is False
    assert args['gpu_memory_utilization'] == defaults['gpu_memory_utilization']
