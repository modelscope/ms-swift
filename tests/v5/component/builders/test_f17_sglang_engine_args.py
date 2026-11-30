# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row 15-D-2 / R-2 / 15-F-4 (ms-swift twin): build_engine_args judges against the public probe.

Kills: 15-D-2 -- the config kept a private try/except probe and dropped user-changed unknown keys.
Reverse: drop the default-value condition and the user-changed-key survival assertion goes red.
Oracle: RolloutConfig dataclass defaults, read off the dataclass itself.
"""
import dataclasses


def _patch_probe(monkeypatch, names):
    import twinkle.sampler.sglang_sampler as pkg
    monkeypatch.setattr(pkg, 'sglang_engine_arg_names', lambda: names)


def test_default_valued_unknown_knobs_are_dropped_but_user_choices_survive(monkeypatch):
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import RolloutConfig
    _patch_probe(monkeypatch, {'mem_fraction_static', 'tp_size'})
    args = build_engine_args('sglang', None, RolloutConfig(sglang_ep_size=2))
    assert args['ep_size'] == 2                      # user-changed: kept for the sampler's fail-loud
    assert 'enable_ep_moe' not in args               # still at its dataclass default: dropped
    assert args['tensor_parallel_size'] == 1         # own param, renamed, never dropped


def test_accepted_knobs_pass_through(monkeypatch):
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import RolloutConfig
    _patch_probe(monkeypatch, {'mem_fraction_static', 'tp_size'})
    args = build_engine_args('sglang', None, RolloutConfig(sglang_mem_fraction_static=0.6))
    assert args['mem_fraction_static'] == 0.6


def test_none_probe_leaves_the_args_untouched(monkeypatch):
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import RolloutConfig
    _patch_probe(monkeypatch, None)
    args = build_engine_args('sglang', None, RolloutConfig())
    defaults = {field.name[len('sglang_'):]: field.default
                for field in dataclasses.fields(RolloutConfig) if field.name.startswith('sglang_')}
    # every non-None default survives when the probe cannot run (e.g. sglang absent)
    assert args['enable_ep_moe'] == defaults['enable_ep_moe']
    assert args['kv_cache_dtype'] == 'auto'
