# Copyright (c) ModelScope Contributors. All rights reserved.
"""A9 (#10947 IDE CI): prepare_training_model passes model_config to apply_tuner UNCONDITIONALLY.

The old ``rl_needs_model_config`` gate excluded the preference families (dpo/kto/cpo/orpo/simpo/rm),
so a local/ray seq_cls reward-model run could not resolve -- or bind -- its native head. The fix rides
model_config on every adapter path. Forward: an rm seq_cls LoRA config reaches apply_tuner with
model_config. Reverse: reinstall the old gate and the same rm config drops model_config (control
marker asserted), proving the gate is what the fix removed.
"""
import inspect
import pytest
import textwrap
from types import SimpleNamespace


class _StopAfterApplyTuner(Exception):
    pass


def _configs(model_config, rl_type):
    return SimpleNamespace(
        model=model_config,
        template=SimpleNamespace(task_type='seq_cls'),
        train=SimpleNamespace(),
        distributed=SimpleNamespace(mode='local'),
        tuner=SimpleNamespace(tuner='lora'),
        rl=SimpleNamespace(rl_type=rl_type, router_replay_mode='disabled'),
        quantize=None,
        megatron=None,
        moe=None)


def _drive(monkeypatch, configs, apply_tuner_fn):
    import swift.dev.builder as builder
    import swift.dev.builder.adapter as adapter_mod
    import swift.dev.recipe.preparation as prep
    monkeypatch.setattr(builder, 'build_model', lambda *a, **k: object())
    monkeypatch.setattr(prep, 'has_adapter', lambda tc: True)
    monkeypatch.setattr(prep, 'actor_storage_dtype', lambda *a: None)
    monkeypatch.setattr(adapter_mod, 'apply_tuner', apply_tuner_fn)
    with pytest.raises(_StopAfterApplyTuner):
        prep.prepare_training_model(
            configs, SimpleNamespace(task_type='seq_cls'), num_training_steps=1, configure_loss=lambda m: None)


def test_preparation_rides_model_config_for_preference_rm(monkeypatch):
    import swift.dev.recipe.preparation as prep
    model_config = object()  # identity oracle: the very ModelConfig object must reach apply_tuner
    captured = {}

    def spy(model, tuner_config, **kw):
        captured.update(kw)
        raise _StopAfterApplyTuner()

    _drive(monkeypatch, _configs(model_config, 'rm'), spy)
    assert captured.get('model_config') is model_config, (
        f'rm preference family must still receive model_config, got {captured}')
    assert captured.get('task_type') == 'seq_cls'


def test_a9_reverse_old_gate_drops_model_config_for_rm(monkeypatch):
    import swift.dev.recipe.preparation as prep
    src = inspect.getsource(prep.prepare_training_model)
    old_gate = ('    rl_needs_model_config = remote or configs.rl is None or configs.rl.rl_type not in '
                "('dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm')\n")
    buggy = src.replace('            model_config=model_config,\n',
                        "            **({'model_config': model_config} if rl_needs_model_config else {}),\n")
    buggy = buggy.replace('    if has_adapter(tuner_config):\n', old_gate + '    if has_adapter(tuner_config):\n')
    assert buggy != src, 'reverse control not installed: unconditional model_config absent from source'
    ns = dict(prep.__dict__)
    exec('from __future__ import annotations\n' + textwrap.dedent(buggy), ns)
    monkeypatch.setattr(prep, 'prepare_training_model', ns['prepare_training_model'])
    assert prep.prepare_training_model is ns['prepare_training_model'], 'reverse control not active'

    model_config = object()
    captured = {}

    def spy(model, tuner_config, **kw):
        captured.update(kw)
        raise _StopAfterApplyTuner()

    _drive(monkeypatch, _configs(model_config, 'rm'), spy)
    assert 'model_config' not in captured, (f'old gate must drop model_config for rm, got {captured}')
