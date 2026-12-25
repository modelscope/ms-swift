# Copyright (c) ModelScope Contributors. All rights reserved.
"""The sft progress surface: the swift-side counterpart of twinkle #443's test_sft
(finite training metrics only), mapped onto RsiProgressCallback."""
import math
from types import SimpleNamespace

from swift.dev.recipe.rsi.progress import PROGRESS_ENV, RsiProgressCallback, _finite_metrics


def test_finite_metrics_keep_numbers_and_drop_everything_else():
    logs = {'loss': 0.5, 'lr': 1e-4, 'nan': float('nan'), 'inf': float('inf'), 'text': 'x', 'flag': True}
    assert _finite_metrics(logs) == {'loss': 0.5, 'lr': 1e-4}


def test_callback_writes_optimizer_updates_and_filters_nonfinite(monkeypatch, tmp_path):
    path = tmp_path / 'progress.json'
    monkeypatch.setenv(PROGRESS_ENV, str(path))
    callback = RsiProgressCallback(args=None)
    state, control = SimpleNamespace(global_step=3), SimpleNamespace()
    callback.on_log(state, control, logs={'loss': float('nan'), 'grad_norm': 1.25, 'epoch': 2})
    payload = (tmp_path / 'progress.json').read_text()
    assert '"optimizer_updates": 3' in payload and '"grad_norm": 1.25' in payload
    assert 'loss' not in payload


def test_callback_without_the_env_var_is_a_no_op(monkeypatch, tmp_path):
    monkeypatch.delenv(PROGRESS_ENV, raising=False)
    callback = RsiProgressCallback(args=None)
    state, control = SimpleNamespace(global_step=1), SimpleNamespace()
    callback.on_log(state, control, logs={'loss': 0.5})
    assert not (tmp_path / 'progress.json').exists()
