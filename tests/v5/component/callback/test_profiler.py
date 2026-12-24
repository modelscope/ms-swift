# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
import sys
import torch
from twinkle.utils import torch_util
from unittest.mock import Mock

from swift.dev.callback import CallbackHandler, ProfilerCallback, build_callbacks
from swift.dev.config import TrainConfig


@pytest.fixture
def handler(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith('SWIFT_PROFILER_'):
            monkeypatch.delenv(name)
    monkeypatch.setenv('SWIFT_PROFILER_DEVICE', 'cpu')
    monkeypatch.setenv('SWIFT_PROFILER_START_STEP', '3')
    monkeypatch.setenv('SWIFT_PROFILER_WARMUP_STEPS', '1')
    callbacks = build_callbacks(TrainConfig(callbacks=['profiler']))
    assert isinstance(callbacks[0], ProfilerCallback)
    return CallbackHandler(callbacks[:1], output_dir=str(tmp_path))


def test_profile_optimizer_window(handler, tmp_path):
    # Resume after step 1. Warm up step 2 and capture both microbatches of step 3.
    try:
        for completed in range(1, 4):
            handler.state.global_step = completed
            handler.on_step_begin()
            for i in range(2):
                with torch.profiler.record_function(f'batch_{completed + 1}_{i}'):
                    torch.ones(2).sum()
            handler.on_optimizer_step()
            with torch.profiler.record_function(f'save_{completed + 1}'):
                handler.on_step_end()
    finally:
        handler.on_train_end()
    traces = list((tmp_path / 'profiling' / 'profile_step_3').rglob('*.pt.trace.json'))
    assert len(traces) == 1
    events = json.loads(traces[0].read_text(encoding='utf-8'))['traceEvents']
    names = {event['name'] for event in events}
    assert {name for name in names if name.startswith('batch_')} == {'batch_3_0', 'batch_3_1'}
    assert 'save_3' not in names


def test_resume_after_warmup_skips_window(handler, tmp_path):
    handler.state.global_step = 2
    handler.on_step_begin()
    handler.on_train_end()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('failure', ['start', 'step', 'training', 'early_stop'])
def test_cleanup_preserves_original_failure(handler, monkeypatch, failure):
    prof = Mock()
    monkeypatch.setattr(torch.profiler, 'profile', Mock(return_value=prof))
    handler.state.global_step = 1
    if failure != 'early_stop':
        prof.stop.side_effect = RuntimeError('cleanup failed')
    if failure in ('start', 'step'):
        getattr(prof, failure).side_effect = RuntimeError('original error')
        with pytest.raises(RuntimeError, match='original error'):
            handler.on_step_begin()
            handler.on_optimizer_step()
    else:
        handler.on_step_begin()
        handler.state.training_failed = failure == 'training'
    handler.on_train_end()
    prof.stop.assert_called_once()


@pytest.mark.parametrize('device', ['cuda', 'npu'])
def test_auto_profile_backend(tmp_path, monkeypatch, device):
    monkeypatch.setenv('SWIFT_PROFILER_DEVICE', 'auto')
    monkeypatch.setenv('SWIFT_PROFILER_START_STEP', '1')
    monkeypatch.setenv('SWIFT_PROFILER_WARMUP_STEPS', '0')
    monkeypatch.setenv('SWIFT_PROFILER_OUTPUT_DIR', str(tmp_path))
    monkeypatch.setenv('SWIFT_PROFILER_RANKS', '8')
    monkeypatch.setenv('RANK', '8')
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setenv('SWIFT_PROFILER_NPU_ASYNC_MODE', 'true')
    monkeypatch.setenv('SWIFT_PROFILER_NPU_ANALYSE_FLAG', 'false')
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: False)
    monkeypatch.setattr(torch_util, 'is_npu_available', lambda: device == 'npu')
    monkeypatch.setattr(torch_util, 'is_gpu_available', lambda: device == 'cuda')
    api = Mock()
    monkeypatch.setitem(sys.modules, 'torch_npu', Mock(profiler=api) if device == 'npu' else None)
    if device == 'cuda':
        monkeypatch.setattr(torch, 'profiler', api)
    callback = ProfilerCallback()
    h = CallbackHandler([callback])
    try:
        h.on_step_begin()
        h.on_optimizer_step()
    finally:
        h.on_train_end()
    assert callback.trace_dir.parent == tmp_path / 'profile_step_1' / 'rank_8'
    options = {'async_mode': True, 'analyse_flag': False} if device == 'npu' else {}
    api.tensorboard_trace_handler.assert_called_once_with(str(callback.trace_dir), **options)
    assert api.profile.call_args.kwargs['activities'] == [
        api.ProfilerActivity.CPU, getattr(api.ProfilerActivity, device.upper())
    ]


def test_invalid_window_fails_before_profiling(monkeypatch):
    monkeypatch.setenv('SWIFT_PROFILER_WARMUP_STEPS', '1.5')
    with pytest.raises(ValueError, match='SWIFT_PROFILER_WARMUP_STEPS.*1[.]5'):
        build_callbacks(TrainConfig(callbacks=['profiler']))
