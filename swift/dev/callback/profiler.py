# Copyright (c) ModelScope Contributors. All rights reserved.
"""Step-based profiling for v5 training recipes."""

import atexit
import json
import os
import socket
import time
import torch
from dataclasses import asdict, dataclass
from pathlib import Path
from twinkle.utils import torch_util

from swift.dev.callback.base import CallbackControl, CallbackState, TrainCallback
from swift.dev.utils import get_dist_setting
from swift.dev.utils.plugin import PluginRegistry


def _env(name, default):
    return os.environ.get(f'SWIFT_PROFILER_{name}', default)


def _int_env(name, default, minimum):
    value = _env(name, str(default))
    try:
        return int(value)
    except ValueError:
        raise ValueError(f'SWIFT_PROFILER_{name} must be an integer >= {minimum}; got {value!r}') from None


def _bool_env(name, default):
    value = str(_env(name, str(default))).lower()
    if value not in {'true', 'false', '1', '0'}:
        raise ValueError(f'SWIFT_PROFILER_{name} must be true/false or 1/0')
    return value in {'true', '1'}


@dataclass(frozen=True)
class ProfilerConfig:
    # One-based optimizer step: step 1000 begins with 999 completed updates.
    start_step: int = 1000
    active_steps: int = 1
    warmup_steps: int = 0
    device: str = 'auto'
    output_dir: str = ''
    ranks: str = 'all'
    record_shapes: bool = True
    profile_memory: bool = True
    with_stack: bool = False
    npu_level: str = 'Level1'
    npu_async_mode: bool = False
    npu_analyse_flag: bool = True

    def __post_init__(self):
        for name, value, minimum in (
            ('START_STEP', self.start_step, 1),
            ('ACTIVE_STEPS', self.active_steps, 1),
            ('WARMUP_STEPS', self.warmup_steps, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'SWIFT_PROFILER_{name} must be an integer >= {minimum}; got {value!r}')
        if self.warmup_steps >= self.start_step:
            raise ValueError(f'SWIFT_PROFILER_WARMUP_STEPS ({self.warmup_steps}) must be smaller than '
                             f'SWIFT_PROFILER_START_STEP ({self.start_step})')
        if self.device not in {'auto', 'cuda', 'npu', 'cpu'}:
            raise ValueError('device must be auto, cuda, npu or cpu')
        if self.npu_level not in {'Level0', 'Level1', 'Level2'}:
            raise ValueError('npu_level must be Level0, Level1 or Level2')
        if self.ranks != 'all':
            try:
                ranks = [int(rank.strip()) for rank in self.ranks.split(',')]
            except ValueError as exc:
                raise ValueError('ranks must be all or comma-separated nonnegative global ranks') from exc
            if not ranks or min(ranks) < 0:
                raise ValueError('ranks must be all or comma-separated nonnegative global ranks')

    @classmethod
    def from_env(cls):
        return cls(
            start_step=_int_env('START_STEP', cls.start_step, 1),
            active_steps=_int_env('ACTIVE_STEPS', cls.active_steps, 1),
            warmup_steps=_int_env('WARMUP_STEPS', cls.warmup_steps, 0),
            device=_env('DEVICE', cls.device).lower(),
            output_dir=_env('OUTPUT_DIR', cls.output_dir),
            ranks=_env('RANKS', cls.ranks).lower().strip(),
            record_shapes=_bool_env('RECORD_SHAPES', cls.record_shapes),
            profile_memory=_bool_env('PROFILE_MEMORY', cls.profile_memory),
            with_stack=_bool_env('WITH_STACK', cls.with_stack),
            npu_level=_env('NPU_LEVEL', cls.npu_level),
            npu_async_mode=_bool_env('NPU_ASYNC_MODE', cls.npu_async_mode),
            npu_analyse_flag=_bool_env('NPU_ANALYSE_FLAG', cls.npu_analyse_flag),
        )


def _resolve_device(device):
    if device == 'auto':
        if torch_util.is_npu_available():
            device = 'npu'
        elif torch_util.is_gpu_available():
            device = 'cuda'
        else:
            raise RuntimeError('No CUDA/NPU device found; use SWIFT_PROFILER_DEVICE=cpu for CPU tracing')
    elif device == 'npu' and not torch_util.is_npu_available():
        raise RuntimeError('NPU profiler requested but no NPU is available')
    elif device == 'cuda' and not torch_util.is_gpu_available():
        raise RuntimeError('CUDA profiler requested but no GPU is available')

    if device == 'npu':
        import torch_npu
        return device, torch_npu.profiler
    return device, torch.profiler


@PluginRegistry.register('callback', 'profiler')
class ProfilerCallback(TrainCallback):
    '''Record optimizer windows before periodic evaluation and checkpointing.'''

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.config = ProfilerConfig.from_env()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = max(0, get_dist_setting()[0])
        self.prof = None
        self.finished = False
        self.steps = 0
        self.trace_dir = None
        self.selected = (
            self.config.ranks == 'all' or self.rank in {int(rank)
                                                        for rank in self.config.ranks.split(',')})
        self._log(f'created: backend=v5, start_step={self.config.start_step}, '
                  f'warmup={self.config.warmup_steps}, active={self.config.active_steps}, selected={self.selected}')

    def _log(self, message):
        print(f'[SwiftProfiler] rank={self.rank} {message}', flush=True)

    def on_step_begin(self, state: CallbackState, control: CallbackControl) -> None:
        completed_steps = state.global_step
        if not self.selected or self.finished or self.prof is not None:
            return
        trigger = self.config.start_step - self.config.warmup_steps - 1
        if completed_steps < trigger:
            return
        if completed_steps > trigger:
            # Do not silently move the requested window when resuming a checkpoint.
            self.finished = True
            self._log(f'skipped: requested window begins after {trigger} completed steps; '
                      f'already completed={completed_steps}. Set a future START_STEP.')
            return
        self._start(state.output_dir)

    def _start(self, output_dir):
        cfg = self.config
        device, api = _resolve_device(cfg.device)
        root = cfg.output_dir or str(Path(output_dir) / 'profiling')
        run_name = f'{socket.gethostname()}_{os.getpid()}_{time.time_ns()}'
        self.trace_dir = Path(root) / f'profile_step_{cfg.start_step}' / f'rank_{self.rank}' / run_name
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        metadata = dict(
            config=asdict(cfg),
            backend='v5',
            device=device,
            rank=self.rank,
            torch_version=str(torch.__version__),
            first_active_step=cfg.start_step,
            last_active_step=cfg.start_step + cfg.active_steps - 1)
        (self.trace_dir / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        activities = [api.ProfilerActivity.CPU]
        if device != 'cpu':
            activities.append(getattr(api.ProfilerActivity, 'NPU' if device == 'npu' else 'CUDA'))
        extra = {}
        trace_options = {}
        if device == 'npu':
            extra['experimental_config'] = api._ExperimentalConfig(
                profiler_level=getattr(api.ProfilerLevel, cfg.npu_level))
            # These options belong to the NPU handler, not torch.profiler or profile().
            trace_options.update(async_mode=cfg.npu_async_mode, analyse_flag=cfg.npu_analyse_flag)
        self.prof = api.profile(
            activities=activities,
            schedule=api.schedule(wait=0, warmup=cfg.warmup_steps, active=cfg.active_steps, repeat=1, skip_first=0),
            on_trace_ready=api.tensorboard_trace_handler(str(self.trace_dir), **trace_options),
            record_shapes=cfg.record_shapes,
            profile_memory=cfg.profile_memory,
            with_stack=cfg.with_stack,
            **extra,
        )
        # Fallback for Python exception exits; normal cleanup happens in callbacks.
        atexit.register(self.safe_close)
        try:
            self.prof.start()
        except BaseException:
            self.safe_close()
            raise
        self._log(f'started: device={device}, output={self.trace_dir}')

    def on_optimizer_step(self, state: CallbackState, control: CallbackControl) -> None:
        # on_step_end runs after periodic saves and evaluation in step_tail.
        if self.prof is None:
            return
        try:
            self.prof.step()
            self.steps += 1
        except BaseException:
            self.safe_close()
            raise
        if self.steps >= self.config.warmup_steps + self.config.active_steps:
            self.close()

    def close(self):
        if self.prof is None:
            return
        prof, self.prof = self.prof, None
        self.finished = True
        atexit.unregister(self.safe_close)
        prof.stop()
        self._log(f'stopped: completed_window_steps={self.steps}, output={self.trace_dir}')

    def on_train_end(self, state: CallbackState, control: CallbackControl) -> None:
        if state.training_failed:
            self.safe_close()
            return
        if self.selected and not self.finished and self.prof is None:
            self._log('training ended before requested collection window')
        self.close()

    def safe_close(self):
        try:
            self.close()
        except Exception as exc:
            self._log(f'cleanup failed: {exc}')
