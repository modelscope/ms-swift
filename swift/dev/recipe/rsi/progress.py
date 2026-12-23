# Copyright (c) ModelScope Contributors. All rights reserved.
"""The sft step's running progress: one JSON file the loop's tick can poll while training.

Registering the callback is unconditional (the registry entry is inert wherever swift
training runs); the file write only happens once the env var names the progress file.
"""
import math
import os
from pathlib import Path

# The step's argv runs in a fresh subprocess that never sees the worker_entry splice:
# append the branch checkout onto twinkle's search path before importing the harness module.
_extra = os.environ.get('RSI_HARNESS_TWINKLE_ROOT')
if _extra:
    import twinkle
    _splice = str(Path(_extra) / 'twinkle')
    if _splice not in twinkle.__path__:
        twinkle.__path__.append(_splice)
from twinkle.harness.engine import atomic_json  # noqa: E402

from swift.dev.callback.base import CALLBACK, CallbackControl, CallbackState, TrainCallback  # noqa: E402
from swift.dev.utils.plugin import PluginRegistry  # noqa: E402

PROGRESS_ENV = 'RSI_PROGRESS_PATH'


def _finite_metrics(logs):
    """The training log's numeric, finite entries; everything else never reaches the file."""
    return {key: value for key, value in (logs or {}).items() if type(value) in (int, float) and math.isfinite(value)}


@PluginRegistry.register(CALLBACK, 'rsi_progress')
class RsiProgressCallback(TrainCallback):
    """Refresh the progress file on every training log.

    ``PROGRESS_ENV`` names the JSON file this callback rewrites with the current training
    logs plus the authoritative optimizer-step count; without it the callback is a no-op,
    so the registry entry never affects training that runs outside the loop.
    """

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.path = os.environ.get(PROGRESS_ENV)

    def on_log(self, state: CallbackState, control: CallbackControl, logs=None) -> None:
        if not self.path:
            return
        payload = _finite_metrics(logs)
        payload['optimizer_updates'] = int(state.global_step)
        atomic_json(self.path, payload)
