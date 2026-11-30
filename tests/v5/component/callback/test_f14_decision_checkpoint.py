# Copyright (c) ModelScope Contributors. All rights reserved.
"""F14 (gap_20261129) — 14-F-1 / 14-F-2 / R-13 (U5_report.md:19): DecisionCheckpointCallback.

The report's three cases against the REAL callback (swift/dev/callback/decision_checkpoint.py):
  14-F-1: ``checkpoint_dir`` reaches ``save_scoring_head_sidecar`` as the ORIGINAL str (an
          oss:// URL included — no driver-side staging dir);
  14-F-2: a per-worker answer list ``[False, True]`` counts as saved (continue to the saved-log),
          ``[False, False]`` does NOT (no worker wrote the head);
  R-13:   an OSError from the sidecar write propagates to the caller AND is logged at ERROR.

Oracle: the save/no-save decision table from the input answer list (any()), and the dir identity —
not another product path. The model double is the report's specified input shape (a sidecar face),
not a mock of the code under test. CPU-only, unmarked L1.
"""
import logging

import pytest


class _SidecarModel:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def save_scoring_head_sidecar(self, checkpoint_dir, save_weights=False):
        self.calls.append((checkpoint_dir, save_weights))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def log_records():
    from swift.dev.callback import decision_checkpoint as module
    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Capture()
    module.logger.addHandler(handler)
    yield records
    module.logger.removeHandler(handler)


def _callback(model):
    from swift.dev.callback.decision_checkpoint import DecisionCheckpointCallback
    cb = DecisionCheckpointCallback(args=None)
    cb.bind(model, save_weights=True)
    return cb


def _run(cb, checkpoint_dir):
    from swift.dev.callback.base import CallbackControl, CallbackState
    cb.on_save(CallbackState(), CallbackControl(), checkpoint_dir=checkpoint_dir)


def test_14f1_checkpoint_dir_passes_through_unchanged(log_records):
    model = _SidecarModel(True)
    _run(_callback(model), 'oss://bucket/run/checkpoint-3')
    assert model.calls == [('oss://bucket/run/checkpoint-3', True)]
    model2 = _SidecarModel(True)
    _run(_callback(model2), '/local/dir/checkpoint-1')
    assert model2.calls == [('/local/dir/checkpoint-1', True)]


@pytest.mark.parametrize('answer,expect_saved_log', [
    ([False, True], True),
    ([False, False], False),
    ([True, True], True),
    (True, True),
    (False, False),
])
def test_14f2_worker_answer_list_decides_saved(log_records, answer, expect_saved_log):
    model = _SidecarModel(answer)
    _run(_callback(model), 'ckpt')
    saved_logs = [r for r in log_records if 'saved scoring_head' in r.getMessage()]
    assert bool(saved_logs) == expect_saved_log, [r.getMessage() for r in log_records]


def test_r13_oserror_propagates_and_is_logged(log_records):
    model = _SidecarModel(OSError('disk full'))
    with pytest.raises(OSError, match='disk full'):
        _run(_callback(model), 'ckpt')
    errors = [r for r in log_records if r.levelno >= logging.ERROR]
    assert errors and 'decision_checkpoint' in errors[0].getMessage()


def test_reverse_no_sidecar_face_is_a_noop(log_records):
    """Contrast: a model WITHOUT the sidecar face (remote handle) writes nothing and logs nothing."""
    class _Remote:
        pass

    cb = _callback(_Remote())
    _run(cb, 'ckpt')
    assert not log_records