# Copyright (c) ModelScope Contributors. All rights reserved.
"""Evaluation observations must persist under stage='evaluation', never 'train'."""

import json
from types import SimpleNamespace as NS

from swift.dev.recipe import supervised
from swift.dev.recipe.supervised import _Evaluation
from swift.dev.recipe.utils import RunTracker


def _read_records(tracker, tmp_path):
    # The jsonl reporter offloads I/O to a background writer; flush before reading back.
    if tracker._metric_reporter is not None:
        tracker._metric_reporter.flush(timeout_s=10)
    path = tmp_path / 'metrics_raw.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _mount_evaluation(tmp_path, monkeypatch, result, global_step):
    tracker = RunTracker(None, str(tmp_path))
    ev = _Evaluation.__new__(_Evaluation)
    ev.predict_with_generate = False
    ev.model = object()
    # _Evaluation holds the dataloader directly.
    ev.eval_dataloader = object()
    ev.eval_iters = 1
    ev.manual_gc = False
    ev.manual_gc_eval = False
    ev.micro_step_fn = None
    ev.micro_batch_size = 1
    ev.eval_group_size = 1
    ev.history = []
    ev.best_step, ev.best_ckpt, ev.warned_eval_dp = 0, None, False
    ev.save, ev.save_on_best = None, False
    ev.metric_for_best_model = None
    ev.greater_is_better = False
    ev.output_dir = str(tmp_path)
    ev.state = NS(
        global_step=global_step,
        tracker=tracker,
        best_metric=None,
        publish_state=lambda metrics: None,
        handler=NS(on_evaluate=lambda metrics: None),
        display=NS(evaluate=lambda metrics, step: None),
    )
    monkeypatch.setattr(supervised, 'evaluate_loss', lambda *a, **k: result)
    return ev


def test_eval_record_persists_under_evaluation_stage(tmp_path, monkeypatch):
    ev = _mount_evaluation(tmp_path, monkeypatch, {'eval_loss': 0.5, 'step': 7}, global_step=7)
    result = ev.evaluate()
    assert result == {'eval_loss': 0.5, 'step': 7}
    records = _read_records(ev.state.tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['stage'] == 'evaluation'
    assert records[0]['optimizer_step'] == 7
    assert records[0]['values']['eval_loss'] == 0.5


def test_train_record_default_stage_control(tmp_path):
    tracker = RunTracker(None, str(tmp_path))
    tracker.log({'loss': 1.0}, 3)
    records = _read_records(tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['stage'] == 'train'
    assert records[0]['optimizer_step'] == 3


def test_eval_none_persists_nothing(tmp_path, monkeypatch):
    ev = _mount_evaluation(tmp_path, monkeypatch, None, global_step=7)
    assert ev.evaluate() is None
    assert _read_records(ev.state.tracker, tmp_path) == []


def test_log_honors_explicit_stage(tmp_path):
    tracker = RunTracker(None, str(tmp_path))
    tracker.log({'eval_loss': 0.25}, 4, stage='evaluation')
    records = _read_records(tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['stage'] == 'evaluation'


def test_eval_record_step_alignment(tmp_path, monkeypatch):
    ev = _mount_evaluation(tmp_path, monkeypatch, {'eval_loss': 0.9, 'step': 12}, global_step=12)
    ev.evaluate()
    records = _read_records(ev.state.tracker, tmp_path)
    assert len(records) == 1
    assert records[0]['optimizer_step'] == 12
    assert records[0]['stage'] == 'evaluation'


def test_eval_mirrors_loss_inputs_but_not_the_forward_task():
    """evaluate_loss mirrors forward's loss INPUTS (ref_logps, KTO label/z_kl) but not ``task`` or
    ``micro_batch_size``: the remote calculate_loss AdapterRequest declares neither and rejects them."""
    from swift.dev.recipe.utils import evaluate_loss

    seen = {}

    class _Model:

        def forward_only(self, **kwargs):
            seen['forward'] = kwargs

        def calculate_loss(self, **kwargs):
            seen['loss'] = kwargs

        def calculate_metric(self, **kwargs):
            return {'loss': 0.5}

    evaluate_loss(
        _Model(), [[{
            'input_ids': [1, 2]
        }]],
        eval_iters=1,
        manual_gc=False,
        manual_gc_eval=False,
        global_step=0,
        micro_step_kwargs=lambda chunk, **_: {
            'inputs': chunk,
            'task': 'seq_cls',
            'micro_batch_size': 2,
            'gradient_accumulation_steps': 1,
            'ref_logps': [0.1]
        })

    assert seen['forward']['task'] == 'seq_cls', 'the forward must still be told its task'
    assert 'task' not in seen['loss'], 'task shapes the forward, not the loss'
    assert 'inputs' not in seen['loss']
    assert 'micro_batch_size' not in seen['loss'], 'micro_batch_size plans the forward split'
    assert seen['loss']['gradient_accumulation_steps'] == 1, 'a declared AdapterRequest field rides'
    assert seen['loss']['ref_logps'] == [0.1], 'loss inputs must still ride along'
