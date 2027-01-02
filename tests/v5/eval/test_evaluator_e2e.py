# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.dev.config import EvalConfig, ModelConfig, TemplateConfig
from swift.dev.recipe.infer.run_eval import run_eval
from .conftest import make_scripted_sampler, read_jsonl

#: The report row ``result_jsonl`` records -- pinned so a silently dropped field is caught.
REPORT_KEYS = {'Native', 'time', 'model', 'adapters', 'eval_output_dir', 'eval_limit'}


def _drive(monkeypatch, tmp_path, hermetic_qa_dataset, *, continuous, adapters=None):
    """Run the real ``run_eval`` with a scripted sampler; return ``(report, sampler, out_dir, jsonl)``."""
    dataset_name, dataset_args, _qa = hermetic_qa_dataset
    sampler = make_scripted_sampler(continuous=continuous)
    # Only the model-construction seam is replaced; Evaluator / evalscope / summarize all run for real.
    monkeypatch.setattr('swift.dev.builder.build_sampler', lambda *_a, **_k: sampler)
    monkeypatch.setattr('swift.dev.builder.load_model_processor', lambda *_a, **_k: (None, None))
    monkeypatch.setattr('swift.dev.builder.build_template', lambda *_a, **_k: None)
    out_dir = tmp_path / 'out'
    jsonl = tmp_path / 'results.jsonl'
    eval_config = EvalConfig(
        eval_dataset=[dataset_name],
        eval_dataset_args=dataset_args,
        eval_num_proc=2,
        eval_generation_config={
            'max_tokens': 16,
            'temperature': 0.0
        },
        eval_output_dir=str(out_dir),
        result_jsonl=str(jsonl),
    )
    report = run_eval(
        ModelConfig(model='scripted-model'),
        TemplateConfig(),
        eval_config,
        backend='vllm',
        engine_args={},
        adapters=adapters,
    )
    return report, sampler, out_dir, jsonl


def _native_row(report):
    rows = report['Native']
    assert isinstance(rows, list) and len(rows) == 1, rows
    return rows[0]


def _primary_score(row):
    """The report's primary-metric score under evalscope schema v2 (>= 1.11): the ``metrics`` entry named by
    ``primary_metric_identity`` carries the verdict, not a top-level ``score`` key."""
    assert row['schema_version'] == 2
    primary = row['primary_metric_identity']
    assert primary is not None and row['primary_metric_unavailable_reason'] is None
    matches = [m for m in row['metrics'] if m['identity'] == primary]
    assert len(matches) == 1
    return matches[0]['score']


def test_continuous_evaluator_runs_end_to_end(monkeypatch, tmp_path, hermetic_qa_dataset):
    report, sampler, out_dir, jsonl = _drive(monkeypatch, tmp_path, hermetic_qa_dataset, continuous=True)

    # The real EvalScope Native runner scored the hermetic benchmark through the real SamplerModelAPI.
    row = _native_row(report)
    assert row['dataset_name'] == 'general_qa'
    assert row['num'] == 3
    assert _primary_score(row) == 1.0
    # The training-side consumer must read the same verdict off the v2 dump (best-model tracking).
    from swift.dev.recipe.utils import flatten_evalscope_report
    flat = flatten_evalscope_report(report['Native'])
    assert flat.get(row['name']) == 1.0

    # Report side effects: the exact shape result_jsonl records, and the on-disk EvalScope work dir.
    assert set(report) == REPORT_KEYS
    assert report['model'] == 'scripted-model'
    assert report['adapters'] == []
    assert report['eval_limit'] is None
    assert out_dir.is_dir() and any(out_dir.rglob('*'))
    recorded = read_jsonl(str(jsonl))
    assert len(recorded) == 1
    assert set(recorded[0]) == REPORT_KEYS
    assert recorded[0]['Native'] == report['Native']

    # A continuous-work engine is driven one trajectory at a time (the adapter bypasses the batcher), which is
    # the whole point of the optimization: no trajectory waits on the longest one in a coalesced batch.
    assert sampler.calls and all(size == 1 for size in sampler.calls), sampler.calls
    assert sampler.shutdown_called is True


def test_non_continuous_evaluator_runs_end_to_end(monkeypatch, tmp_path, hermetic_qa_dataset):
    """A non-continuous engine (transformers) goes through SamplerBatcher and still scores correctly."""
    report, sampler, _out_dir, jsonl = _drive(monkeypatch, tmp_path, hermetic_qa_dataset, continuous=False)
    row = _native_row(report)
    assert row['dataset_name'] == 'general_qa'
    assert row['num'] == 3
    assert _primary_score(row) == 1.0
    assert len(read_jsonl(str(jsonl))) == 1
    assert sampler.calls and sampler.shutdown_called is True


def test_adapters_select_the_first_and_warn_on_extras(monkeypatch, tmp_path, hermetic_qa_dataset, caplog):
    """eval scores one model: ``adapters[0]`` is selected per request as ``adapter_path``, extras warn."""
    import logging
    with caplog.at_level(logging.WARNING):
        report, sampler, _out_dir, _jsonl = _drive(
            monkeypatch, tmp_path, hermetic_qa_dataset, continuous=True, adapters=['/ckpt/first', '/ckpt/second'])
    assert report['adapters'] == ['/ckpt/first', '/ckpt/second']
    # the LoRA the engine is asked to select for every request is adapters[0], threaded as adapter_path
    assert sampler.seen_kwargs and all(kw.get('adapter_path') == '/ckpt/first' for kw in sampler.seen_kwargs)
    assert any('adapters[0]' in record.message for record in caplog.records)


def test_flatten_reads_legacy_v1_rows():
    """Flatten keeps reading pre-1.11 (v1) report dicts through Report's migration, which canonicalizes legacy
    metric names; assert the metric key via the migrated model, not a literal."""
    from evalscope.report.report import Report

    from swift.dev.recipe.utils import flatten_evalscope_report
    v1 = {
        'name': 'm@general_qa',
        'dataset_name': 'general_qa',
        'model_name': 'm',
        'score': 1.0,
        'metrics': [{
            'name': 'Rouge-L-R',
            'score': 1.0,
            'num': 3
        }]
    }
    flat = flatten_evalscope_report([v1])
    assert flat['m@general_qa'] == 1.0
    metric_key = Report.from_dict(v1).metrics[0].name
    assert flat[metric_key] == 1.0
