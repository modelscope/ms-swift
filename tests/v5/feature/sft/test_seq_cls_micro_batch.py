# Copyright (c) ModelScope Contributors. All rights reserved.
"""seq_cls micro-batching: every micro-batch row must be unpacked, trained, and accounted for in
the loss, checked against an independent plain-HF oracle plus a dropped-micro-batch reverse control."""
import json
import os
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]


def _rows(tmp_path):
    data = [
        {
            'messages': [{
                'role': 'user',
                'content': 'This product is wonderful, I love it.'
            }],
            'label': 1
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Terrible quality, it broke immediately.'
            }],
            'label': 0
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Absolutely fantastic experience overall.'
            }],
            'label': 1
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Worst purchase I have ever made.'
            }],
            'label': 0
        },
    ]
    path = tmp_path / 'seq_cls_micro.jsonl'
    with open(path, 'w') as f:
        for row in data:
            f.write(json.dumps(row) + '\n')
    return str(path), data


def _train(model_path, data_path, out_dir, dump_dir):
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, ModelConfig,
                                  TemplateConfig, TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_seq_cls

    os.environ['SWIFT_TRAIN_TENSOR_DUMP'] = str(dump_dir)
    try:
        history = run_seq_cls(
            ModelConfig(
                model=model_path,
                task_type='seq_cls',
                torch_dtype='float32',
                num_labels=2,
                problem_type='single_label_classification'),
            TemplateConfig(template='qwen2_5', max_length=128),
            DatasetConfig(dataset=[data_path], dataset_shuffle=False),
            TrainConfig(learning_rate=1e-6, per_device_train_batch_size=1, gradient_accumulation_steps=2, max_steps=2),
            # mode='local' explicit: one in-process run on a single card; the 'ray' default requires
            # nproc_per_node to size the Ray 'model' DeviceGroup.
            DistributedConfig(mode='local'),
            CheckpointConfig(save_strategy='steps', save_steps=1),
            logging_config=LoggingConfig(logging_steps=1),
            output_dir=str(out_dir),
        )
    finally:
        os.environ.pop('SWIFT_TRAIN_TENSOR_DUMP', None)
    return history


def _spy_batch_encode(monkeypatch):
    """Observation-only wrap of the pre-micro-batch encode seam: record the trainer's actual
    encoded rows per update call (no behavior change)."""
    from swift.dev.template.base import Template

    captured = []
    original = Template.batch_encode

    def spy(self, trajectories, *args, **kwargs):
        out = original(self, trajectories, *args, **kwargs)
        captured.append([{'input_ids': list(r['input_ids']), 'labels': r.get('labels')} for r in out])
        return out

    monkeypatch.setattr(Template, 'batch_encode', spy)
    return captured


def _dump_records(dump_dir):
    path = os.path.join(dump_dir, 'index.rank0.jsonl')
    with open(path) as f:
        return [json.loads(line) for line in f]


def _dataset_row_ids(model_path, data):
    """Independent seq_cls render of each dataset row (INFER intent: the trainer pools the last
    position, so the render carries the assistant opener). Returns ids tuples in dataset order."""
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import INFER
    from swift.model import get_model_processor

    _, proc = get_model_processor(model_path, model_type='qwen2', load_model=False)
    template = build_template(TemplateConfig(template='qwen2_5', max_length=128), proc, task_type='seq_cls')
    return [tuple(template.encode({'messages': d['messages']}, intent=INFER)['input_ids']) for d in data]


def _hf_rows_ce(ckpt_dir, rows):
    """Independent plain-HF seq_cls CE for each row (no padding), weights from a real checkpoint,
    recomputed in a FRESH subprocess (CPU fp32 eager).

    Process isolation is load-bearing: earlier tests may install process-global kernel patches
    (e.g. Liger rotary replaces a module-level transformers function), which a same-process oracle
    would inherit and crash on CPU (Triton rejects CPU tensors).
    """
    import subprocess
    import sys

    script = r'''
import json, os, sys
import torch
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2ForSequenceClassification
ckpt_dir, rows = json.loads(sys.stdin.read())
cfg = Qwen2Config.from_pretrained(ckpt_dir, num_labels=2)
model = Qwen2ForSequenceClassification(cfg)
state = {}
for name in sorted(os.listdir(ckpt_dir)):
    if name.endswith('.safetensors'):
        state.update(load_file(os.path.join(ckpt_dir, name)))
model.load_state_dict(state, strict=False)
model.eval().float()
ces = []
for input_ids, label in rows:
    ids = torch.tensor([input_ids], dtype=torch.long)
    with torch.inference_mode():
        out = model(input_ids=ids, labels=torch.tensor([label], dtype=torch.long))
    ces.append(float(out.loss))
print(json.dumps(ces))
'''
    payload = json.dumps([str(ckpt_dir), [[r['input_ids'], r['labels']] for r in rows]])
    proc = subprocess.run([sys.executable, '-c', script], input=payload, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise AssertionError(f'independent HF oracle subprocess failed (rc={proc.returncode}):\n{proc.stderr[-4000:]}')
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _head_tensor(ckpt_dir):
    from safetensors.torch import load_file

    for name in sorted(os.listdir(ckpt_dir)):
        if name.endswith('.safetensors'):
            state = load_file(os.path.join(ckpt_dir, name))
            for key, value in state.items():
                if key.endswith('score.weight'):
                    return value
    raise AssertionError(f'no score.weight head in {ckpt_dir}')


def _updates(dump_dir):
    by_step = {}
    for rec in _dump_records(dump_dir):
        by_step.setdefault(rec['global_step'], []).append(rec)
    assert sorted(by_step) == [0, 1] or sorted(by_step) == [1, 2], f'unexpected dump steps: {sorted(by_step)}'
    return [sorted(by_step[s], key=lambda r: r['sample']) for s in sorted(by_step)]


def test_seq_cls_micro_batch_unpacking_matches_independent_oracle(tmp_path, text_model_path, monkeypatch):
    import torch

    data_path, data = _rows(tmp_path)
    out_dir = tmp_path / 'out'
    dump_dir = tmp_path / 'dump'
    captured = _spy_batch_encode(monkeypatch)
    history = _train(text_model_path, data_path, out_dir, dump_dir)

    assert len(history) == 2
    for rec in history:
        assert rec['loss'] == rec['loss'] and abs(rec['loss']) != float('inf')
        assert 0 < rec['grad_norm'] < 1e3, f'grad_norm out of range: {rec}'
    assert history[-1]['loss'] < 5.0, f'converged loss out of sane range: {history}'

    # Per-row unpacking: the encode seam saw BOTH rows of each update, and the dump recorded
    # exactly those 2 rows (label + length agree 1:1; the planner may reorder inside an update).
    updates = _updates(dump_dir)
    assert len(captured) == 2, f'expected one encode call per update, got {len(captured)}'
    ref_ids = _dataset_row_ids(text_model_path, data)
    for k, recs in enumerate(updates):
        assert len(recs) == 2, f'update {k}: micro-batch rows not unpacked 1:1 ({len(recs)} records)'
        assert len(captured[k]) == 2, f'update {k}: encode seam did not receive both rows'
        for rec, row in zip(recs, captured[k]):
            assert rec['scalars']['label'] == row['labels'], \
                f'update {k}: dump label {rec["scalars"]["label"]} != encoded label {row["labels"]}'
            tensors = torch.load(os.path.join(dump_dir, rec['file']), weights_only=True)
            assert tensors['tensors']['lengths'].tolist() == [len(row['input_ids'])], \
                f'update {k}: dump length != encoded length'
        # Each consumed row IS a dataset row (token-for-token identity against the independent
        # render); the batch sampler decides the pairing, so coverage is asserted across updates.
        for row in captured[k]:
            assert tuple(row['input_ids']) in set(ref_ids), \
                f'update {k}: consumed row is not a dataset row'
    seen = [tuple(r['input_ids']) for call in captured for r in call]
    assert len(seen) == 4 and set(seen) == set(ref_ids), \
        'the two updates must consume each of the 4 dataset rows exactly once'

    # Independent loss oracle for update 2: checkpoint-1 holds the PRE-update-2 weights.
    ckpt1 = os.path.join(str(out_dir), 'checkpoint-1')
    final = os.path.join(str(out_dir), 'checkpoint-final')
    assert os.path.isdir(ckpt1) and os.path.isdir(final)
    ces = _hf_rows_ce(ckpt1, captured[1])
    oracle_loss = sum(ces) / len(ces)
    logged = history[1]['loss']
    assert abs(logged - oracle_loss) <= 1e-4, \
        f'update-2 loss {logged} != independent two-row HF oracle {oracle_loss} (micro-batch merge broken)'

    # The head really trained.
    head1, head_final = _head_tensor(ckpt1), _head_tensor(final)
    assert not torch.equal(head1, head_final), 'seq_cls head Δθ is zero across updates'


def test_reverse_dropped_micro_batch_diverges_from_oracle(tmp_path, text_model_path, monkeypatch):
    """Reverse control: plan only the FIRST micro-batch; the second row is never trained and the
    logged loss must diverge from the two-row independent oracle."""
    from twinkle.model.transformers.transformers import TransformersModel

    data_path, data = _rows(tmp_path)
    out_dir = tmp_path / 'out_rev'
    dump_dir = tmp_path / 'dump_rev'
    captured = _spy_batch_encode(monkeypatch)

    original = TransformersModel._build_micro_batch_plan

    def _first_only(self, inputs, config, optimizer_config):
        plan = original(self, inputs, config, optimizer_config)
        return plan[:1]

    monkeypatch.setattr(TransformersModel, '_build_micro_batch_plan', _first_only)
    history = _train(text_model_path, data_path, out_dir, dump_dir)

    ckpt1 = os.path.join(str(out_dir), 'checkpoint-1')
    ces = _hf_rows_ce(ckpt1, captured[1])
    oracle_loss = sum(ces) / len(ces)
    logged = history[1]['loss']
    assert abs(logged - oracle_loss) > 1e-4, \
        'reverse control failed: dropping a micro-batch must diverge from the two-row oracle'
    # The broken run reports exactly ONE row's CE (loss normalizes over EXECUTED micro-batches);
    # either micro-batch may survive, so accept either single-row CE but never the two-row mean.
    assert any(abs(logged - ce) <= 1e-4 for ce in ces), \
        f'unexpected reverse loss shape: {logged} vs {ces}'
