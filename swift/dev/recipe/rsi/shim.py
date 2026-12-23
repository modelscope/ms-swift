# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI loop's GPU steps: training and evaluation, driven by frozen spec JSON.

Each step is one invocation (``python shim.py train|eval spec.json``) inside a harness worker
subprocess. The spec is assembled and sha-frozen by the plan builder, so what a step ran is
exactly what the plan bound -- the harness gates every receipt on exit_code, artifact checks
and frozen inputs before the loop reads a single number from it.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List


def _rebuild(config_cls: type, snapshot: Dict[str, Any]):
    """Rebuild a typed Config from the plan builder's ``asdict`` snapshot plus its
    ``__explicit_fields__`` marker.

    Values round-trip field-identically, and the marker restores which fields the holder
    actually named: a plain ``cls(**snapshot)`` rebuild would mark every default explicit,
    and the backend validators reject explicitly-named megatron-only knobs (like
    ``vit_attn_impl``) even at their default value.
    """
    explicit = set(snapshot.get('__explicit_fields__', ()))
    config = config_cls(**{key: value for key, value in snapshot.items() if key != '__explicit_fields__'})
    config._explicit_fields = explicit & {field.name for field in fields(config_cls)}
    return config


def _shutdown_twinkle() -> None:
    """Tear the ray runtime down between stages. twinkle's ResourceManager records its device
    groups once per process, so the sampler groups run_infer initializes and the model groups
    run_sft initializes cannot share one session -- every stage must start from a fresh one."""
    import twinkle

    twinkle.shutdown()


def _read_cur_step(checkpoint: str) -> int:
    """The checkpoint's completed optimizer steps (0 when no state file names one).

    A missing trainer_state.json is not evidence of no training for a foreign checkpoint, but
    this shim reports on checkpoints our own run_sft produced -- the state file is part of the
    product, and its absence means the receipt cannot claim updates, so the plan's
    ``/optimizer_updates > 0`` check rejects the step instead of trusting it.
    """
    state_file = Path(checkpoint) / 'trainer_state.json'
    if not state_file.is_file():
        return 0
    return int(json.loads(state_file.read_text()).get('cur_step') or 0)


def _read_summary_steps(output_dir: str) -> int:
    """The run's optimizer-step count from twinkle's summary.json.

    ``save_only_model`` checkpoints carry weights and config only -- no trainer_state.json --
    so the step count lives one level up, in the training run's own summary.
    """
    summary = Path(output_dir) / 'summary.json'
    if not summary.is_file():
        return 0
    try:
        return int(json.loads(summary.read_text()).get('train_steps') or 0)
    except (ValueError, TypeError):
        return 0


def _train(spec: Dict[str, Any]) -> None:
    """Train step: full-parameter SFT on the audited pool, then the training receipt.

    The receipt is the #443 adoption-chain shape: a successful mode, positive optimizer
    updates (E2 lives in the plan's artifact check on this field), the parent it trained
    from, and the checkpoint directory the next stage loads. The spec's checkpoint_config
    decides how many candidates exist (save_strategy/save_steps/save_only_model); the
    receipt lists every complete one so the plan can score each against the dev set and
    let the frozen selection rule pick -- ``checkpoint`` stays the newest for callers
    that only need final weights.

    While training runs, the registered progress callback refreshes
    output_dir/progress.json on every training log -- the plan's sft step may declare
    that file and the loop's tick polls it.
    """
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, ModelConfig,
                                  QuantizeConfig, TemplateConfig, TrainConfig)
    from swift.dev.recipe.rsi import progress
    from swift.dev.recipe.rsi.audit_tools import read_json, write_splits
    from swift.dev.recipe.rsi.checkpoints import collect_checkpoints
    from swift.dev.recipe.sft.run_sft import run_sft as _run_sft

    checkpoint_config = _rebuild(CheckpointConfig, spec['checkpoint_config'])
    train_config = _rebuild(TrainConfig, spec['train_config'])
    os.environ[progress.PROGRESS_ENV] = str(Path(checkpoint_config.output_dir) / 'progress.json')
    train_config.callbacks = [*(train_config.callbacks or []), 'rsi_progress']
    _run_sft(
        _rebuild(ModelConfig, spec['model_config']),
        _rebuild(TemplateConfig, spec['template_config']),
        DatasetConfig(dataset=[spec['train_pool']], split_dataset_ratio=0.0),
        train_config,
        _rebuild(DistributedConfig, spec['distributed_config']),
        checkpoint_config,
        logging_config=_rebuild(LoggingConfig, spec['logging_config']),
        quantize_config=_rebuild(QuantizeConfig, spec['quantize_config']),
        output_dir=checkpoint_config.output_dir,
    )
    _shutdown_twinkle()
    candidates = collect_checkpoints(checkpoint_config.output_dir)
    if not candidates:
        raise ValueError('training left no complete checkpoint directory; inspect the worker log')
    candidate = candidates[-1]
    cur_step = _read_cur_step(candidate) or _read_summary_steps(checkpoint_config.output_dir)
    write_splits(
        spec['receipt_path'], {
            'status': 'succeeded',
            'mode': 'sft',
            'model': spec['parent_model'],
            'parent_model': spec['parent_model'],
            'checkpoint': candidate,
            'optimizer_updates': cur_step,
            'cur_step': cur_step,
            'candidates': candidates,
        })


def _eval(spec: Dict[str, Any]) -> None:
    """Eval step: score a frozen held-out set, then the dev receipt.

    ``scores`` carries one finite entry per capability with its sample count (the #443
    selection contract); ``per_question`` keys the pass by the folded question text so two
    passes pair up row by row in the select step. The evaluation_role is explicit in the
    receipt -- the harness's plan validation already demanded it on the step.
    """
    from swift.dev.config import (DatasetConfig, DistributedConfig, GenerationConfig, InferConfig, ModelConfig,
                                  TemplateConfig)
    from swift.dev.recipe.infer.run_infer import run_infer
    from swift.dev.recipe.rsi.assembly import build_eval_row, extract_number, norm_question, read_jsonl
    from swift.dev.recipe.rsi.audit_tools import read_json, write_splits

    model = spec.get('model')
    if not model:
        # A step often cannot know its checkpoint at plan-build time: a candidate eval reads the
        # checkpoint directory out of the training receipt it depends on, and a final test reads
        # whoever the selection adopted (or kept) out of the select receipt it depends on.
        source = spec.get('train_receipt') or spec.get('select_receipt')
        if not source:
            raise ValueError('the eval spec needs "model", "train_receipt", or "select_receipt"')
        receipt = read_json(source)
        if 'candidate_index' in spec:
            # Multi-candidate scoring: one eval step per saved checkpoint, all naming the same
            # training receipt -- the index picks which entry of its `candidates` list to load.
            candidates = receipt.get('candidates') or [receipt['checkpoint']]
            model = candidates[int(spec['candidate_index'])]
        else:
            model = receipt['checkpoint'] if 'checkpoint' in receipt else receipt['selected']
    rows = read_jsonl(spec['dev_paths'])
    eval_rows = [build_eval_row(row['question'], row['answer'], row.get('capability')) for row in rows]
    from swift.dev.recipe.rsi.assembly import write_jsonl

    write_jsonl(Path(spec['eval_rows_path']), eval_rows)
    result_rows = run_infer(
        _rebuild(ModelConfig, {
            **spec['model_config'], 'model': model
        }),
        _rebuild(TemplateConfig, spec['template_config']),
        DatasetConfig(dataset=[spec['eval_rows_path']], split_dataset_ratio=0.0),
        InferConfig(num_return_sequences=1, override_exist_file=True),
        GenerationConfig(temperature=0.0, max_new_tokens=spec['eval_max_new_tokens']),
        distributed_config=_rebuild(DistributedConfig, spec['distributed_config']),
        output_path=spec['eval_result_path'],
        split_dataset_ratio=0.0,
    )
    _shutdown_twinkle()
    missing = len(eval_rows) - len(result_rows)
    if missing:
        print(
            f'[shim eval] {missing} question(s) came back with no result row; scoring them as wrong.', file=sys.stderr)
    # Pre-seed every question as wrong: a result row that never came back is most likely a
    # wrong answer, and shrinking the denominator would only inflate the accuracy.
    verdicts = {norm_question(row['question']): False for row in rows}
    capability_of = {norm_question(row['question']): str(row.get('capability')) for row in rows}
    counts: Dict[str, List[int]] = {}
    for row in rows:
        capability = capability_of[norm_question(row['question'])]
        entry = counts.setdefault(capability, [0, 0])
        entry[1] += 1
    for row in result_rows:
        key = norm_question(row['question'])
        number = extract_number(row.get('response') or '')
        correct = number is not None and abs(number - float(row['answer'])) <= 1e-6
        verdicts[key] = correct
    for key, correct in verdicts.items():
        if correct:
            counts[capability_of[key]][0] += 1
    if len(verdicts) != len(rows):
        raise ValueError('held-out questions must stay unique after folding; the per-question verdict '
                         'keys would collide.')
    scores = {
        capability: {
            'value': correct / total,
            'n': total,
            'metric': 'accuracy'
        }
        for capability, (correct, total) in sorted(counts.items())
    }
    write_splits(
        spec['receipt_path'], {
            'status': 'succeeded',
            'model': model,
            'evaluation_role': spec['evaluation_role'],
            'scores': scores,
            'per_question': verdicts,
            'answered': len(verdicts),
        })


def _main() -> None:
    action, spec_path = sys.argv[1], sys.argv[2]
    spec = json.loads(Path(spec_path).read_text())
    {'train': _train, 'eval': _eval}[action](spec)


if __name__ == '__main__':
    _main()
