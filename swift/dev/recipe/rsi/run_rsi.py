# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI loop: propose, verify, train, evaluate, adopt -- the model as its own proposer.

Every engine-touching stage is one call into an existing recipe -- ``run_infer`` serves
both the proposer and the frozen-dev scorer, ``run_sft`` turns each round's verified problems
into the next candidate checkpoint. The loop itself owns only files, verdicts and the adoption ledger:

    round_XX/
      propose.jsonl            prompts for the current checkpoint (authored problems)
      propose_result.jsonl     raw proposer output
      train.jsonl              verified problems as SFT rows
      train/checkpoint-final   this round's candidate
      eval/eval_result.jsonl   the candidate's frozen-dev pass
    round_00/eval_result.jsonl the starting checkpoint's baseline pass
    rounds.jsonl               one adoption ledger row per run (a rerun starts a fresh ledger)

Full-parameter training only (``tuner full``): an adopted checkpoint must be a complete weights
directory the next round can load directly, with no adapter/base state pairing to track.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from swift.dev.utils.logger import get_logger
from .assembly import (accuracy_from_results, build_eval_row, build_proposer_messages, extract_json_objects,
                       latest_checkpoint, read_jsonl, to_train_rows, verify_proposal, write_jsonl)

if TYPE_CHECKING:
    from swift.dev.config import (CheckpointConfig, DistributedConfig, LoggingConfig, ModelConfig, QuantizeConfig,
                                  RsiConfig, TemplateConfig, TrainConfig, TunerConfig)

logger = get_logger()


def _shutdown_twinkle() -> None:
    """Tear the ray runtime down between stages. twinkle's ResourceManager records its device groups
    once per process, so the sampler groups run_infer initializes and the model groups run_sft
    initializes cannot share one session -- every stage must start from a fresh one."""
    import twinkle

    twinkle.shutdown()


def _dev_accuracy(round_dir: Path, model: str, dev_rows: List[Dict[str, Any]], rsi_config: RsiConfig,
                  model_config: 'ModelConfig', template_config: 'TemplateConfig',
                  distributed_config: 'DistributedConfig') -> float:
    """Score the frozen dev set; the only number a round's adoption is allowed to read."""
    from swift.dev.config import DatasetConfig, GenerationConfig, InferConfig
    from swift.dev.recipe.infer.run_infer import run_infer

    write_jsonl(round_dir / 'eval.jsonl', [build_eval_row(row['question'], row['answer']) for row in dev_rows])
    rows = run_infer(
        _rebind_model(model_config, model),
        template_config,
        DatasetConfig(dataset=[str(round_dir / 'eval.jsonl')], split_dataset_ratio=0.0),
        InferConfig(num_return_sequences=1, override_exist_file=True),
        GenerationConfig(temperature=0.0, max_new_tokens=rsi_config.rsi_eval_max_new_tokens),
        distributed_config=distributed_config,
        output_path=str(round_dir / 'eval_result.jsonl'),
        # The prompt-only loader reads this run_infer argument, not the DatasetConfig field above.
        split_dataset_ratio=0.0,
    )
    _shutdown_twinkle()
    accuracy, correct = accuracy_from_results(rows, total=len(dev_rows))
    logger.info(f'[{round_dir.name}] dev accuracy {accuracy:.4f} ({correct}/{len(dev_rows)}).')
    return accuracy


def _propose(round_dir: Path, model: str, rsi_config: RsiConfig, model_config: 'ModelConfig',
             template_config: 'TemplateConfig', distributed_config: 'DistributedConfig') -> List[Dict[str, Any]]:
    """Author problems with the current checkpoint, returned as raw proposer rows."""
    from swift.dev.config import DatasetConfig, GenerationConfig, InferConfig
    from swift.dev.recipe.infer.run_infer import run_infer

    prompts_per_round = max(1, rsi_config.rsi_proposals // rsi_config.rsi_problems_per_prompt)
    write_jsonl(round_dir / 'propose.jsonl', [{
        'messages': build_proposer_messages(rsi_config.rsi_problems_per_prompt)
    } for _ in range(prompts_per_round)])
    rows = run_infer(
        _rebind_model(model_config, model),
        template_config,
        DatasetConfig(dataset=[str(round_dir / 'propose.jsonl')], split_dataset_ratio=0.0),
        InferConfig(num_return_sequences=1, override_exist_file=True),
        GenerationConfig(
            temperature=rsi_config.rsi_proposal_temperature, max_new_tokens=rsi_config.rsi_proposal_max_new_tokens),
        distributed_config=distributed_config,
        output_path=str(round_dir / 'propose_result.jsonl'),
        split_dataset_ratio=0.0,
    )
    _shutdown_twinkle()
    return rows


def _rebind_model(config: Any, model: str) -> Any:
    """A deep copy with ``model`` rebound, keeping ``_explicit_fields`` intact.

    ``dataclasses.replace`` rebuilds the instance passing EVERY field as a keyword, and
    ``Config.__new__`` records named kwargs as explicit -- so a replace marks all defaults
    explicit and ``validate_configs`` then rejects megatron-only knobs (e.g. ``vit_attn_impl``)
    that merely sit at their default. Rebinding on a copy keeps the explicit set as the caller
    actually spelled it.
    """
    rebound = copy.deepcopy(config)
    rebound.model = model
    return rebound


def run_rsi(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    rsi_config: RsiConfig,
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    *,
    output_dir: str = 'output',
) -> List[dict]:
    """Run the propose/verify/train/evaluate/adopt loop; returns one summary dict per round.

    The verifier is the built-in arithmetic one; swapping the task domain means swapping more
    than that check: the proposer prompt, the eval rows and the train rows are arithmetic-shaped.
    """
    if tuner_config is not None and getattr(tuner_config, 'tuner', 'full') not in (None, 'full'):
        raise ValueError('run_rsi trains full checkpoints only: an adopted checkpoint must be a '
                         f'complete weights directory, got tuner={tuner_config.tuner!r}.')
    dev_rows = read_jsonl(rsi_config.rsi_dev_dataset)
    if not dev_rows:
        raise ValueError('The dev dataset is empty; adoption has no number to defend.')
    bad_answers = [
        index for index, row in enumerate(dev_rows) if isinstance(row.get('answer'), bool)
        or not isinstance(row.get('answer'), (int, float)) or not math.isfinite(row['answer'])
    ]
    if bad_answers:
        raise ValueError(f'Dev rows {bad_answers} need a finite numeric "answer"; adoption compares against it.')
    if any('question' not in row for row in dev_rows):
        raise ValueError('Every dev row needs {"question": ..., "answer": ...}.')

    from swift.dev.config import DatasetConfig
    from swift.dev.recipe.sft.run_sft import run_sft

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    ledger = root / 'rounds.jsonl'

    # The ledger is a per-round journal: a re-entry resumes from its last entry instead of
    # restarting from --model, and every round appends to it, so nothing is overwritten.
    # A fresh output_dir (no ledger) starts at round 0 from --model.
    summaries: List[dict] = []
    done, active, parent_accuracy = 0, model_config.model, None
    entries: List[dict] = []
    if ledger.exists():
        try:
            entries = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
        except ValueError:
            entries = []
    if entries:
        last = entries[-1]
        done = last['round']
        if last.get('adopted'):
            active = last.get('candidate_checkpoint') or last.get('checkpoint')
        else:
            active = last.get('parent_checkpoint')
        parent_accuracy = last.get('candidate_dev_accuracy', last.get('dev_accuracy'))
        summaries.extend(entries[1:])
        logger.info(f'Resuming at round {done + 1} from {active} (dev accuracy {parent_accuracy:.4f}).')
    if not any(entry.get('round') == 0 for entry in entries):
        # Round 0: score the starting checkpoint, so round 1 defends an improvement against a number.
        parent_accuracy = _dev_accuracy(root / 'round_00', active, dev_rows, rsi_config, model_config, template_config,
                                        distributed_config)
        write_jsonl(ledger, [{
            'round': 0,
            'checkpoint': active,
            'dev_accuracy': parent_accuracy,
            'adopted': True,
            'note': 'starting checkpoint baseline',
        }])

    for index in range(done + 1, rsi_config.rsi_rounds + 1):
        round_dir = root / f'round_{index:02d}'
        round_dir.mkdir(parents=True, exist_ok=True)
        summary: Dict[str, Any] = {'round': index, 'parent_checkpoint': active, 'parent_dev_accuracy': parent_accuracy}

        # PROPOSE: the active checkpoint authors problems at proposal temperature.
        propose_rows = _propose(round_dir, active, rsi_config, model_config, template_config, distributed_config)
        authored = [task for row in propose_rows for task in extract_json_objects(row.get('response') or '')]
        verified = [task for task in authored if verify_proposal(task)[0]]
        summary['proposed'] = len(authored)
        summary['verified'] = len(verified)
        logger.info(f'[{round_dir.name}] proposed {len(authored)} problems, {len(verified)} survived verification.')

        train_rows = to_train_rows(verified)
        if len(train_rows) < rsi_config.rsi_min_train_rows:
            summary.update(adopted=False, reason=f'only {len(train_rows)} verified problems; training skipped')
        else:
            write_jsonl(round_dir / 'train.jsonl', train_rows)
            # resume_from_checkpoint would silently override model= with the original resume point
            # every round (offline.py builds weights from it), severing the adoption chain; a deep
            # copy rebinding keeps _explicit_fields intact for the same reason as _rebind_model.
            round_checkpoint_config = copy.deepcopy(checkpoint_config)
            round_checkpoint_config.output_dir = str(round_dir / 'train')
            round_checkpoint_config.resume_from_checkpoint = None
            run_sft(
                _rebind_model(model_config, active),
                template_config,
                DatasetConfig(dataset=[str(round_dir / 'train.jsonl')], split_dataset_ratio=0.0),
                train_config,
                distributed_config,
                round_checkpoint_config,
                tuner_config=tuner_config,
                logging_config=logging_config,
                quantize_config=quantize_config,
                output_dir=str(round_dir / 'train'),
            )
            _shutdown_twinkle()
            candidate = latest_checkpoint(str(round_dir / 'train'))
            if candidate is None:
                summary.update(adopted=False, reason='training left no checkpoint; inspect the logs')
            else:
                candidate_accuracy = _dev_accuracy(round_dir / 'eval', candidate, dev_rows, rsi_config, model_config,
                                                   template_config, distributed_config)
                adopted = candidate_accuracy >= parent_accuracy + rsi_config.rsi_min_improvement
                summary.update(
                    candidate_checkpoint=candidate,
                    candidate_dev_accuracy=candidate_accuracy,
                    adopted=adopted,
                    reason=('dev accuracy kept up with min_improvement'
                            if adopted else f'dev accuracy regressed below parent + {rsi_config.rsi_min_improvement}'))
                if adopted:
                    active, parent_accuracy = candidate, candidate_accuracy

        summaries.append(summary)
        with ledger.open('a') as stream:
            stream.write(json.dumps(summary, ensure_ascii=False) + '\n')
        logger.info(f'[{round_dir.name}] adopted={summary["adopted"]}: {summary.get("reason", "")}')

    logger.info(f'RSI loop finished; active checkpoint: {active} (dev accuracy {parent_accuracy:.4f}). '
                f'Ledger: {ledger}')
    return summaries
