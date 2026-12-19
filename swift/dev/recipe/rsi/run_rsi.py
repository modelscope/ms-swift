# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI loop: propose, verify, train, evaluate, adopt -- the model as its own proposer.

Every engine-touching stage is one call into an existing recipe -- ``run_infer`` serves
both the proposer and the frozen-dev scorer, ``run_sft`` turns each round's verified problems
into the next candidate checkpoint. The loop itself owns only files, verdicts and the adoption ledger:

    round_XX/
      propose.jsonl            prompts for the current checkpoint (authored problems)
      propose_result.jsonl     raw proposer output
      splits.json              the pre-training split audit: scanned, rejections, drops, train size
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
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from swift.dev.utils.logger import get_logger
from .assembly import (accuracy_from_results, build_eval_row, build_proposer_messages, extract_json_objects,
                       extract_number, latest_checkpoint, read_jsonl, to_train_rows, verify_proposal, write_jsonl)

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


def _score_heldout(round_dir: Path, model: str, rows: List[Dict[str, Any]], rsi_config: RsiConfig,
                   model_config: 'ModelConfig', template_config: 'TemplateConfig',
                   distributed_config: 'DistributedConfig') -> Tuple[float, Dict[str, bool]]:
    """Score held-out rows; per-round this is the only number adoption is allowed to read."""
    from swift.dev.config import DatasetConfig, GenerationConfig, InferConfig
    from swift.dev.recipe.infer.run_infer import run_infer

    eval_rows = [build_eval_row(row['question'], row['answer']) for row in rows]
    write_jsonl(round_dir / 'eval.jsonl', eval_rows)
    result_rows = run_infer(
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
    # The denominator is the authored question set, not the returned rows: a prompt whose whole
    # group decoded to nothing produces no result row (emit_group drops it silently), and that
    # row is most likely a wrong answer -- shrinking the base would only inflate the accuracy.
    missing = len(eval_rows) - len(result_rows)
    if missing:
        logger.warning(f'[{round_dir.name}] {missing} question(s) came back with no result row; '
                       'scoring them as wrong.')
    accuracy, correct = accuracy_from_results(result_rows, total=len(eval_rows))
    logger.info(f'[{round_dir.name}] accuracy {accuracy:.4f} ({correct}/{len(eval_rows)}).')
    return accuracy, _per_question_verdicts(result_rows, eval_rows)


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


def _validate_score_rows(rows: List[Dict[str, Any]], name: str) -> None:
    """Score rows must be {"question", "answer"} pairs with a finite numeric answer."""
    if not rows:
        raise ValueError(f'The {name} dataset is empty; adoption has no number to defend.')
    bad_answers = [
        index for index, row in enumerate(rows) if isinstance(row.get('answer'), bool)
        or not isinstance(row.get('answer'), (int, float)) or not math.isfinite(row['answer'])
    ]
    if bad_answers:
        raise ValueError(
            f'{name.capitalize()} rows {bad_answers} need a finite numeric "answer"; adoption compares against it.')
    if any('question' not in row for row in rows):
        raise ValueError(f'Every {name} row needs {{"question": ..., "answer": ...}}.')
    folded = [_norm_question(row['question']) for row in rows]
    if len(set(folded)) != len(folded):
        duplicates = sorted({question for question in folded if folded.count(question) > 1})
        raise ValueError(f'{name.capitalize()} questions must be unique after case/whitespace folding: '
                         f'{duplicates[:5]}; the per-question verdict keys would collide.')


def _norm_question(text: str) -> str:
    """Case- and whitespace-folded question text: the overlap-audit and paired-comparison key."""
    return ' '.join(text.lower().split())


def _dataset_sha256(rows: List[Dict[str, Any]]) -> str:
    """Content digest of a held-out dataset; edits to its questions or answers change it."""
    payload = ''.join(
        json.dumps({
            'question': row['question'],
            'answer': row['answer']
        }, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _per_question_verdicts(results: List[Dict[str, Any]],
                           expected: Optional[List[Dict[str, Any]]] = None) -> Dict[str, bool]:
    """Correctness keyed by the folded question text, so two eval passes pair up row by row.

    With ``expected`` (the authored eval rows), every question is pre-seeded as wrong: a result
    row that never came back scores as wrong instead of leaving the question unpaired.
    """
    verdicts: Dict[str, bool] = {}
    if expected is not None:
        for row in expected:
            verdicts[_norm_question(row['question'])] = False
    for row in results:
        number = extract_number(row.get('response') or '')
        key = _norm_question(row['question'])
        verdicts[key] = number is not None and abs(number - float(row['answer'])) <= 1e-6
    return verdicts


def _paired_counters(parent: Dict[str, bool], candidate: Dict[str, bool]) -> Dict[str, int]:
    """Row-paired movement between two eval passes.

    The key sets must be identical: with equal keys the four counters are an exhaustive,
    mutually exclusive partition of the dev set; a mismatch means one pass scored questions
    the other never saw -- refusing instead of silently dropping rows from the comparison.
    """
    if set(parent) != set(candidate):
        raise ValueError('The two eval passes covered different questions; the paired counters '
                         'would compare uneven row sets, so refusing the comparison.')
    counters = {
        'n_improvements': sum(1 for key in candidate if not parent[key] and candidate[key]),
        'n_regressions': sum(1 for key in candidate if parent[key] and not candidate[key]),
        'n_persistent_correct': sum(1 for key in candidate if parent[key] and candidate[key]),
        'n_persistent_wrong': sum(1 for key in candidate if not parent[key] and not candidate[key]),
    }
    return counters


def _drop_overlap(tasks: List[Dict[str, Any]], questions: Set[str]) -> Tuple[List[Dict[str, Any]], int]:
    """Tasks minus the ones repeating a held-out question, with the number dropped."""
    kept = [task for task in tasks if _norm_question(task['question']) not in questions]
    return kept, len(tasks) - len(kept)


def _validate_checkpoint(path: str) -> None:
    """A ledger checkpoint the loop will load must still be a complete weights directory."""
    root = Path(path)
    if not root.is_dir() or not (root / 'config.json').is_file() or not list(root.glob('*.safetensors')):
        raise ValueError(f'The ledger checkpoint {path} is missing its weights (config.json / *.safetensors); '
                         'restore the directory or start a fresh output_dir.')


def _has_optimizer_updates(checkpoint: str) -> bool:
    """Whether the checkpoint's trainer state records a completed optimizer step; a missing
    state file never blocks a checkpoint (metadata absence is not evidence of no training)."""
    state_file = Path(checkpoint) / 'trainer_state.json'
    if not state_file.is_file():
        return True
    return int(json.loads(state_file.read_text()).get('cur_step') or 0) > 0


def _parent_details(root: Path, entries: List[dict]) -> Optional[Dict[str, bool]]:
    """The parent's per-question verdicts recovered from its eval artifact; older artifacts
    without per-row questions degrade the resumed round to an unpaired comparison."""
    last_adopted = next((entry for entry in reversed(entries) if entry.get('adopted')), None)
    if last_adopted is None:
        return None
    round_index = last_adopted.get('round')
    leaf = 'eval_result.jsonl' if round_index == 0 else 'eval/eval_result.jsonl'
    results = root / f'round_{round_index:02d}' / leaf
    if not results.is_file():
        return None
    try:
        return _per_question_verdicts(read_jsonl([str(results)]))
    except (KeyError, ValueError):
        return None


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
    if distributed_config.backend == 'megatron':
        # The CLI refuses this before any processing; this repeats it for direct callers (the
        # example train.py path). run_infer loads Transformers weights into vLLM, so megatron
        # training products could never feed the next round.
        raise ValueError('swift rsi proposes and scores through run_infer, whose vLLM backend loads '
                         'Transformers weights; --backend megatron is not supported by the loop.')
    if checkpoint_config.resume_from_checkpoint:
        # Each round trains from the adopted checkpoint in its own train/ directory; honoring
        # the flag would silently override model= with the original resume point every round.
        logger.warning('checkpoint_config.resume_from_checkpoint is ignored by the rsi loop: each '
                       'round trains from the adopted checkpoint in its own train/ directory.')
    dev_rows = read_jsonl(rsi_config.rsi_dev_dataset)
    _validate_score_rows(dev_rows, 'dev')
    dev_sha256 = _dataset_sha256(dev_rows)
    test_rows = read_jsonl(rsi_config.rsi_test_dataset) if rsi_config.rsi_test_dataset else []
    if test_rows:
        _validate_score_rows(test_rows, 'test')

    from swift.dev.config import DatasetConfig
    from swift.dev.recipe.sft.run_sft import run_sft

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    ledger = root / 'rounds.jsonl'

    # The ledger is a per-round journal: a re-entry resumes from its last entry instead of
    # restarting from --model, and every round appends to it, so nothing is overwritten.
    # A fresh output_dir (no ledger) starts at round 0 from --model.
    summaries: List[dict] = []
    done, active, parent_accuracy, parent_details = 0, model_config.model, None, None
    entries: List[dict] = []
    if ledger.exists():
        # Line-by-line: one malformed line (a half-written row from an interruption) must not
        # erase the surviving entries and restart the loop from scratch.
        for line in ledger.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                logger.warning(f'Skipping a malformed ledger line: {line[:120]!r}')
                continue
            if not isinstance(entry, dict):
                logger.warning(f'Skipping a malformed ledger line (not a JSON object): {line[:120]!r}')
                continue
            entries.append(entry)
    if entries:
        if not any(entry.get('round') == 0 for entry in entries):
            # Round 0 carries the dev sha and the baseline accuracy; without it a resume would
            # re-score an already-trained checkpoint as the starting point and disorder every
            # later summary. Fail loudly instead of silently rewinding the loop.
            raise ValueError(f'The ledger {ledger} has entries but no round-0 baseline; restore '
                             'it or start from a fresh output_dir.')
        last = entries[-1]
        done = last['round']
        if last.get('adopted'):
            active = last.get('candidate_checkpoint') or last.get('checkpoint')
        else:
            active = last.get('parent_checkpoint')
        # The parent accuracy comes from the last ADOPTED entry: a rejected round's
        # candidate_dev_accuracy is the candidate's number, not the parent checkpoint's.
        for entry in reversed(entries):
            if entry.get('adopted'):
                parent_accuracy = entry.get('candidate_dev_accuracy', entry.get('dev_accuracy'))
                break
        if parent_accuracy is None:
            raise ValueError('The ledger has no adopted entry; a resume cannot establish the parent accuracy.')
        # A ledger checkpoint is about to be reloaded by the next round: fail here, not deep in
        # training, when the directory no longer holds loadable weights.
        if active != model_config.model:
            _validate_checkpoint(active)
        recorded_sha = next((entry.get('dev_sha256') for entry in entries if entry.get('round') == 0), None)
        if recorded_sha and recorded_sha != dev_sha256:
            raise ValueError('The dev dataset changed since the ledger started (sha256 mismatch); '
                             'per-round adoption numbers are not comparable across dev versions.')
        parent_details = _parent_details(root, entries)
        summaries.extend(entries[1:])
        logger.info(f'Resuming at round {done + 1} from {active} (dev accuracy {parent_accuracy:.4f}).')
    if not any(entry.get('round') == 0 for entry in entries):
        # Round 0: score the starting checkpoint, so round 1 defends an improvement against a number.
        parent_accuracy, parent_details = _score_heldout(root / 'round_00', active, dev_rows, rsi_config, model_config,
                                                         template_config, distributed_config)
        with ledger.open('a') as stream:
            stream.write(
                json.dumps(
                    {
                        'round': 0,
                        'checkpoint': active,
                        'dev_accuracy': parent_accuracy,
                        'dev_sha256': dev_sha256,
                        'adopted': True,
                        'note': 'starting checkpoint baseline',
                    },
                    ensure_ascii=False) + '\n')

    for index in range(done + 1, rsi_config.rsi_rounds + 1):
        round_dir = root / f'round_{index:02d}'
        round_dir.mkdir(parents=True, exist_ok=True)
        summary: Dict[str, Any] = {'round': index, 'parent_checkpoint': active, 'parent_dev_accuracy': parent_accuracy}

        # PROPOSE: the active checkpoint authors problems at proposal temperature.
        propose_rows = _propose(round_dir, active, rsi_config, model_config, template_config, distributed_config)
        authored = [task for row in propose_rows for task in extract_json_objects(row.get('response') or '')]
        rejection_counts: Dict[str, int] = {}
        verified: List[Dict[str, Any]] = []
        for task in authored:
            ok, reason = verify_proposal(task)
            if ok:
                verified.append(task)
            else:
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        summary['proposed'] = len(authored)
        summary['verified'] = len(verified)
        logger.info(f'[{round_dir.name}] proposed {len(authored)} problems, {len(verified)} survived verification.')

        # An authored problem that repeats a held-out question trains on the exam itself; the
        # split audit drops it before training and records the scan in splits.json as evidence.
        kept, dev_dropped = _drop_overlap(verified, {_norm_question(row['question']) for row in dev_rows})
        test_dropped = 0
        if test_rows:
            kept, test_dropped = _drop_overlap(kept, {_norm_question(row['question']) for row in test_rows})
        train_rows = to_train_rows(kept)
        audit = {
            'round': index,
            'scanned_inputs': ['propose_result.jsonl'],
            'scanned': len(verified),
            'rejections': rejection_counts,
            'dev_overlap_dropped': dev_dropped,
            'test_overlap_dropped': test_dropped,
            'trained_on': len(train_rows),
            'dev_source_sha256': dev_sha256,
        }
        (round_dir / 'splits.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
        if dev_dropped or test_dropped:
            summary['dev_overlap_dropped'] = dev_dropped
            summary['test_overlap_dropped'] = test_dropped
            logger.warning(f'[{round_dir.name}] dropped {dev_dropped} dev and {test_dropped} test overlap problem(s).')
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
            elif not _has_optimizer_updates(candidate):
                summary.update(adopted=False, reason='training left no optimizer update; the checkpoint is inert')
            else:
                candidate_accuracy, candidate_details = _score_heldout(round_dir / 'eval', candidate, dev_rows,
                                                                       rsi_config, model_config, template_config,
                                                                       distributed_config)
                adopted = candidate_accuracy >= parent_accuracy + rsi_config.rsi_min_improvement
                summary.update(
                    candidate_checkpoint=candidate,
                    candidate_dev_accuracy=candidate_accuracy,
                    adopted=adopted,
                    reason=('dev accuracy kept up with min_improvement'
                            if adopted else f'dev accuracy regressed below parent + {rsi_config.rsi_min_improvement}'))
                if parent_details is not None:
                    counters = _paired_counters(parent_details, candidate_details)
                    summary.update(
                        candidate_n_improvements=counters['n_improvements'],
                        candidate_n_regressions=counters['n_regressions'],
                        candidate_n_persistent_correct=counters['n_persistent_correct'],
                        candidate_n_persistent_wrong=counters['n_persistent_wrong'])
                if adopted:
                    active, parent_accuracy = candidate, candidate_accuracy
                    parent_details = candidate_details

        summaries.append(summary)
        with ledger.open('a') as stream:
            stream.write(json.dumps(summary, ensure_ascii=False) + '\n')
        logger.info(f'[{round_dir.name}] adopted={summary["adopted"]}: {summary.get("reason", "")}')

    final_accuracy = parent_accuracy
    if test_rows:
        # The test set never entered a per-round decision, so the final number is free of the
        # selection pressure the adoption loop put on dev.
        final_accuracy, _ = _score_heldout(root / 'final_test', active, test_rows, rsi_config, model_config,
                                           template_config, distributed_config)
    else:
        logger.warning('No rsi_test_dataset: the final number is the dev score the adoption loop '
                       'consumed; treat it as selection-biased.')
    logger.info(f'RSI loop finished; active checkpoint: {active} ({"test" if test_rows else "dev"} accuracy '
                f'{final_accuracy:.4f}). Ledger: {ledger}')
    return summaries
