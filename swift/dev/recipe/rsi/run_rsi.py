# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI run's entry: initialize the run, then hand control to the research loop.

The orchestration layer owns no research decisions. It validates the run's inputs, writes
``config.json`` (the one place the loop, the engine, and the test panel read their knobs),
seeds the checkpoint lineage, and starts the loop; from then on the selected checkpoint is
the researcher and every number it acts on is a harness-verified receipt:

    <output_dir>/
      config.json             the run's knobs (loop reads it; the researcher may read it)
      initialized.json        the lineage seed marker
      active_checkpoint.json  the selected checkpoint (generation, identity, lineage)
      selections/NNNNNNNN.json  one committed adoption record per generation
      workspace/              the researcher's files (audit scripts, review, plan, specs)
      events.jsonl            the loop's event stream (turns, step completions, adoptions)
      state.json / private_history.json  the loop's crash-safe research state
      harness_jobs/           the backend's crash-consistent job folders
      experiments/<digest>/   one frozen plan, its state.json and step receipts
      policy/                 the research engine's files (requests, responses, worker log)
      panel/genNNNNNNNN/      the controller's post-adoption test receipts

Full-parameter training only (``tuner full``): an adopted checkpoint must be a complete
weights directory the next generation can load directly, with no adapter/base pairing.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

# Same contract as worker_entry.py, on the orchestration side: the harness may ship on a branch
# ahead of the installed twinkle, so RSI_HARNESS_TWINKLE_ROOT names that checkout and its package
# dir is appended to ``twinkle.__path__`` -- submodule lookups search the ambient package first,
# so business imports stay on it and only the missing ``twinkle.harness`` falls through to the
# branch. Unset means the ambient twinkle already carries the harness (post-merge world).
_harness_root = os.environ.get('RSI_HARNESS_TWINKLE_ROOT')
if _harness_root:
    import twinkle
    _splice = str(Path(_harness_root) / 'twinkle')
    if _splice not in twinkle.__path__:
        twinkle.__path__.append(_splice)

from swift.dev.utils.logger import get_logger  # noqa: E402
from .assembly import norm_question, read_jsonl  # noqa: E402
from .checkpoints import Checkpoints  # noqa: E402

if TYPE_CHECKING:
    from swift.dev.config import (CheckpointConfig, DistributedConfig, LoggingConfig, ModelConfig, QuantizeConfig,
                                  RsiConfig, TemplateConfig, TrainConfig, TunerConfig)

logger = get_logger()


def _snapshots(model_config, template_config, train_config, distributed_config, checkpoint_config, logging_config,
               quantize_config) -> Dict[str, Dict[str, Any]]:
    """The typed Configs frozen into every step's spec: full-field ``asdict`` values plus a
    ``__explicit_fields__`` marker, so the shim's rebuild can restore which fields the holder
    actually named (see swift.dev.recipe.rsi.shim._rebuild)."""
    import dataclasses

    def snap(cfg):
        return {'__explicit_fields__': sorted(getattr(cfg, '_explicit_fields', ())), **dataclasses.asdict(cfg)}

    return {
        'model_config': snap(model_config),
        'template_config': snap(template_config),
        'train_config': snap(train_config),
        'distributed_config': snap(distributed_config),
        'checkpoint_config': snap(checkpoint_config),
        'logging_config': snap(logging_config),
        'quantize_config': snap(quantize_config),
    }


def _score_row_ok(row: Dict[str, Any]) -> bool:
    """One held-out row's contract: capability groups the adoption average, the question is the
    verdict key, the answer is what the extraction checks against."""
    answer = row.get('answer')
    return (isinstance(row.get('capability'), str) and bool(row['capability'].strip())
            and isinstance(row.get('question'), str) and bool(row['question'].strip())
            and isinstance(answer, (int, float)) and not isinstance(answer, bool) and math.isfinite(answer))


def _validate_score_rows(rows: List[Dict[str, Any]], name: str) -> None:
    """Score rows must be {"capability", "question", "answer"} with a finite numeric answer.

    ``capability`` groups the per-capability accuracies the adoption averages; the loop is
    domain-neutral and its held-out sets are multi-capability by contract.
    """
    if not rows:
        raise ValueError(f'The {name} dataset is empty; adoption has no number to defend.')
    bad = [index for index, row in enumerate(rows) if not _score_row_ok(row)]
    if bad:
        raise ValueError(f'{name.capitalize()} rows {bad} need {{"capability": <str>, "question": <str>, '
                         '"answer": <finite number>}; adoption compares against them.')
    folded = [norm_question(row['question']) for row in rows]
    if len(set(folded)) != len(folded):
        duplicates = sorted({question for question in folded if folded.count(question) > 1})
        raise ValueError(f'{name.capitalize()} questions must be unique after case/whitespace folding: '
                         f'{duplicates[:5]}; the per-question verdict keys would collide.')


def _dataset_sha256(rows: List[Dict[str, Any]]) -> str:
    """Content digest of a held-out dataset; edits to its capability, questions or answers change it."""
    import hashlib

    payload = ''.join(
        json.dumps({
            'capability': row['capability'],
            'question': row['question'],
            'answer': row['answer']
        },
                   ensure_ascii=False,
                   sort_keys=True) + '\n' for row in rows)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _run_config(snapshots: Dict[str, Dict[str, Any]], rsi_config: 'RsiConfig', dev_sha256: str,
                test_sha256: Optional[str], contracts: Path) -> Dict[str, Any]:
    """The knobs the loop, the engine, and the panel read, in one file the researcher may read.

    The train and dev datasets join ``read_roots`` automatically: the researcher audits the
    pool it trains on and the dev rows it is paired against, but nothing outside the run
    directory, the workspace, and these roots. The test set never joins ``read_roots`` -- it
    travels only through ``test_paths`` to the evaluation process, and ``sealed_paths`` names
    everything the researcher must not read (the test files and, at loop time, the final-test
    per-question artifacts). ``contracts`` names the copy frozen into the run directory -- the
    read whitelist only covers the run root, and a per-run copy keeps the contract the model
    reads identical to the one the receipts were written against.
    """
    dataset_paths = [str(Path(path).resolve()) for path in [*rsi_config.rsi_train_pool, *rsi_config.rsi_dev_dataset]]
    read_roots = sorted({*dataset_paths, *(str(Path(path).resolve()) for path in rsi_config.rsi_read_roots)})
    return {
        'max_generations': rsi_config.rsi_max_generations,
        'gpus': rsi_config.rsi_gpu_slots,
        'cpu_slots': 2,
        'read_roots': read_roots,
        'contracts': str(contracts),
        'request_file': None,
        'dev_sha256': dev_sha256,
        'test_sha256': test_sha256,
        'min_improvement': rsi_config.rsi_min_improvement,
        'min_train_rows': rsi_config.rsi_min_train_rows,
        'eval_max_new_tokens': rsi_config.rsi_eval_max_new_tokens,
        'test_paths': [str(Path(path).resolve()) for path in rsi_config.rsi_test_dataset],
        'sealed_paths': [str(Path(path).resolve()) for path in rsi_config.rsi_test_dataset],
        'test_every_generation': rsi_config.rsi_test_every_generation,
        # Operational cockpit knobs (a resume may legitimately change them): the prepare-stage
        # inner harness and the OpenAI-compatible endpoint its agent authors rows through.
        # The API key never lands here -- it travels only through RSI_DATA_API_KEY.
        'cockpit': rsi_config.rsi_cockpit,
        'data_api_base': rsi_config.rsi_data_api_base,
        'data_api_model': rsi_config.rsi_data_api_model,
        'eval_template': {
            'model_config': snapshots['model_config'],
            'template_config': snapshots['template_config'],
            'distributed_config': snapshots['distributed_config'],
            'eval_max_new_tokens': rsi_config.rsi_eval_max_new_tokens,
        },
        # The research engine runs outside the step allocation: its cards (cuda_visible_devices)
        # must not overlap the cards the harness steps claim through rsi_gpu_slots.
        'inference': {
            'cuda_visible_devices': rsi_config.rsi_cuda_visible_devices,
            'tensor_parallel_size': rsi_config.rsi_tensor_parallel_size,
            'max_model_len': rsi_config.rsi_max_model_len,
            'max_output_tokens': rsi_config.rsi_max_output_tokens,
            'temperature': rsi_config.rsi_temperature,
            'top_p': rsi_config.rsi_top_p,
            'top_k': rsi_config.rsi_top_k,
            'gpu_memory_utilization': rsi_config.rsi_gpu_memory_utilization,
            'template_options': rsi_config.rsi_template_options,
        },
    }


def run_rsi(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    rsi_config: 'RsiConfig',
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    *,
    output_dir: str = 'output',
) -> List[dict]:
    """Run the agentic research loop; the return value is the adopted lineage so far.

    Every decision the lineage records comes from receipts the harness verified: exit_code 0,
    artifact predicates and frozen inputs all held. Swapping the task domain means swapping
    the held-out sets and the pool format, not the loop.
    """
    if tuner_config is not None and getattr(tuner_config, 'tuner', 'full') not in (None, 'full'):
        raise ValueError('run_rsi trains full checkpoints only: an adopted checkpoint must be a '
                         f'complete weights directory, got tuner={tuner_config.tuner!r}.')
    if distributed_config.backend == 'megatron':
        # The CLI refuses this before any processing; this repeats it for direct callers (the
        # example train.py path). run_infer loads Transformers weights into vLLM, so megatron
        # training products could never feed the next generation.
        raise ValueError('swift rsi proposes and scores through run_infer, whose vLLM backend loads '
                         'Transformers weights; --backend megatron is not supported by the loop.')
    if checkpoint_config.resume_from_checkpoint:
        logger.warning('checkpoint_config.resume_from_checkpoint is ignored by the rsi loop: the '
                       'training specs the researcher writes name the adopted checkpoint themselves.')
    if rsi_config.rsi_cuda_visible_devices and rsi_config.rsi_gpu_slots > 1:
        logger.info('The research engine runs on its own cards (%s); harness steps claim %d slot(s) '
                    'independently.', rsi_config.rsi_cuda_visible_devices, rsi_config.rsi_gpu_slots)

    dev_rows = read_jsonl(rsi_config.rsi_dev_dataset)
    _validate_score_rows(dev_rows, 'dev')
    dev_sha256 = _dataset_sha256(dev_rows)
    test_rows = read_jsonl(rsi_config.rsi_test_dataset) if rsi_config.rsi_test_dataset else []
    test_sha256 = _dataset_sha256(test_rows) if test_rows else None
    if test_rows:
        _validate_score_rows(test_rows, 'test')
    pool_rows = read_jsonl(rsi_config.rsi_train_pool)
    if not pool_rows:
        raise ValueError('The training pool is empty; the loop reshapes a pool, it does not author one.')
    missing_source = [
        index for index, row in enumerate(pool_rows)
        if not isinstance(row.get('source'), str) or not row['source'].strip()
    ]
    if missing_source:
        raise ValueError(f'Training pool rows {missing_source} need a nonempty "source" field; the audit '
                         'and every prepare action key on it.')

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Freeze the contract into the run directory before anything reads config.json: the
    # read whitelist covers the run root (not this repository), so the loop can only reach
    # the contract through this copy, and a resume keeps the version its receipts were
    # written against instead of silently migrating to the recipe's latest text.
    contracts = root / 'contracts.txt'
    if not contracts.exists():
        contracts.write_text((Path(__file__).resolve().parent / 'contracts.txt').read_text())
    checkpoints = Checkpoints(root)

    if (root / 'initialized.json').exists():
        # Resume: the committed selection under selections/ is authoritative -- a run that
        # ended on a rejected experiment resumes from the adopted checkpoint before it,
        # never from --model (no base fallback).
        previous = json.loads((root / 'config.json').read_text()) if (root / 'config.json').exists() else {}
        for name, sha in (('dev_sha256', dev_sha256), ('test_sha256', test_sha256)):
            if previous.get(name) and previous[name] != sha:
                raise ValueError(f'The {name[:-4]} dataset changed since the run started (sha256 mismatch); '
                                 'adoption numbers are not comparable across dataset versions.')
        active = checkpoints.load()
        logger.info('Resuming generation %d from %s.', active['generation'], active['checkpoint'])
    else:
        checkpoints.initialize(model_config.model)
        logger.info('Initialized generation 0 at %s.', model_config.model)
    # Config knobs (sampling, panel, slots) stay operational: a resume may legitimately change
    # them. Only the dataset digests above are frozen, and they were checked before the rewrite.
    (root / 'config.json').write_text(
        json.dumps(
            _run_config(
                _snapshots(model_config, template_config, train_config, distributed_config, checkpoint_config,
                           logging_config, quantize_config), rsi_config, dev_sha256, test_sha256, contracts),
            ensure_ascii=False,
            indent=2) + '\n')

    from swift.dev.recipe.rsi.backend import SwiftBackend
    from swift.dev.recipe.rsi.loop import ResearchLoop
    from swift.dev.recipe.rsi.policy import ResearchPolicy

    loop = ResearchLoop(root, ResearchPolicy(root), SwiftBackend(root, rsi_config.rsi_gpu_slots))
    loop.run(max_turns=rsi_config.rsi_max_turns)
    active = checkpoints.load()
    logger.info('Run stopped at generation %d (checkpoint %s); %d adoption(s) recorded.', active['generation'],
                active['checkpoint'], len(active['lineage']))
    return active['lineage']
