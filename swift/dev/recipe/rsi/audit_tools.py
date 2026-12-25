# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI loop's CPU steps: pool audit, proposal application, selection, and reporting.

These run as harness CPU steps (``python audit_tools.py <action> <spec.json>``), so every
number the adoption reads is a receipt the harness verified. The pure functions here
(``paired_counts``, the pool audit helpers) are also what the researcher's workspace
scripts may import or reimplement: the loop never forces which it uses, only that every
number a review or adoption reads comes from a receipt the harness verified.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# prepare/select run as step scripts (``python audit_tools.py <action> <spec>``), which skips
# the package __init__ that splices the harness branch into ``twinkle.__path__`` -- repeat the
# worker_entry guard here so the digest import below resolves the same way it does for modules
# imported through the package.
_extra = os.environ.get('RSI_HARNESS_TWINKLE_ROOT')
if _extra:
    import twinkle
    _splice = str(Path(_extra) / 'twinkle')
    if _splice not in twinkle.__path__:
        twinkle.__path__.append(_splice)

from twinkle.harness.engine import digest, file_sha  # noqa: E402

ACTION_OPS = ('resample', 'filter_regex', 'duplicate')


def read_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def pool_question(row: Dict[str, Any]) -> str:
    """The pool row's question: the first user turn's content."""
    return next(message['content'] for message in row['messages'] if message['role'] == 'user')


def row_text(row: Dict[str, Any]) -> str:
    """Every turn's content: what a content filter can match on."""
    return '\n'.join(message['content'] for message in row['messages'])


def source_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        source = str(row.get('source'))
        counts[source] = counts.get(source, 0) + 1
    return counts


def apply_actions(rows: List[Dict[str, Any]], actions: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """The proposal's actions applied to pool rows, deterministically.

    ``seed`` is fixed per plan so the orchestration-layer preview and the prepare step's
    execution see the same pool; resampling draws from ``random.Random(seed)``.
    """
    rng = random.Random(seed)
    rows = list(rows)
    for action in actions:
        source = action.get('source')
        matched = [row for row in rows if source is None or row.get('source') == source]
        others = [row for row in rows if not (source is None or row.get('source') == source)]
        op = action['op']
        if op == 'resample':
            keep = round(len(matched) * float(action['keep_ratio']))
            matched = rng.sample(matched, min(keep, len(matched)))
        elif op == 'filter_regex':
            pattern = re.compile(action['pattern'])
            invert = bool(action.get('invert', False))
            matched = [row for row in matched if bool(pattern.search(row_text(row))) != invert]
        elif op == 'duplicate':
            matched = matched * int(action['factor'])
        else:
            raise ValueError(f'unknown action op {op!r}')
        rows = others + matched
        rng.shuffle(rows)
    return rows


def validate_proposal(proposal: Any, sources: List[str]) -> Tuple[List[Dict[str, Any]], str]:
    """Schema-check the model's proposed actions; a malformed proposal raises, it is never coerced.

    An empty actions list is a legal proposal: the model may conclude the pool needs no change
    this round, and the orchestration layer records that as a rejected round without a plan.
    """
    if not isinstance(proposal, dict):
        raise ValueError(f'the proposal must be a JSON object, got {type(proposal).__name__}')
    actions = proposal.get('actions')
    if not isinstance(actions, list):
        raise ValueError('the proposal needs an "actions" list')
    for index, action in enumerate(actions):
        if not isinstance(action, dict) or action.get('op') not in ACTION_OPS:
            raise ValueError(f'action {index}: op must be one of {ACTION_OPS}')
        source = action.get('source')
        if action['op'] in ('resample', 'duplicate') and (not isinstance(source, str) or source not in sources):
            raise ValueError(f'action {index}: {action["op"]} needs "source" among {sources}')
        if action['op'] == 'resample':
            ratio = action.get('keep_ratio')
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.0 <= ratio <= 1.0:
                raise ValueError(f'action {index}: keep_ratio must be within [0, 1]')
        elif action['op'] == 'filter_regex':
            pattern = action.get('pattern')
            if not isinstance(pattern, str) or not pattern:
                raise ValueError(f'action {index}: filter_regex needs a nonempty "pattern"')
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f'action {index}: pattern rejected: {exc}') from exc
            if not isinstance(action.get('invert', False), bool):
                raise ValueError(f'action {index}: invert must be a boolean')
        else:
            factor = action.get('factor')
            if isinstance(factor, bool) or not isinstance(factor, int) or not 1 <= factor <= 10:
                raise ValueError(f'action {index}: duplicate needs an integer "factor" within [1, 10]')
    reason = proposal.get('reason')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('the proposal needs a nonempty "reason" the run can record')
    return actions, reason


def audit_pool(pool_path: str,
               dev_rows: List[Dict[str, Any]],
               test_rows: List[Dict[str, Any]],
               model: str,
               previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The audit the researcher model reads before proposing: per-source composition with the
    supervised-token share, and a held-out overlap prescan. No model output enters this file.

    The supervised share counts the assistant turns through the model's tokenizer -- an
    approximation of what SFT actually trains on (a template-masked count would need the full
    template pipeline), and the number the trajectory case's 93.76% finding corresponds to.
    """
    from swift.dev.recipe.rsi.assembly import norm_question, read_jsonl

    rows = read_jsonl([pool_path])
    sources = source_counts(rows)
    tokens = _supervision_tokens(rows, model)
    composition = {}
    for source, count in sorted(sources.items()):
        composition[source] = {
            'rows': count,
            'row_ratio': count / len(rows),
            'supervision_tokens': tokens[source],
            'supervision_ratio': tokens[source] / max(1, sum(tokens.values())),
        }
    dev_questions = {norm_question(row['question']) for row in dev_rows}
    test_questions = {norm_question(row['question']) for row in test_rows}
    overlap = {
        'dev': sum(1 for row in rows if norm_question(pool_question(row)) in dev_questions),
        'test': sum(1 for row in rows if norm_question(pool_question(row)) in test_questions),
    }
    audit = {
        'pool_path':
        pool_path,
        'total_rows':
        len(rows),
        'sources':
        composition,
        'heldout_overlap':
        overlap,
        'note':
        'supervision_tokens counts assistant-turn text through the model tokenizer; '
        'a template-masked count would differ by the chat wrapper tokens.',
    }
    if previous:
        audit['previous_round'] = previous
    return audit


def _supervision_tokens(rows: List[Dict[str, Any]], model: str) -> Dict[str, int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    tokens: Dict[str, int] = {}
    for row in rows:
        source = str(row.get('source'))
        tokens[source] = tokens.get(source, 0) + sum(
            len(tokenizer.encode(message['content'])) for message in row['messages'] if message['role'] == 'assistant')
    return tokens


def macro_accuracy(scores: Dict[str, Dict[str, Any]]) -> float:
    """The equal-weight mean over capabilities: the one number adoption defends."""
    values = [score['value'] for score in scores.values()]
    if not values:
        raise ValueError('no capability scores to average')
    return sum(values) / len(values)


def paired_counters(parent: Dict[str, bool], candidate: Dict[str, bool]) -> Dict[str, int]:
    """Row-paired movement between two eval passes.

    The key sets must be identical: with equal keys the four counters are an exhaustive,
    mutually exclusive partition of the dev set; a mismatch means one pass scored questions
    the other never saw -- refusing instead of silently dropping rows from the comparison.
    """
    if set(parent) != set(candidate):
        raise ValueError('The two eval passes covered different questions; the paired counters '
                         'would compare uneven row sets, so refusing the comparison.')
    return {
        'n_improvements': sum(1 for key in candidate if not parent[key] and candidate[key]),
        'n_regressions': sum(1 for key in candidate if parent[key] and not candidate[key]),
        'n_persistent_correct': sum(1 for key in candidate if parent[key] and candidate[key]),
        'n_persistent_wrong': sum(1 for key in candidate if not parent[key] and not candidate[key]),
    }


def paired_counts(parent_verdicts: Dict[str, bool], candidate_verdicts: Dict[str, bool]) -> Dict[str, Any]:
    """Paired movement as one case-audit row: the four counters plus ``n_matched``.

    The same pure function backs the researcher's audit script and any select script, so a
    review's case_audit numbers are reproducible from two verdict receipts alone; the key
    names match what ``validate_review`` recomputes (``n_persistent_errors`` is the
    both-wrong cell). Accuracy is deliberately absent -- it is derived, and the review
    recomputes it from these counters against the measured ones.
    """
    counters = paired_counters(parent_verdicts, candidate_verdicts)
    return {
        'n_matched': sum(counters.values()),
        'n_regressions': counters['n_regressions'],
        'n_improvements': counters['n_improvements'],
        'n_persistent_errors': counters['n_persistent_wrong'],
        'n_persistent_correct': counters['n_persistent_correct'],
    }


def _prepare(spec: Dict[str, Any]) -> None:
    """Prepare step: apply the proposal's actions to the frozen pool and write the split audit.

    The result IS the audit (``splits.json``), so the harness's artifact checks gate training on
    the audited pool size, and the audit that survives is the one the harness verified.
    """
    from swift.dev.recipe.rsi.assembly import norm_question, read_jsonl

    rows = read_jsonl([spec['pool_path']])
    before = source_counts(rows)
    rows = apply_actions(rows, spec['actions'], spec['seed'])
    dev_questions = {norm_question(row['question']) for row in read_jsonl(spec['dev_paths'])}
    test_questions = {norm_question(row['question']) for row in read_jsonl(spec['test_paths'])}
    dev_dropped = 0
    test_dropped = 0
    kept: List[Dict[str, Any]] = []
    for row in rows:
        question = norm_question(pool_question(row))
        if question in dev_questions:
            dev_dropped += 1
        elif question in test_questions:
            test_dropped += 1
        else:
            kept.append(row)
    # Coverage is counted before any weighting: duplicate does not widen it.
    trained_unique = len({norm_question(pool_question(row)) for row in kept})
    audit = {
        'round': spec['round'],
        'pool_path': spec['pool_path'],
        'applied_actions': spec['actions'],
        'before': before,
        'after': source_counts(rows),
        'trained': source_counts(kept),
        'scanned': len(rows),
        'dev_overlap_dropped': dev_dropped,
        'test_overlap_dropped': test_dropped,
        'trained_on': len(kept),
        'trained_unique': trained_unique,
        'proposal_reason': spec['reason'],
    }
    # The source field stays out of the training rows: it is loop bookkeeping, not a dataset
    # column, and the trainer reads the messages shape only. The pool is data, not a receipt:
    # it leaves as one JSON object per line (jsonl), the format every downstream reader parses.
    from swift.dev.recipe.rsi.assembly import write_jsonl

    write_jsonl(Path(spec['out_pool']), [{'messages': row['messages']} for row in kept])
    write_splits(spec['out_splits'], audit)
    if len(kept) < spec['min_rows'] or trained_unique < spec['min_rows']:
        raise ValueError(f'the prepared pool has {len(kept)} row(s) over {trained_unique} unique question(s), '
                         f'below rsi_min_train_rows={spec["min_rows"]}; the round would fit noise instead '
                         'of signal (repeats do not widen coverage).')


def write_splits(path: str, payload: Any) -> None:
    """Atomic JSON write shared by every CPU step's receipt."""
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _select(spec: Dict[str, Any]) -> None:
    """Select step: pick the best candidate receipt, pair it against the parent's pass, and
    decide adoption. The receipt carries ``decided`` (what the harness's decision predicate
    gates on) and ``accepted`` (what the orchestration ledger reads) as separate fields --
    a REJECTED round is a business outcome, not a failed plan step. ``dev_receipt`` names
    the winning candidate's receipt path, so an adoption handoff can re-read what was scored."""
    parent = read_json(spec['parent_receipt'])
    if parent.get('status') != 'succeeded':
        raise ValueError('the parent receipt is not a succeeded eval pass; refusing to pair against it.')
    if parent.get('evaluation_role') != 'independent_dev':
        raise ValueError('the parent receipt is not an independent-dev pass; refusing to pair against it.')
    if parent.get('model') != spec['parent_model']:
        raise ValueError(f"the parent receipt scored {parent.get('model')!r}, not the declared "
                         f"{spec['parent_model']!r}; refusing to pair scores across models.")
    paths = spec['candidate_receipts']
    candidates = [read_json(path) for path in paths]
    for path, receipt in zip(paths, candidates):
        if receipt.get('status') != 'succeeded' or receipt.get('evaluation_role') != 'independent_dev':
            raise ValueError(f'candidate receipt {path} is not a succeeded independent-dev pass; '
                             'refusing to select from it.')
    best_index = max(range(len(candidates)), key=lambda index: macro_accuracy(candidates[index]['scores']))
    best = candidates[best_index]
    counters = paired_counters(parent['per_question'], best['per_question'])
    total = len(parent['per_question'])
    if sum(counters.values()) != total:
        raise ValueError(f'the paired counters sum to {sum(counters.values())}, not the {total} paired '
                         'questions; the four counters must partition the dev set (E1).')
    capabilities = sorted(set(parent['scores']) | set(best['scores']))
    if any(cap not in parent['scores'] or cap not in best['scores'] for cap in capabilities):
        raise ValueError('the two eval passes scored different capability sets; refusing the comparison.')
    parent_score = macro_accuracy(parent['scores'])
    candidate_score = macro_accuracy(best['scores'])
    min_improvement = spec['min_improvement']
    if type(min_improvement) not in (int, float) or min_improvement < 0:
        raise ValueError('the select spec needs a non-negative numeric "min_improvement" '
                         '(copy it from config.json); it is the adoption bar this run was '
                         'configured with.')
    accepted = candidate_score >= parent_score + min_improvement
    write_splits(
        spec['out_path'], {
            'decided': True,
            'accepted': accepted,
            'selected': best['model'] if accepted else spec['parent_model'],
            'parent_model': spec['parent_model'],
            'parent_score': parent_score,
            'candidate_score': candidate_score,
            'paired': {
                **counters, 'total': total
            },
            'per_capability': {
                cap: {
                    'parent': parent['scores'][cap],
                    'candidate': best['scores'][cap]
                }
                for cap in capabilities
            },
            'dev_sha256': digest(best),
            'parent_receipt': spec['parent_receipt'],
            'parent_receipt_sha256': file_sha(spec['parent_receipt']),
            'dev_receipt': paths[best_index],
            'metric': 'macro_accuracy',
        })


def _report(spec: Dict[str, Any]) -> None:
    """Report step: the round summary the orchestration ledger appends, assembled from receipts
    the harness already verified -- the ledger row is a copy of verified numbers, never new math."""
    selection = read_json(spec['select_receipt'])
    summary = {
        'round': spec['round'],
        'parent_checkpoint': selection['parent_model'],
        'parent_dev_accuracy': selection['parent_score'],
        'candidate_dev_accuracy': selection['candidate_score'],
        'adopted': selection['accepted'],
        'paired': selection['paired'],
        'per_capability': selection['per_capability'],
        'dev_sha256': selection['dev_sha256'],
        'metric': selection['metric'],
    }
    if selection['accepted']:
        summary['candidate_checkpoint'] = selection['selected']
    else:
        summary['reason'] = (f'dev accuracy {selection["candidate_score"]:.4f} did not improve on the '
                             f'parent\'s {selection["parent_score"]:.4f} by min_improvement '
                             f'{spec["min_improvement"]}')
    write_splits(spec['out_path'], summary)


def _main() -> None:
    action, spec_path = sys.argv[1], sys.argv[2]
    spec = read_json(spec_path)
    {'prepare': _prepare, 'select': _select, 'report': _report}[action](spec)


if __name__ == '__main__':
    _main()
