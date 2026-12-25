# Copyright (c) ModelScope Contributors. All rights reserved.
"""Review recomputation semantics mirrored from twinkle #443's test_review, plus the
swift-side locks the real run added: the verdicts source lock, the paired full-set lock
and the generation-0 self-pairing rule."""
import json
import pytest
from pathlib import Path
from twinkle.harness.engine import atomic_json, file_sha

from swift.dev.recipe.rsi.review import validate_review

QUESTIONS = [('q1', True, False), ('q2', False, True), ('q3', False, True), ('q4', True, True)]


def jsonl(path, rows):
    """The verdicts file is line-delimited JSON: the review re-parses it line by line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return {'path': str(path), 'sha256': file_sha(path)}


def verdicts_ref(data_root):
    return jsonl(data_root / 'parent_verdicts.jsonl', [{'question': q, 'ok': ok} for q, ok, _ in QUESTIONS])


@pytest.fixture
def review(tmp_path):
    data_root = tmp_path / 'data'
    verdicts = verdicts_ref(data_root)

    def write(name, value):
        path = tmp_path / name
        atomic_json(path, value)
        return {'path': str(path), 'sha256': file_sha(path)}

    source = write('input.json', {'rows': 4})
    manifest = write('encoded.json', {'train': {'n_encoded': 4, 'supervised_tokens': 20}})
    row = {
        'n_regressions': 1,
        'n_improvements': 2,
        'n_persistent_errors': 0,
        'n_persistent_correct': 1,
        'n_matched': 4,
        'PARENT': .5,
        'SFT': .75,
        'scanned_inputs': [verdicts],
        'per_question': [{
            'question': q,
            'parent_ok': parent,
            'sft_ok': sft
        } for q, parent, sft in QUESTIONS]
    }
    cases = write('cases.json', {'model': 'selected', 'datasets': {'task': row}})
    tokens = write(
        'tokens.json', {
            'method': 'encoded_labels_mask',
            'encoding_manifest': manifest,
            'sources': [{
                'encoded_rows': 4,
                'supervised_tokens': 20
            }]
        })
    splits = write('splits.json', {
        'passed': True,
        'scanned_inputs': [source],
        'train_dev_overlap': 0,
        'train_test_overlap': 0,
        'dev_test_overlap': 0
    })
    path = tmp_path / 'review.json'
    value = {
        'researcher_checkpoint': 'selected',
        'findings': ['One regression and two recoveries.'],
        'proposed_changes': ['Resample the pool toward the weak capability.'],
        'inputs': [source],
        'case_audit': cases,
        'supervision_audit': tokens,
        'split_audit': splits
    }
    atomic_json(path, value)
    artifacts = {x['path']: x['sha256'] for x in (cases, tokens, splits)}
    return path, value, artifacts, write, data_root


def test_review_checks_executed_cases_and_true_supervision(review):
    path, _, artifacts, _, data_root = review
    result = validate_review(path, 'selected', artifacts, data_roots=[str(data_root)])
    assert result['sha256'] == file_sha(path)
    with pytest.raises(ValueError, match='CPU'):
        validate_review(path, 'selected', {}, data_roots=[str(data_root)])
    with pytest.raises(ValueError, match='selected'):
        validate_review(path, 'base', artifacts, data_roots=[str(data_root)])


@pytest.mark.parametrize('bad', ['case_count', 'case_accuracy', 'char_estimate', 'token_total', 'split_overlap'])
def test_review_rejects_unmeasured_or_inconsistent_evidence(review, bad):
    path, value, artifacts, write, data_root = review
    key = 'case_audit' if bad.startswith('case') else 'split_audit' if bad == 'split_overlap' else 'supervision_audit'
    ref = value[key]
    data = json.loads(Path(ref['path']).read_text())
    if bad == 'case_count':
        data['datasets']['task']['n_matched'] = 99
    if bad == 'case_accuracy':
        data['datasets']['task']['SFT'] = .99
    if bad == 'char_estimate':
        data['method'] = 'chars_divided_by_four'
    if bad == 'token_total':
        data['sources'][0]['supervised_tokens'] = 10
    if bad == 'split_overlap':
        data['train_test_overlap'] = 1
    value[key] = write(Path(ref['path']).name, data)
    artifacts[ref['path']] = value[key]['sha256']
    atomic_json(path, value)
    with pytest.raises(ValueError):
        validate_review(path, 'selected', artifacts, data_roots=[str(data_root)])


@pytest.mark.parametrize('lock', ['verdicts_source', 'paired_fullset', 'generation_zero'])
def test_review_enforces_the_verdict_source_full_set_and_self_pairing_locks(review, lock, tmp_path):
    path, value, artifacts, write, data_root = review
    cases = json.loads(Path(value['case_audit']['path']).read_text())
    row = cases['datasets']['task']
    if lock == 'verdicts_source':
        # The verdicts file moved into the workspace: the researcher judging its own work.
        row['scanned_inputs'] = [
            jsonl(tmp_path / 'own_verdicts.jsonl', [{
                'question': q,
                'ok': ok
            } for q, ok, _ in QUESTIONS])
        ]
    if lock == 'paired_fullset':
        # The verdicts file grew a row the pairing never declared: n_matched must equal the
        # frozen judgment's row count exactly, in both directions. It sits inside the data
        # root, so the source lock does not mask the pairing lock being tested here.
        row['scanned_inputs'] = [
            jsonl(data_root / 'grown_verdicts.jsonl', [{
                'question': q,
                'ok': ok
            } for q, ok, _ in QUESTIONS] + [{
                'question': 'phantom',
                'ok': False
            }])
        ]
    if lock == 'generation_zero':
        # generation 0 pairs the checkpoint against itself: flipping one per-question
        # outcome and re-deriving every count and accuracy consistently still cannot pass
        # -- the frozen verdict is the authority, so only the self-pairing rule catches it.
        row['per_question'][0]['sft_ok'] = True
        row['n_regressions'] = 0
        row['n_persistent_correct'] = 2
        row['SFT'] = 1.0
    value['case_audit'] = write('cases.json', cases)
    artifacts[value['case_audit']['path']] = value['case_audit']['sha256']
    atomic_json(path, value)
    if lock == 'verdicts_source':
        with pytest.raises(ValueError, match='read_roots'):
            validate_review(path, 'selected', artifacts, data_roots=[str(tmp_path / 'nowhere')])
    else:
        kwargs = {} if lock == 'paired_fullset' else {'generation': 0}
        with pytest.raises(ValueError):
            validate_review(path, 'selected', artifacts, data_roots=[str(data_root)], **kwargs)
