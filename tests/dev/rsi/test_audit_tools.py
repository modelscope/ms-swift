# Copyright (c) ModelScope Contributors. All rights reserved.
"""Selection and prepare defenses on the audit tools: eval receipts are bound to their
models, and training coverage is counted before any weighting."""
import json
import pytest
from twinkle.harness.engine import atomic_json, file_sha, read_json

from swift.dev.recipe.rsi import audit_tools


def receipt(path, model, value, questions, role='independent_dev', status='succeeded'):
    payload = {
        'status': status,
        'model': model,
        'evaluation_role': role,
        'scores': {
            'math': {
                'value': value,
                'metric': 'accuracy',
                'n': len(questions)
            }
        },
        'per_question': questions
    }
    atomic_json(path, payload)
    return str(path)


def spec(tmp_path, parent, candidate, out_name='selection.json'):
    return {
        'parent_receipt': parent,
        'candidate_receipts': [candidate],
        'min_improvement': 0.0,
        'out_path': str(tmp_path / out_name),
        'parent_model': 'parent',
    }


def test_select_binds_the_parent_receipt_it_paired_against(tmp_path):
    parent = receipt(tmp_path / 'p.json', 'parent', .5, {'q1': True, 'q2': False})
    candidate = receipt(tmp_path / 'c.json', 'candidate', 1.0, {'q1': True, 'q2': True})
    audit_tools._select(spec(tmp_path, parent, candidate))
    selection = read_json(tmp_path / 'selection.json')
    assert selection['accepted'] is True
    assert selection['parent_receipt'] == parent
    assert selection['parent_receipt_sha256'] == file_sha(parent)


@pytest.mark.parametrize('mutation', ['model', 'status', 'role'])
def test_select_refuses_a_foreign_parent_receipt(tmp_path, mutation):
    overrides = {'model': 'some-other-model', 'status': 'failed', 'role': 'final_test'}
    parent = receipt(tmp_path / 'p.json', 'parent', .5, {'q1': True, 'q2': False})
    payload = read_json(parent)
    payload['model' if mutation == 'model' else 'evaluation_role' if mutation == 'role' else 'status'] = (
        overrides[mutation])
    atomic_json(parent, payload)
    candidate = receipt(tmp_path / 'c.json', 'candidate', 1.0, {'q1': True, 'q2': True})
    with pytest.raises(ValueError, match='parent receipt'):
        audit_tools._select(spec(tmp_path, parent, candidate))


def test_select_refuses_a_candidate_that_is_not_a_dev_pass(tmp_path):
    parent = receipt(tmp_path / 'p.json', 'parent', .5, {'q1': True, 'q2': False})
    candidate = receipt(tmp_path / 'c.json', 'candidate', 1.0, {'q1': True, 'q2': True}, role='final_test')
    with pytest.raises(ValueError, match='independent-dev pass'):
        audit_tools._select(spec(tmp_path, parent, candidate))


@pytest.mark.parametrize('bad', [-1.0, '0.1', None])
def test_select_refuses_an_invalid_min_improvement(tmp_path, bad):
    parent = receipt(tmp_path / 'p.json', 'parent', .5, {'q1': True, 'q2': False})
    candidate = receipt(tmp_path / 'c.json', 'candidate', 1.0, {'q1': True, 'q2': True})
    payload = spec(tmp_path, parent, candidate)
    payload['min_improvement'] = bad
    with pytest.raises(ValueError, match='min_improvement'):
        audit_tools._select(payload)


def prepare_spec(tmp_path, pool_rows, min_rows=4, dev_question=None, test_question=None):
    pool = tmp_path / 'pool.jsonl'
    pool.write_text(''.join(
        json.dumps({
            'messages': [{
                'role': 'user',
                'content': question
            }],
            'source': 'fixture'
        }) + '\n' for question in pool_rows))
    dev = tmp_path / 'dev.jsonl'
    dev.write_text(json.dumps({'capability': 'math', 'question': dev_question or 'dev question', 'answer': 1}) + '\n')
    test = tmp_path / 'test.jsonl'
    test.write_text(
        json.dumps({
            'capability': 'math',
            'question': test_question or 'test question',
            'answer': 1
        }) + '\n')
    return {
        'pool_path': str(pool),
        'actions': [],
        'seed': 0,
        'dev_paths': [str(dev)],
        'test_paths': [str(test)],
        'out_pool': str(tmp_path / 'out.jsonl'),
        'out_splits': str(tmp_path / 'splits.json'),
        'round': 0,
        'reason': 'fixture',
        'min_rows': min_rows,
    }


def test_prepare_requires_unique_question_coverage_under_weighting(tmp_path):
    payload = prepare_spec(tmp_path, ['only question'])
    payload['actions'] = [{'op': 'duplicate', 'factor': 4}]
    with pytest.raises(ValueError, match='unique question'):
        audit_tools._prepare(payload)


def test_prepare_passes_a_weighted_pool_that_still_covers_enough_questions(tmp_path):
    payload = prepare_spec(tmp_path, ['q1', 'q2', 'q3', 'q4'])
    payload['actions'] = [{'op': 'duplicate', 'factor': 2}]
    audit_tools._prepare(payload)
    audit = read_json(tmp_path / 'splits.json')
    assert audit['trained_on'] == 8
    assert audit['trained_unique'] == 4


def test_prepare_drops_dev_and_test_overlaps_and_reports_them(tmp_path):
    payload = prepare_spec(
        tmp_path, ['shared dev', 'shared test', 'clean'],
        min_rows=1,
        dev_question='shared dev',
        test_question='shared test')
    audit_tools._prepare(payload)
    audit = read_json(tmp_path / 'splits.json')
    assert audit['dev_overlap_dropped'] == 1 and audit['test_overlap_dropped'] == 1
    assert audit['trained_on'] == 1
