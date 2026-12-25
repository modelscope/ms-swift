# Copyright (c) ModelScope Contributors. All rights reserved.
"""Lineage semantics mirrored from twinkle #443's test_checkpoints, on the swift module."""
import json
import pytest
from pathlib import Path
from twinkle.harness.engine import atomic_json, digest, file_sha, read_json

from swift.dev.recipe.rsi.checkpoints import Checkpoints


def model(path):
    path.mkdir(parents=True)
    atomic_json(path / 'config.json', {'architectures': ['FixtureModel']})
    (path / 'model.safetensors').write_bytes(b'fixture weights')
    return str(path.resolve())


def results(parent, candidate, tmp_path):
    training = {
        'status': 'succeeded',
        'mode': 'sft',
        'parent_model': parent,
        'checkpoint': candidate,
        'optimizer_updates': 3
    }
    dev = {
        'status': 'succeeded',
        'evaluation_role': 'independent_dev',
        'model': candidate,
        'scores': {
            'task': {
                'value': .8,
                'metric': 'accuracy',
                'n': 10
            }
        }
    }
    receipt = tmp_path / 'parent_receipt.json'
    atomic_json(receipt, {'status': 'succeeded', 'evaluation_role': 'independent_dev', 'model': parent})
    selection = {
        'accepted': True,
        'selected': candidate,
        'parent_model': parent,
        'dev_sha256': digest(dev),
        'parent_receipt': str(receipt),
        'parent_receipt_sha256': file_sha(receipt)
    }
    return training, dev, selection


def test_adopted_model_survives_resume_and_stale_pointer(tmp_path):
    store = Checkpoints(tmp_path / 'run')
    base, candidate = model(tmp_path / 'base'), model(tmp_path / 'trained')
    initial = store.initialize(base)
    store.adopt(candidate, base, *results(base, candidate, tmp_path), {})
    atomic_json(store.path, initial)  # Crash restored an old pointer.
    resumed = Checkpoints(store.root).load()
    assert resumed['checkpoint'] == candidate
    assert resumed['generation'] == 1
    assert json.loads(store.path.read_text()) == resumed


def test_missing_selection_never_reinitializes_to_base(tmp_path):
    store = Checkpoints(tmp_path / 'run')
    base = model(tmp_path / 'base')
    store.initialize(base)
    store.path.unlink()
    with pytest.raises(FileNotFoundError):
        store.load()
    with pytest.raises(ValueError, match='resume'):
        store.initialize(base)


@pytest.mark.parametrize('mutation',
                         ['zero_updates', 'wrong_parent', 'test_selection', 'loss_selection', 'unbound_selection'])
def test_adoption_requires_actual_trained_dev_selected_model(tmp_path, mutation):
    store = Checkpoints(tmp_path / 'run')
    base = model(tmp_path / 'base')
    candidate = model(tmp_path / 'trained')
    store.initialize(base)
    training, dev, selection = results(base, candidate, tmp_path)
    if mutation == 'zero_updates':
        training['optimizer_updates'] = 0
    if mutation == 'wrong_parent':
        training['parent_model'] = candidate
    if mutation == 'test_selection':
        dev['evaluation_role'] = 'final_test'
    if mutation == 'loss_selection':
        dev['scores']['task']['metric'] = 'loss'
    if mutation == 'unbound_selection':
        selection['dev_sha256'] = 'wrong'
    with pytest.raises(ValueError):
        store.adopt(candidate, base, training, dev, selection, {})
    assert store.load()['checkpoint'] == base


def test_incomplete_or_modified_weights_are_rejected(tmp_path):
    store = Checkpoints(tmp_path / 'run')
    base = model(tmp_path / 'base')
    store.initialize(base)
    (Path(base) / 'model.safetensors').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='changed'):
        store.load()
    broken = tmp_path / 'broken'
    broken.mkdir()
    atomic_json(broken / 'config.json', {})
    atomic_json(broken / 'model.safetensors.index.json', {'weight_map': {'tensor': 'missing.safetensors'}})
    with pytest.raises(ValueError, match='incomplete'):
        Checkpoints(tmp_path / 'second').initialize(broken)


def per_question(rows):
    return {f'q{i}': {'parent_ok': parent, 'sft_ok': sft} for i, (parent, sft) in enumerate(rows)}


def handoff(tmp_path, scores=.75, rows=((True, False), (False, True), (True, True), (False, False))):
    store = Checkpoints(tmp_path / 'run')
    base, pick, delivered = model(tmp_path / 'base'), model(tmp_path / 'pick'), model(tmp_path / 'delivered')
    store.initialize(base)
    training = {
        'status': 'succeeded',
        'mode': 'sft',
        'parent_model': base,
        'checkpoint': pick,
        'candidates': [pick, delivered],
        'optimizer_updates': 3
    }
    questions = per_question([(True, False), (False, True), (True, True), (False, False)])
    pick_dev = {
        'status': 'succeeded',
        'evaluation_role': 'independent_dev',
        'model': pick,
        'scores': {
            'task': {
                'value': .5,
                'metric': 'accuracy',
                'n': 4
            }
        },
        'per_question': questions
    }
    dev_path = tmp_path / 'pick_dev.json'
    atomic_json(dev_path, pick_dev)
    receipt = tmp_path / 'parent_receipt.json'
    atomic_json(receipt, {'status': 'succeeded', 'evaluation_role': 'independent_dev', 'model': base})
    selection = {
        'accepted': True,
        'selected': pick,
        'parent_model': base,
        'dev_receipt': str(dev_path),
        'dev_sha256': digest(read_json(dev_path)),
        'parent_receipt': str(receipt),
        'parent_receipt_sha256': file_sha(receipt)
    }
    delivered_dev = {
        'status': 'succeeded',
        'evaluation_role': 'independent_dev',
        'model': delivered,
        'scores': {
            'task': {
                'value': scores,
                'metric': 'accuracy',
                'n': 4
            }
        },
        'per_question': per_question(rows)
    }
    return store, base, delivered, training, delivered_dev, selection


def test_case_consistent_handoff_adopts_a_scored_sibling(tmp_path):
    store, base, delivered, training, dev, selection = handoff(tmp_path)
    pick = selection['selected']
    state = store.adopt(delivered, base, training, dev, selection, {})
    assert state['checkpoint'] == delivered and state['generation'] == 1
    handoff_record = state['lineage'][-1].get('handoff')
    assert handoff_record['selection_pick'] == pick
    assert handoff_record['pick_scores'] == read_json(selection['dev_receipt'])['scores']
    assert handoff_record['delivered_scores'] == dev['scores']


@pytest.mark.parametrize('break_guard',
                         ['binding', 'questions', 'capability', 'pick_outside_run', 'capability_set', 'parent_receipt'])
def test_case_consistent_handoff_guards(tmp_path, break_guard):
    store, base, delivered, training, dev, selection = handoff(
        tmp_path,
        scores=.4 if break_guard == 'capability' else .75,
        rows=((True, False), (False, True), (True, True)) if break_guard == 'questions' else
        ((True, False), (False, True), (True, True), (False, False)))
    if break_guard == 'binding':
        selection['dev_sha256'] = 'wrong'
    if break_guard == 'pick_outside_run':
        training['checkpoint'] = delivered
        training['candidates'] = [delivered]
    if break_guard == 'capability_set':
        dev['scores']['extra'] = {'value': 1.0, 'metric': 'accuracy', 'n': 4}
    if break_guard == 'parent_receipt':
        selection['parent_receipt_sha256'] = 'wrong'
    with pytest.raises(ValueError):
        store.adopt(delivered, base, training, dev, selection, {})
    assert store.load()['checkpoint'] == base
