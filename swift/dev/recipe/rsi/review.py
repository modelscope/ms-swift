# Copyright (c) ModelScope Contributors. All rights reserved.
"""Validate executed paired-case, encoded-supervision and split audits.

The review is the gate between the researcher's audits and any training: a plan may only
train on data the review bound, and every audit number it cites is recomputed here, so a
review whose counts do not reproduce the receipts cannot unlock SFT.
"""
import json
import math
from pathlib import Path
from twinkle.harness.engine import file_sha, read_json


def checked(ref):
    path = Path(ref['path'])
    if not path.is_absolute() or file_sha(path) != ref['sha256']:
        raise ValueError('Review artifact is missing or changed')
    return path


def validate_review(path, checkpoint, completed_artifacts, generation=None, data_roots=None):
    review = read_json(path)
    if review.get('researcher_checkpoint') != checkpoint:
        raise ValueError('Review must be authored by the currently selected model')
    if not review.get('findings') or not review.get('proposed_changes'):
        raise ValueError('Review needs case findings and proposed recipe changes')
    if not review.get('inputs'):
        raise ValueError('Bind the reviewed data and evaluation inputs')
    for ref in review['inputs']:
        checked(ref)
    audits = {}
    for key in ('case_audit', 'supervision_audit', 'split_audit'):
        ref = review[key]
        artifact = checked(ref)
        if completed_artifacts.get(str(artifact)) != ref['sha256']:
            raise ValueError(f'Review audit needs a successful CPU job and verified artifact: {key} '
                             f'(bound {artifact}) -- fix the script, submit a new plan, and bind the '
                             'fresh output; rewriting the artifact by hand breaks the binding')
        audits[key] = read_json(artifact)
    cases = audits['case_audit']
    if cases.get('model') != checkpoint or not cases.get('datasets'):
        raise ValueError(f'The case audit artifact the review binds ({artifact}) must carry "model" '
                         'equal to the selected checkpoint and a "datasets" mapping')
    keys = ('n_regressions', 'n_improvements', 'n_persistent_errors', 'n_persistent_correct')
    for name, row in cases['datasets'].items():
        if any(type(row.get(k)) is not int or row[k] < 0 for k in keys):
            raise ValueError('Invalid paired-case counts: ' + name)
        n = sum(row[k] for k in keys)
        if n <= 0 or n != row['n_matched']:
            raise ValueError('Case partitions differ from the matched sample count: ' + name)
        # The parent side of the pairing must come from the frozen judgment run mounted in
        # read_roots: the row declares it in scanned_inputs and every per-question parent
        # outcome is re-checked row by row, so an invented PARENT number cannot unlock SFT.
        verdicts, verdict_src = {}, None
        for ref in row.get('scanned_inputs') or []:
            scanned = checked(ref)  # a local name: the function's path is the review file itself
            lines = [json.loads(line) for line in scanned.read_text().splitlines() if line.strip()]
            if lines and all({'question', 'ok'} <= set(item) for item in lines):
                verdicts = {item['question']: item for item in lines}
                verdict_src = scanned
        if not verdicts:
            raise ValueError('the case_audit row ' + name + ' must declare the parent verdicts '
                             'file in its scanned_inputs (the judgment run mounted in read_roots) '
                             '-- without it the paired parent outcomes cannot be re-checked')
        if row['n_matched'] != len(verdicts):
            raise ValueError('the paired sample must cover every question of the frozen judgment '
                             '(' + str(len(verdicts)) + ' rows) for: ' + name)
        if data_roots and not any(verdict_src.is_relative_to(Path(root).resolve()) for root in data_roots):
            raise ValueError('the parent verdicts must come from the frozen judgment data mounted in '
                             'read_roots (' + ', '.join(str(r) for r in data_roots) + '); a verdicts '
                             'file written inside the workspace is the researcher judging its own work')
        per = row.get('per_question')
        if not isinstance(per, list) or len(per) != row['n_matched']:
            raise ValueError('each dataset row needs a per_question list of {question, parent_ok, '
                             'sft_ok} rows matching n_matched: ' + name)
        for item in per:
            question = item.get('question')
            verdict = verdicts.get(question)
            if verdict is None:
                raise ValueError('per_question names a question the frozen parent judgment never '
                                 'scored: ' + str(question)[:80])
            if item.get('parent_ok') is not bool(verdict['ok']):
                raise ValueError('parent outcome does not reproduce the frozen judgment for: ' + str(question)[:80])
            if generation == 0 and item.get('sft_ok') is not bool(verdict['ok']):
                raise ValueError('generation 0 pairs the checkpoint against itself, so every '
                                 'per_question sft_ok must equal the frozen parent outcome for: ' + str(question)[:80])
        recounted = {
            'n_regressions': sum(1 for i in per if i['parent_ok'] and not i['sft_ok']),
            'n_improvements': sum(1 for i in per if not i['parent_ok'] and i['sft_ok']),
            'n_persistent_errors': sum(1 for i in per if not i['parent_ok'] and not i['sft_ok']),
            'n_persistent_correct': sum(1 for i in per if i['parent_ok'] and i['sft_ok']),
        }
        if any(row[k] != v for k, v in recounted.items()):
            raise ValueError('Case counts do not reproduce the per_question rows: ' + name)
        parent = (row['n_regressions'] + row['n_persistent_correct']) / n
        candidate = (row['n_improvements'] + row['n_persistent_correct']) / n
        if not math.isclose(
                parent, row['PARENT'], abs_tol=1e-6) or not math.isclose(
                    candidate, row['SFT'], abs_tol=1e-6):
            raise ValueError('Paired cases do not reproduce measured accuracy: ' + name)
    tokens = audits['supervision_audit']
    if tokens.get('method') not in ('encoded_labels_mask', 'same_template_reencode'):
        raise ValueError('Audit actual encoded supervision')
    manifest = read_json(checked(tokens['encoding_manifest']))['train']
    sources = tokens['sources']
    if any(type(s.get(k)) is not int or s[k] < 0 for s in sources for k in ('encoded_rows', 'supervised_tokens')):
        raise ValueError('Supervision counts must be nonnegative integers')
    if (not sources or sum(s['encoded_rows'] for s in sources) != manifest['n_encoded']
            or sum(s['supervised_tokens'] for s in sources) != manifest['supervised_tokens']):
        raise ValueError('Per-source supervision does not reproduce the training manifest')
    splits = audits['split_audit']
    if (splits.get('passed') is not True or not splits.get('scanned_inputs')
            or any(splits.get(k) != 0 for k in ('train_dev_overlap', 'train_test_overlap', 'dev_test_overlap'))):
        raise ValueError('Resolve measured split overlap before SFT')
    for ref in splits['scanned_inputs']:
        checked(ref)
    return {'path': str(path), 'sha256': file_sha(path), 'researcher_checkpoint': checkpoint}
