# Copyright (c) ModelScope Contributors. All rights reserved.
"""Validate executed paired-case, encoded-supervision and split audits.

The review is the gate between the researcher's audits and any training: a plan may only
train on data the review bound, and every audit number it cites is recomputed here, so a
review whose counts do not reproduce the receipts cannot unlock SFT.
"""
import math
from twinkle.harness.engine import file_sha, read_json


def checked(ref):
    from pathlib import Path
    path = Path(ref['path'])
    if not path.is_absolute() or file_sha(path) != ref['sha256']:
        raise ValueError('Review artifact is missing or changed')
    return path


def validate_review(path, checkpoint, completed_artifacts):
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
            raise ValueError('Review audit needs a successful CPU job and verified artifact: ' + key)
        audits[key] = read_json(artifact)
    cases = audits['case_audit']
    if cases.get('model') != checkpoint or not cases.get('datasets'):
        raise ValueError('Case audit must identify the selected model and matched datasets')
    keys = ('n_regressions', 'n_improvements', 'n_persistent_errors', 'n_persistent_correct')
    for name, row in cases['datasets'].items():
        if any(type(row.get(k)) is not int or row[k] < 0 for k in keys):
            raise ValueError('Invalid paired-case counts: ' + name)
        n = sum(row[k] for k in keys)
        if n <= 0 or n != row['n_matched']:
            raise ValueError('Case partitions differ from the matched sample count: ' + name)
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
