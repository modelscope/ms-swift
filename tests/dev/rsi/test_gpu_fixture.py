# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.util
import json
import numpy as np
import sys
from pathlib import Path
from types import SimpleNamespace


def test_audit_handles_numpy_labels_and_template_input_mutation(tmp_path, monkeypatch):
    source = Path(__file__).with_name('gpu_fixture.py')
    spec = importlib.util.spec_from_file_location('rsi_audit_fixture', source)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    class Template:

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, row, **kwargs):
            row['messages'][0]['content'] = [{'type': 'text', 'text': row['messages'][0]['content']}]
            return {'labels': np.array([-100, 1, 2])}

    # The audit step resolves its template through the dev builders; both are stubbed so the
    # test exercises the audit's own defenses (numpy label arithmetic, mutated template input)
    # on CPU. Encoding may mutate the shared messages dict, so the split check must have read
    # the raw prompts beforehand and still find no overlap with the dev prompts.
    monkeypatch.setitem(sys.modules, 'swift.dev.builder.model',
                        SimpleNamespace(load_model_processor=lambda *args, **kwargs: (None, None)))
    monkeypatch.setitem(sys.modules, 'swift.dev.builder.template',
                        SimpleNamespace(build_template=lambda *args, **kwargs: Template()))
    train = tmp_path / 'train.jsonl'
    dev = tmp_path / 'dev.jsonl'
    train.write_text('\n'.join(json.dumps({'messages': [{'role': 'user', 'content': q}]}) for q in ['a', 'b']))
    dev.write_text('\n'.join(json.dumps({'question': q, 'answer': '5'}) for q in ['c', 'd']))
    (tmp_path / 'predictions.json').write_text(json.dumps({'answers': ['5', '6']}))
    fixture.audit({
        'parent': str(tmp_path),
        'work': str(tmp_path),
        'train': str(train),
        'dev': str(dev),
        'verdicts': str(tmp_path / 'verdicts.jsonl'),
    })
    assert json.loads((tmp_path / 'audit_result.json').read_text()) == {
        'passed': True,
        'encoded_rows': 2,
        'supervised_tokens': 4
    }
    assert json.loads((tmp_path / 'splits.json').read_text())['train_dev_overlap'] == 0
    cases = json.loads((tmp_path / 'cases.json').read_text())['datasets']['arithmetic_fixture']
    assert cases['n_persistent_correct'] == 1 and cases['n_persistent_errors'] == 1
    verdicts = [json.loads(x) for x in (tmp_path / 'verdicts.jsonl').read_text().splitlines()]
    assert [v['ok'] for v in verdicts] == [True, False]
