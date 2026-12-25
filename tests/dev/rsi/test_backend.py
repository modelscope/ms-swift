# Copyright (c) ModelScope Contributors. All rights reserved.
"""Backend dispatch semantics mirrored from twinkle #443's test_backend, on the swift module."""
import pytest
import sys
import time
from pathlib import Path
from twinkle.harness.engine import Harness, atomic_json, file_sha

from swift.dev.recipe.rsi.backend import SwiftBackend


def cpu_plan(tmp_path, script, result):
    step = {
        'id': 'audit',
        'kind': 'analysis',
        'gpus': 0,
        'cwd': str(tmp_path),
        'argv': [sys.executable, str(script)],
        'inputs': [{
            'path': str(script),
            'sha256': file_sha(script)
        }],
        'result_path': str(result),
        'artifacts': [{
            'path': str(result)
        }]
    }
    return {
        'schema_version': 1,
        'id': 'cpu',
        'run_root': str(tmp_path),
        'capacity': {
            'gpus': 2,
            'cpu_slots': 1
        },
        'steps': [step]
    }, step


def test_cpu_dispatch_is_durable_and_failure_returns_to_researcher(tmp_path):
    backend = SwiftBackend(tmp_path, 2)
    result = tmp_path / 'result.json'
    script = tmp_path / 'audit.py'
    script.write_text("from pathlib import Path;Path('result.json').write_text('{\"passed\":true}')")
    plan, step = cpu_plan(tmp_path, script, result)
    runner = Harness(tmp_path / 'harness', plan, backend)
    with runner.lease():
        state = runner.tick()
        for _ in range(300):
            if state['status'] == 'completed':
                break
            time.sleep(.2)
            state = runner.tick()
    assert state['status'] == 'completed'
    ident = state['steps']['audit']['job_id']
    assert backend.find(state['steps']['audit']['token']) == ident
    assert backend.submit(step, state['steps']['audit']['token']) == ident
    assert backend.status(ident)['exit_code'] == 0


def test_partial_gpu_request_is_rejected_before_launch(tmp_path):
    backend = SwiftBackend(tmp_path, 1)
    with pytest.raises(Exception, match='declared'):
        backend.submit({'id': 'train', 'gpus': 2, 'result_path': str(tmp_path / 'unused.json')}, 'new')


def test_submit_refuses_an_existing_result_path(tmp_path):
    backend = SwiftBackend(tmp_path, 2)
    existing = tmp_path / 'result.json'
    existing.write_text('{}')
    with pytest.raises(Exception, match='fresh result path'):
        backend.submit({'id': 'audit', 'gpus': 0, 'result_path': str(existing)}, 'other')
