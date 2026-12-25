# Copyright (c) ModelScope Contributors. All rights reserved.
"""Loop state-machine semantics mirrored from twinkle #443's test_loop, on the swift module,
plus the repair-loop guards the real run added: the submit-time result_path precheck, the
same-digest refusal, the repeat hard stop, and the failure output tail."""
import json
import pytest
import sys
from pathlib import Path
from twinkle.harness.engine import Harness, atomic_json, digest, file_sha
from types import SimpleNamespace

from swift.dev.recipe.rsi.checkpoints import Checkpoints
from swift.dev.recipe.rsi.loop import AUDIT_TOOLS, SHIM, ResearchLoop


def model(path):
    path.mkdir()
    atomic_json(path / 'config.json', {})
    (path / 'model.safetensors').write_bytes(b'model fixture')
    return str(path.resolve())


class Policy:

    def __init__(self):
        self.calls = []
        self.next = []
        self.closed = 0

    def complete(self, checkpoint, messages, tools):
        self.calls.append(checkpoint)
        calls = self.next
        if not getattr(self, 'sticky', False):
            self.next = []
        return {'checkpoint': checkpoint, 'message': {'role': 'assistant', 'content': '', 'tool_calls': calls}}

    def close(self):
        self.closed += 1


class Backend:

    def __init__(self, root):
        self.gpus = 0
        self.jobs = Path(root) / 'jobs'

    def status(self, ident):
        return {'status': 'succeeded', 'exit_code': 0}

    def validate_binding(self, step, ident):
        pass

    def active_resources(self):
        return {'gpus': self.gpus, 'cpu_slots': 0}

    def find(self, token):
        return None


@pytest.fixture
def loop(tmp_path):
    parent = model(tmp_path / 'parent')
    candidate = model(tmp_path / 'candidate')
    root = tmp_path / 'run'
    Checkpoints(root).initialize(parent)
    atomic_json(root / 'config.json', {
        'gpus': 2,
        'contracts': 'local-interface-contract',
        'read_roots': [],
        'min_improvement': 0.0
    })
    policy, backend = Policy(), Backend(tmp_path)
    agent = ResearchLoop(root, policy, backend)
    dev = {
        'status': 'succeeded',
        'model': candidate,
        'evaluation_role': 'independent_dev',
        'scores': {
            'task': {
                'metric': 'accuracy',
                'value': .8,
                'n': 10
            }
        }
    }
    receipt_path = tmp_path / 'parent_receipt.json'
    atomic_json(receipt_path, {'status': 'succeeded', 'evaluation_role': 'independent_dev', 'model': parent})
    reports = [{
        'status': 'succeeded',
        'mode': 'sft',
        'parent_model': parent,
        'checkpoint': candidate,
        'optimizer_updates': 3
    }, dev, {
        'accepted': True,
        'selected': candidate,
        'parent_model': parent,
        'dev_sha256': digest(dev),
        'parent_receipt': str(receipt_path),
        'parent_receipt_sha256': file_sha(receipt_path)
    }]
    steps = []
    for i, (ident, kind) in enumerate([('train', 'sft'), ('dev', 'eval'), ('select', 'select')]):
        path = agent.work / (ident + '.json')
        atomic_json(path, reports[i])
        step = {
            'id': ident,
            'kind': kind,
            'gpus': 2 if i < 2 else 0,
            'cwd': str(agent.work),
            'result_path': str(path),
            'reuse_job_id': ident,
            'artifacts': [{
                'path': str(path)
            }]
        }
        if i:
            step['depends_on'] = [['train'], ['dev']][i - 1]
        if i == 1:
            step['evaluation_role'] = 'independent_dev'
        if i == 2:
            step['decision'] = {'path': str(path), 'field': '/accepted', 'op': 'eq', 'value': True}
        steps.append(step)
    plan = {
        'schema_version': 1,
        'id': 'fixture',
        'run_root': str(root),
        'capacity': {
            'gpus': 2,
            'cpu_slots': 1
        },
        'steps': steps
    }
    folder = root / 'experiments' / digest(plan)
    harness = Harness(folder, plan, backend)
    harness.initialize()
    atomic_json(
        harness.state_path, {
            'plan_sha256': harness.plan_sha,
            'status': 'completed',
            'steps': {
                s['id']: {
                    'status': 'succeeded',
                    'job_id': s['id'],
                    'artifacts': {
                        s['result_path']: file_sha(s['result_path'])
                    }
                }
                for s in steps
            }
        })
    agent.state['experiment'] = str(folder)
    agent.save()
    return agent, parent, candidate


def test_review_and_design_switch_to_selected_weights_after_adoption_and_restart(loop):
    agent, parent, candidate = loop
    agent.tick()
    assert agent.policy.calls == [parent]
    agent.adopt(candidate, 'train', 'dev', 'select')
    agent.tick()
    assert agent.policy.calls[-1] == candidate
    resumed = ResearchLoop(agent.root, Policy(), agent.backend)
    resumed.tick()
    assert resumed.policy.calls == [candidate]
    assert resumed.state['generation'] == 1 and resumed.state['review'] is None


def test_actions_after_adoption_are_redecided_by_updated_model(loop):
    agent, parent, candidate = loop
    output = agent.work / 'old-model-decision.txt'
    agent.policy.next = [{
        'id': 'adopt',
        'function': {
            'name': 'adopt_checkpoint',
            'arguments': {
                'checkpoint': candidate,
                'training_step': 'train',
                'dev_step': 'dev',
                'selection_step': 'select'
            }
        }
    }, {
        'id': 'old-decision',
        'function': {
            'name': 'write_file',
            'arguments': {
                'path': str(output),
                'content': 'old'
            }
        }
    }]
    agent.tick()
    assert not output.exists()
    assert 'updated researcher' in agent.history[-1]['content']
    agent.tick()
    assert agent.policy.calls == [parent, candidate]


def test_adoption_rejects_changed_artifacts(loop):
    agent, _, candidate = loop
    atomic_json(agent.work / 'dev.json', {'status': 'succeeded', 'model': candidate})
    with pytest.raises(ValueError, match='changed'):
        agent.adopt(candidate, 'train', 'dev', 'select')


def test_failed_plan_with_live_gpu_worker_does_not_start_research(loop):
    agent, _, _ = loop
    harness = agent.harness()
    state = harness.load()
    state['status'] = 'failed'
    atomic_json(harness.state_path, state)
    agent.backend.gpus = 2
    assert agent.tick() == 'waiting_for_receipt' and not agent.policy.calls


def test_harness_repair_state_returns_to_qwen(loop):
    agent, parent, _ = loop
    harness = agent.harness()
    state = harness.load()
    state['status'] = 'needs_repair'
    atomic_json(harness.state_path, state)
    assert agent.tick() == 'researching'
    assert agent.policy.calls == [parent]


def test_missing_selected_state_rejects_resume(loop):
    agent, _, _ = loop
    agent.checkpoints.path.unlink()
    with pytest.raises(FileNotFoundError):
        ResearchLoop(agent.root, Policy(), agent.backend)


def test_resume_does_not_replay_an_interrupted_tool_call(loop):
    agent, parent, _ = loop
    path = agent.work / 'must-not-be-replayed.txt'
    agent.history = [{
        'role':
        'assistant',
        'content':
        '',
        'tool_calls': [{
            'id': 'interrupted',
            'function': {
                'name': 'write_file',
                'arguments': {
                    'path': str(path),
                    'content': 'replayed'
                }
            }
        }]
    }]
    agent.save()
    restored = ResearchLoop(agent.root, Policy(), agent.backend)
    restored.tick()
    assert not path.exists()
    assert restored.history[1]['tool_call_id'] == 'interrupted'
    assert 'not replayed' in restored.history[1]['content']
    assert restored.policy.calls == [parent]


def audit_plan(agent, parent, result_name='audit_result.json'):
    script = agent.work / 'audit.py'
    script.write_text("from pathlib import Path;Path('audit_result.json').write_text('{\"passed\":true}')")
    result = agent.work / result_name
    step = {
        'id': 'paired_audit',
        'kind': 'analysis',
        'gpus': 0,
        'cwd': str(agent.work),
        'argv': [sys.executable, str(script)],
        'inputs': [str(script)],
        'result_path': str(result),
        'artifacts': [{
            'path': str(result)
        }]
    }
    return {
        'schema_version': 1,
        'id': 'audit-plan',
        'researcher_checkpoint': parent,
        'run_root': str(agent.root),
        'capacity': {
            'gpus': 2,
            'cpu_slots': 1
        },
        'steps': [step]
    }


def test_submit_refuses_a_result_path_that_already_exists(loop):
    agent, parent, _ = loop
    existing = agent.work / 'audit_result.json'
    existing.write_text('{}')
    plan = audit_plan(agent, parent)
    path = agent.work / 'plan.json'
    atomic_json(path, plan)
    with pytest.raises(ValueError, match='already exists'):
        agent.submit(str(path))


def test_submit_refuses_the_same_digest_plan(loop):
    agent, parent, _ = loop
    plan = audit_plan(agent, parent)
    path = agent.work / 'plan.json'
    atomic_json(path, plan)
    agent.submit(str(path))
    harness = agent.harness()
    state = harness.load()
    state.update(
        status='completed',
        steps={
            s['id']: {
                'status': 'succeeded',
                'job_id': s['id'],
                'artifacts': {
                    s['result_path']: 'f' * 64
                }
            }
            for s in plan['steps']
        })
    atomic_json(harness.state_path, state)
    with pytest.raises(ValueError, match='already ran'):
        agent.submit(str(path))


def test_repeated_refused_call_hard_stops_the_run(loop):
    agent, parent, _ = loop
    target = agent.work / 'audit.py'
    target.write_text('x')
    call = {'id': 'repeat', 'function': {'name': 'read_file', 'arguments': {'path': str(target)}}}
    agent.policy.next = [call]
    agent.policy.sticky = True
    agent.run(max_turns=20)
    events = (agent.root / 'events.jsonl').read_text()
    assert 'run_stopped' in events
    assert events.count('"kind": "research_turn"') < 20
    assert len(agent.policy.calls) < 20


def test_repeat_guard_returns_the_same_error_receipt(loop):
    agent, _, _ = loop
    target = agent.work / 'audit.py'
    target.write_text('x')
    args = {'path': str(target)}
    for _ in range(3):
        assert 'content' in agent.execute('read_file', args)
    error = agent.execute('read_file', args)
    assert 'repeated' in error['error']


def test_status_surfaces_the_output_tail_of_failed_steps(loop):
    agent, _, _ = loop
    harness = agent.harness()
    state = harness.load()
    state['steps']['dev']['status'] = 'failed'
    atomic_json(harness.state_path, state)
    log = agent.backend.jobs / 'dev' / 'output.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text('Traceback: NameError: train_lookup')
    status = agent.status()
    assert status['steps']['dev']['output_path'] == str(log)
    assert 'train_lookup' in status['steps']['dev']['output_tail']


def test_sealed_paths_stay_with_the_evaluation_process(loop):
    agent, _, _ = loop
    test_file = agent.root / 'test.jsonl'
    test_file.write_text('hidden answers\n')
    agent.config['sealed_paths'] = [str(test_file)]
    agent.sealed = [agent.root / 'sealed', test_file.resolve()]
    with pytest.raises(ValueError, match='sealed'):
        agent.path(str(test_file))
    with pytest.raises(ValueError, match='sealed'):
        agent.path(str(agent.root / 'sealed' / 'gen00000000' / 'eval.jsonl'))
    panel = agent.root / 'panel' / 'gen00000000'
    panel.mkdir(parents=True)
    (panel / 'receipt.json').write_text('{}')
    assert agent.path(str(panel / 'receipt.json')) == (panel / 'receipt.json').resolve()


def test_run_config_keeps_the_test_set_out_of_the_read_roots(tmp_path):
    from swift.dev.recipe.rsi.run_rsi import _run_config
    train, dev, test = tmp_path / 'train.jsonl', tmp_path / 'dev.jsonl', tmp_path / 'test.jsonl'
    for path in (train, dev, test):
        path.write_text('')
    knobs = SimpleNamespace(
        rsi_train_pool=[str(train)],
        rsi_dev_dataset=[str(dev)],
        rsi_test_dataset=[str(test)],
        rsi_read_roots=[],
        rsi_max_generations=1,
        rsi_gpu_slots=1,
        rsi_min_improvement=0.0,
        rsi_min_train_rows=4,
        rsi_eval_max_new_tokens=64,
        rsi_test_every_generation=True,
        rsi_cockpit=None,
        rsi_data_api_base=None,
        rsi_data_api_model=None,
        rsi_cuda_visible_devices=None,
        rsi_tensor_parallel_size=1,
        rsi_max_model_len=8192,
        rsi_max_output_tokens=1024,
        rsi_temperature=0.6,
        rsi_top_p=0.95,
        rsi_top_k=20,
        rsi_gpu_memory_utilization=0.35,
        rsi_template_options={'enable_thinking': False},
    )
    snapshots = {'model_config': {}, 'template_config': {}, 'distributed_config': {}}
    config = _run_config(snapshots, knobs, 'd' * 64, 't' * 64, tmp_path / 'contracts.txt')
    assert str(train.resolve()) in config['read_roots']
    assert str(dev.resolve()) in config['read_roots']
    assert str(test.resolve()) not in config['read_roots']
    assert config['test_paths'] == [str(test.resolve())]
    assert config['sealed_paths'] == [str(test.resolve())]
    assert config['inference']['template_options'] == {'enable_thinking': False}


def one_step_plan(agent, step):
    """A minimal submit-ready plan around one step: the skeleton checks pass and the
    step loop's kind-specific gates fire before the harness's own plan validation."""
    active = agent.checkpoints.load()['checkpoint']
    plan = {
        'schema_version': 1,
        'id': 'gate-check',
        'run_root': str(agent.root),
        'researcher_checkpoint': active,
        'training_parent': active,
        'capacity': {
            'gpus': 2,
            'cpu_slots': 1
        },
        'steps': [step],
    }
    path = agent.work / 'gate_plan.json'
    atomic_json(path, plan)
    return str(path)


def eval_step(agent, spec_path, inputs):
    return {
        'id': 'eval',
        'kind': 'eval',
        'evaluation_role': 'independent_dev',
        'gpus': 2,
        'cwd': str(agent.work),
        'result_path': str(agent.work / 'gate_receipt.json'),
        'argv': [sys.executable, SHIM, 'eval', str(spec_path)],
        'inputs': inputs,
        'artifacts': [{
            'path': str(agent.work / 'gate_receipt.json')
        }],
        'depends_on': [],
    }


def test_eval_spec_cannot_score_the_sealed_test_set(loop):
    agent, _, _ = loop
    test_rows = agent.root / 'sealed' / 'test.jsonl'
    test_rows.parent.mkdir(exist_ok=True)
    test_rows.write_text('{"question": "1+1", "answer": 2}\n')
    spec = agent.work / 'eval_spec.json'
    atomic_json(spec, {'dev_paths': [str(test_rows)]})
    with pytest.raises(ValueError, match='sealed'):
        agent.submit(one_step_plan(agent, eval_step(agent, spec, [str(spec)])))


def test_eval_spec_must_freeze_its_spec(loop):
    agent, _, _ = loop
    dev_rows = agent.root / 'dev_rows.jsonl'
    dev_rows.write_text('{"question": "1+1", "answer": 2}\n')
    spec = agent.work / 'eval_spec.json'
    atomic_json(spec, {'dev_paths': [str(dev_rows)]})
    with pytest.raises(ValueError, match='Bind the eval spec'):
        agent.submit(one_step_plan(agent, eval_step(agent, spec, [str(dev_rows)])))


def test_select_steps_run_the_audit_tools_entry_with_the_configured_bar(loop):
    agent, _, _ = loop
    spec_path = agent.work / 'select_spec.json'
    step = {
        'id': 'select',
        'kind': 'select',
        'gpus': 0,
        'cwd': str(agent.work),
        'result_path': str(agent.work / 'gate_selection.json'),
        'inputs': [str(spec_path)],
        'artifacts': [{
            'path': str(agent.work / 'gate_selection.json')
        }],
        'decision': {
            'path': str(agent.work / 'gate_selection.json'),
            'field': '/accepted',
            'op': 'eq',
            'value': True
        },
        'depends_on': [],
    }
    with pytest.raises(ValueError, match='audit_tools select entry'):
        atomic_json(spec_path, {'min_improvement': 0.0})
        step['argv'] = [sys.executable, str(spec_path), 'select', str(spec_path)]
        agent.submit(one_step_plan(agent, step))
    with pytest.raises(ValueError, match='min_improvement'):
        step['argv'] = [sys.executable, AUDIT_TOOLS, 'select', str(spec_path)]
        atomic_json(spec_path, {'min_improvement': 0.5})
        agent.submit(one_step_plan(agent, step))
    with pytest.raises(ValueError, match='Bind the select spec'):
        atomic_json(spec_path, {'min_improvement': 0.0})
        step['inputs'] = []
        agent.submit(one_step_plan(agent, step))


def test_rsi_config_validates_the_engine_knobs():
    from swift.dev.config.rsi_config import RsiConfig
    base = dict(rsi_train_pool=['pool.jsonl'], rsi_dev_dataset=['dev.jsonl'])
    with pytest.raises(ValueError, match='rsi_eval_max_new_tokens'):
        RsiConfig(**base, rsi_eval_max_new_tokens=0)
    with pytest.raises(ValueError, match='rsi_template_options'):
        RsiConfig(**base, rsi_template_options='thinking-off')
    config = RsiConfig(**base, rsi_template_options={'enable_thinking': False})
    assert config.rsi_template_options == {'enable_thinking': False}
