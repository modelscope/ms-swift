# Copyright (c) ModelScope Contributors. All rights reserved.
"""The selected model reviews evidence, writes recipes, and continues after adoption.

The loop owns six tools and a tick: while an experiment DAG runs, the model is never called
and step events stream to ``events.jsonl``; once receipts are in, the active checkpoint gets
the conversation back through the research engine and its tool calls execute one by one, an
exception becoming an error receipt the model can read and repair from. A plan may train on
data only a completed review bound, may score every checkpoint a training step saved, and
adoption stays a three-receipt re-verification -- nothing here replays after a crash: the
receipts and the committed lineage are authoritative.
"""
import fcntl
import json
import sys
import time
from pathlib import Path
from twinkle.harness.engine import Harness, atomic_json, digest, file_sha, read_json, validate_plan

from .checkpoints import Checkpoints
from .review import checked, validate_review

SHIM = str(Path(__file__).parent / 'shim.py')
AUDIT_TOOLS = str(Path(__file__).parent / 'audit_tools.py')
COCKPIT = str(Path(__file__).parent / 'cockpit.py')


def _runs_script(path, source):
    """Whether an argv entry runs the given rsi script's own logic. These scripts may be
    frozen into the run root -- the read whitelist covers the run root, not this
    repository -- so content equality, not path equality, is the contract."""
    try:
        return file_sha(path) == file_sha(source)
    except OSError:
        return False


def _runs_shim(path):
    return _runs_script(path, SHIM)


def _runs_audit_tools(path):
    return _runs_script(path, AUDIT_TOOLS)


def function(name, description, properties, required):
    return {
        'type': 'function',
        'function': {
            'name': name,
            'description': description,
            'parameters': {
                'type': 'object',
                'properties': properties,
                'required': required
            }
        }
    }


STRING = {'type': 'string'}
TERMINAL = {'completed', 'needs_repair', 'failed', 'blocked'}
TOOLS = [
    function('read_file', 'Read a local artifact, receipt, or source file. Start with the review and plan contracts.', {
        'path': STRING,
        'offset': {
            'type': 'integer'
        }
    }, ['path']),
    function('write_file', 'Write an audit script, review, or experiment plan in the run workspace.', {
        'path': STRING,
        'content': STRING
    }, ['path', 'content']),
    function(
        'submit_experiment_plan', 'Freeze and execute a harness DAG. CPU audits precede review; SFT requires a '
        'completed evidence-bound review; every saved checkpoint candidate gets its own independent-dev eval and '
        'one select step picks among them. GPU tasks release the research engine.', {'path': STRING}, ['path']),
    function('experiment_status', 'Read actual process receipts and verified artifacts.', {}, []),
    function('complete_review', 'Bind executed case, supervision, and split audits to an authored review.',
             {'path': STRING}, ['path']),
    function(
        'adopt_checkpoint', 'Adopt the checkpoint the select step chose, measured on independent dev. '
        'All subsequent review, design and training use it, including after restart.', {
            'checkpoint': STRING,
            'training_step': STRING,
            'dev_step': STRING,
            'selection_step': STRING
        }, ['checkpoint', 'training_step', 'dev_step', 'selection_step']),
]


def _world_size(snapshot):
    """The step's declared topology, spelled the way the shim will rebuild it."""
    from swift.dev.config import DistributedConfig
    config = DistributedConfig(**{k: v for k, v in snapshot.items() if k != '__explicit_fields__'})
    return int(config.world_size)


class ResearchLoop:

    def __init__(self, root, policy, backend):
        self.root = Path(root).resolve()
        self.config = read_json(self.root / 'config.json')
        self.work = self.root / 'workspace'
        self.work.mkdir(exist_ok=True)
        # Sealed paths (the test set files and the final-test per-question artifacts) stay with
        # the evaluation process; the researcher reads the panel's score receipts only.
        self.sealed = [self.root / 'sealed', *(Path(p).resolve() for p in self.config.get('sealed_paths', []))]
        self.policy, self.backend = policy, backend
        self.checkpoints = Checkpoints(self.root)
        self.checkpoints.load()
        self.state_path = self.root / 'state.json'
        self.state = read_json(self.state_path) if self.state_path.exists() else {
            'phase': 'review',
            'generation': 0,
            'review': None,
            'experiment': None
        }
        self.history_path = self.root / 'private_history.json'
        self.history = read_json(self.history_path) if self.history_path.exists() else []
        self.panel = None
        self.reattach_panel()
        self.lease = None

    def save(self):
        atomic_json(self.state_path, self.state)
        atomic_json(self.history_path, self.history)

    def event(self, kind, **fields):
        with (self.root / 'events.jsonl').open('a') as log:
            log.write(json.dumps({'at': time.time(), 'kind': kind, **fields}) + '\n')

    def path(self, value, write=False):
        path = Path(value).resolve()
        # Read extends past the workspace to the run directory (contracts, receipts, panel) and
        # the user's dataset roots; write stays inside the workspace only. Sealed paths stay
        # with the evaluation process even when they sit inside an allowed root.
        if not write and any(path.is_relative_to(sealed) for sealed in self.sealed):
            raise ValueError('Path is sealed from the researcher; it feeds the evaluation process only')
        roots = [self.work] if write else [self.work, self.root, *map(Path, self.config.get('read_roots', []))]
        if not Path(value).is_absolute() or not any(path.is_relative_to(p.resolve()) for p in roots):
            raise ValueError('Path is outside the configured artifact roots')
        return path

    def harness(self):
        if not self.state.get('experiment'):
            return None
        folder = Path(self.state['experiment'])
        return Harness(folder, read_json(folder / 'plan.json'), self.backend)

    def status(self):
        harness = self.harness()
        state = harness.load() if harness else {'status': 'no_experiment'}
        # A step's traceback lives in its job folder's output.log, not the experiment state:
        # surface the path (and the tail on failure) so repairs read evidence, not guesses.
        if harness:
            for step in state.get('steps', {}).values():
                job_id = step.get('job_id')
                if not job_id:
                    continue
                output = harness.backend.jobs / job_id / 'output.log'
                if output.exists():
                    step['output_path'] = str(output)
                    if step.get('status') == 'failed':
                        step['output_tail'] = output.read_text(errors='replace').strip()[-800:]
        return state

    def _next_hint(self):
        """The turn-local pointer for the phase transition the researcher is sitting on.

        The executing phase splits by the harness's own terminal state: a needs_repair plan
        never restarts by itself, so the hint names the repair loop instead of polling, and
        a completed audit plan points straight at complete_review.
        """
        phase = self.state.get('phase', 'review')
        if phase == 'executing':
            status = self.status().get('status')
            if status == 'needs_repair':
                return ('the experiment ended in needs_repair and will not restart by itself: read the '
                        "failing steps' output_tail in experiment_status, fix the script or spec in the "
                        'workspace, write a NEW plan file (new id AND fresh result_paths), and submit it')
            if status == 'completed':
                return ('all steps succeeded: complete_review binding exactly the audit artifacts the '
                        'plan produced (the output_path values reported by experiment_status)')
            return ('the experiment is mid-flight; poll experiment_status and read the receipts when '
                    'it reaches a terminal state')
        if phase == 'review':
            return ('audit the pool first: write the audit scripts and submit ONE plan whose analysis '
                    'steps run the paired-case audit, the supervision audit, and the split audit, each '
                    'with its own fresh result_path, wait for the receipts, then complete_review binding '
                    'exactly those three produced artifacts')
        if phase == 'design':
            return ('design the training plan: write the sft/eval/select spec files into the workspace, '
                    'then submit the plan (sft steps must run the rsi shim train entry)')
        return ''

    def completed_artifacts(self):
        artifacts = {}
        for path in (self.root / 'experiments').glob('*/state.json'):
            for step in read_json(path)['steps'].values():
                if step['status'] == 'succeeded' and self.backend.status(step['job_id']).get('exit_code') == 0:
                    for name, sha in step['artifacts'].items():
                        if file_sha(name) != sha:
                            raise ValueError(f'Completed audit changed: {name} no longer matches the sha '
                                             'its experiment recorded -- bind the harness-written content '
                                             'as-is, or fix the script, submit a NEW plan with fresh output '
                                             'paths, and bind the new artifact')
                        artifacts[name] = sha
        return artifacts

    def submit(self, path):
        previous = self.harness()
        if previous and previous.load().get('status') not in TERMINAL:
            raise ValueError('Finish the current experiment before submitting a repair')
        try:
            plan = read_json(self.path(path))
        except json.JSONDecodeError as exc:
            raise ValueError(f'The plan file is not valid JSON ({exc}); fix the file and submit again') from exc
        active = self.checkpoints.load()['checkpoint']
        if plan.get('researcher_checkpoint') != active or plan['run_root'] != str(self.root):
            raise ValueError('Plan must identify its current researcher and run')
        capacity = plan.get('capacity')
        if not isinstance(capacity, dict) or capacity.get('gpus') != self.config['gpus']:
            raise ValueError(f'Plan "capacity" must be {{"gpus": {self.config["gpus"]}, "cpu_slots": >=1}} '
                             '-- copy the gpus value from config.json verbatim: it is the run\'s allocation, '
                             'not the sum of the steps\' gpus')
        if not isinstance(plan['steps'], list):
            raise ValueError('"steps" must be a list of step objects, not a mapping')
        training = [s for s in plan['steps'] if s['kind'] == 'sft']
        if training:
            if plan.get('training_parent') != active or not self.state.get('review'):
                raise ValueError('Review the selected checkpoint before SFT')
            ref = self.state['review']
            checked(ref)
            lineage = self.checkpoints.load()
            validate_review(
                ref['path'],
                active,
                self.completed_artifacts(),
                generation=lineage['generation'],
                data_roots=self.config.get('read_roots'))
        for step in plan['steps']:
            missing = [
                field for field in ('id', 'kind', 'cwd', 'gpus', 'result_path', 'argv', 'inputs', 'artifacts')
                if field not in step
            ]
            if missing:
                raise ValueError('every step needs ' + ', '.join(f'"{field}"' for field in missing)
                                 + ' -- an analysis step looks like {"id": ..., "kind": "analysis", "gpus": 0, '
                                 '"cwd": <workspace>, "argv": [<absolute script path>, ...], "result_path": '
                                 '<workspace file>, "inputs": [...], "artifacts": [{"path": <result_path>}], '
                                 '"depends_on": []}')
            if not isinstance(step['artifacts'], list):
                raise ValueError('"artifacts" is a list of {"path": ...} rows, not one object')
            self.path(step['cwd'], write=True)
            self.path(step['result_path'], write=True)
            if step.get('reuse_job_id'):
                continue
            argv = step.get('argv')
            if argv is None:
                raise ValueError('every step needs "argv" with an absolute argv[0]; a bare "path" is '
                                 'not executable -- run the script through the plan, not by naming it')
            if step['kind'] in ('sft', 'eval'):
                action = 'train' if step['kind'] == 'sft' else 'eval'
                if len(argv) < 4 or argv[2] != action or not _runs_shim(argv[1]):
                    raise ValueError(f'{step["kind"]} steps must run the rsi shim {action} entry')
                spec_path = self.path(argv[3])
                spec = read_json(spec_path)
            if step['kind'] == 'eval':
                # The shim reads dev_paths directly, beyond the tool whitelist: a spec naming
                # the sealed test set (or any file outside the read roots) would score the
                # test set under selection pressure, so the submit gate rejects it here.
                dev_paths = spec.get('dev_paths')
                if (not isinstance(dev_paths, list) or not dev_paths
                        or not all(isinstance(path, str) for path in dev_paths)):
                    raise ValueError('the eval spec needs a "dev_paths" list of held-out jsonl files')
                for dev_path in dev_paths:
                    self.path(dev_path)
                if str(spec_path) not in [x if isinstance(x, str) else x['path'] for x in step['inputs']]:
                    raise ValueError('Bind the eval spec in frozen inputs')
            if step['kind'] == 'select':
                if len(argv) < 4 or argv[2] != 'select' or not _runs_audit_tools(argv[1]):
                    raise ValueError('select steps must run the rsi audit_tools select entry')
                spec_path = self.path(argv[3])
                spec = read_json(spec_path)
                if spec.get('min_improvement') != self.config.get('min_improvement'):
                    raise ValueError(f'select spec "min_improvement" must be exactly config.json\'s '
                                     f'{self.config.get("min_improvement")!r}: it is the adoption bar '
                                     'this run was configured with')
                if str(spec_path) not in [x if isinstance(x, str) else x['path'] for x in step['inputs']]:
                    raise ValueError('Bind the select spec in frozen inputs')
            if step['kind'] == 'sft':
                if spec.get('model_config', {}).get('model') != active or spec.get('parent_model') != active:
                    raise ValueError('Train the selected checkpoint; the shim trains full-parameter SFT only')
                if _world_size(spec['distributed_config']) != step['gpus']:
                    raise ValueError('Recipe topology differs from the declared training allocation')
                checkpoint_config = spec['checkpoint_config']
                if self.path(checkpoint_config['output_dir'], write=True).exists():
                    raise ValueError('Use a fresh training output for each attempt')
                if checkpoint_config.get('resume_from_checkpoint') not in (None, '', active):
                    raise ValueError('Training may only resume from the selected checkpoint')
                review = read_json(self.state['review']['path'])
                bound_inputs = {str(checked(ref)) for ref in review['inputs']}
                pool = spec.get('train_pool')
                if not pool or str(Path(pool).resolve()) not in bound_inputs:
                    raise ValueError('Training data was not bound by the completed review')
                if str(spec_path) not in [x if isinstance(x, str) else x['path'] for x in step['inputs']]:
                    raise ValueError('Bind the training spec in frozen inputs')
            if step['kind'] == 'prepare' and self.config.get('cockpit'):
                # The cockpit is the prepare stage's pluggable inner harness: when the run names
                # one, the step must run the cockpit launcher on a frozen task -- the same shape
                # of discipline an sft step owes the shim. The step must sit on the workspace
                # itself, because the launcher validates the task against its own cwd.
                cockpit = self.config['cockpit']
                if Path(step['cwd']).resolve() != self.work:
                    raise ValueError('cockpit prepare steps must run with the workspace as their cwd')
                if len(argv) != 4 or argv[1] != COCKPIT or argv[2] != cockpit:
                    raise ValueError(f'cockpit prepare steps must run the cockpit launcher '
                                     f'with the {cockpit!r} implementation on a frozen task')
                from .cockpit import validate_task
                task_path = self.path(argv[3])
                task = read_json(task_path)
                validate_task(task, self.work)
                if Path(task['output_path']).resolve() != Path(step['result_path']).resolve():
                    raise ValueError("the cockpit task's output_path must be the step's result_path")
                if str(task_path) not in [x if isinstance(x, str) else x['path'] for x in step['inputs']]:
                    raise ValueError('Bind the cockpit task in frozen inputs')
            frozen_inputs = []
            for item in step['inputs']:
                if isinstance(item, str):
                    resolved = self.path(item)
                    try:
                        frozen_inputs.append({'path': str(resolved), 'sha256': file_sha(resolved)})
                    except OSError as exc:
                        raise ValueError(f'input file not found: {resolved} -- bind files that exist '
                                         '(the datasets sit in the run root and read_roots, not the '
                                         'workspace)') from exc
                else:
                    frozen_inputs.append(item)
            step['inputs'] = frozen_inputs
        # Refuse the plan the moment a step aims at an existing file: the backend would block
        # the dispatch anyway, and only asynchronously -- telling the researcher now turns the
        # repair into a rename instead of another poll-and-guess cycle.
        for step in plan['steps']:
            result = step.get('result_path')
            if result and self.path(result, write=True).exists():
                raise ValueError('the result_path ' + str(result) + ' already exists -- the harness '
                                 'refuses to launch a step onto an existing file: give every artifact '
                                 'of this plan a fresh path (a new version suffix works) instead of '
                                 'reusing or pre-writing the artifact yourself')
        validate_plan(plan)
        folder = self.root / 'experiments' / digest(plan)
        if (folder / 'state.json').exists():
            raise ValueError('This exact plan already ran (digest ' + digest(plan)[:8] + '); it cannot be '
                             're-submitted -- repairs need a NEW plan id AND new output paths in the plan file')
        harness = Harness(folder, plan, self.backend)
        harness.initialize()
        self.state.update(experiment=str(folder), phase='executing')
        self.save()
        self.event('plan_submitted', checkpoint=active, step_count=len(plan['steps']))
        return {'experiment': str(folder), 'plan_sha256': harness.plan_sha}

    def adopt(self, checkpoint, training_step, dev_step, selection_step):
        harness = self.harness()
        if not harness:
            raise ValueError('No experiment receipts')
        state = harness.load()
        steps = {s['id']: s for s in harness.plan['steps']}
        requested = [(training_step, 'sft'), (dev_step, 'eval'), (selection_step, 'select')]
        reports, evidence = [], {}
        for ident, kind in requested:
            step, entry = steps[ident], state['steps'][ident]
            if step['kind'] != kind or entry['status'] != 'succeeded':
                raise ValueError('Adoption requires successful training, dev and selection steps')
            harness.backend.validate_binding(step, entry['job_id'])
            receipt = self.backend.status(entry['job_id'])
            if receipt.get('status') != 'succeeded' or receipt.get('exit_code') != 0:
                raise ValueError('Adoption process receipt is not successful')
            from twinkle.harness.engine import validate_artifacts
            if validate_artifacts(step) != entry['artifacts']:
                raise ValueError('Adoption artifacts changed')
            reports.append(read_json(step['result_path']))
            evidence[ident] = {
                'job_id': entry['job_id'],
                'path': step['result_path'],
                'sha256': file_sha(step['result_path'])
            }
        if steps[dev_step].get('evaluation_role') != 'independent_dev':
            raise ValueError('Select with independent dev')
        self.policy.close()
        parent = self.checkpoints.load()['checkpoint']
        active = self.checkpoints.adopt(checkpoint, parent, *reports, evidence)
        self.state.update(phase='review', generation=active['generation'], review=None)
        self.save()
        self.event('checkpoint_adopted', generation=active['generation'], checkpoint=active['checkpoint'])
        # The panel is an observation the controller owes the run, not the researcher's move:
        # a failure here must not undo the adoption that already committed.
        try:
            self.launch_panel(active, steps[selection_step], steps[dev_step], evidence[dev_step]['job_id'],
                              evidence[selection_step]['job_id'])
        except Exception as exc:
            self.event('test_panel_error', error=f'{type(exc).__name__}: {exc}')
        return {'researcher_checkpoint': active['checkpoint'], 'training_parent': active['checkpoint']}

    def launch_panel(self, active, selection_step, dev_step, dev_job, selection_job):
        """After each adoption, score the adopted checkpoint on the frozen test set.

        The panel is a controller-authored three-step plan that references the adoption's own
        measured chain instead of re-running it: the winning candidate's dev eval and the
        selection are reused jobs (a reused job carries no launch command; the harness
        reconciles them against their committed receipts), and the selection keeps the dev
        eval as its independent-dev ancestor because the plan-validation rules ask every
        select step for one. The final eval step then runs the test rows behind that
        selection. Its receipt lands under ``panel/`` and is never an adoption input, so
        test numbers stay outside selection pressure.
        """
        test_paths = self.config.get('test_paths')
        if not self.config.get('test_every_generation', True) or not test_paths:
            return
        generation = active['generation']
        folder = self.root / 'panel' / f'gen{generation:08d}'
        folder.mkdir(parents=True, exist_ok=False)
        sealed_folder = self.root / 'sealed' / f'gen{generation:08d}'
        sealed_folder.mkdir(parents=True, exist_ok=True)
        receipt = str(folder / 'receipt.json')
        template = self.config['eval_template']
        spec = {
            **template,
            'model_config': {
                **template['model_config'], 'model': active['checkpoint']
            },
            'model': active['checkpoint'],
            'dev_paths': list(test_paths),
            'eval_rows_path': str(sealed_folder / 'eval.jsonl'),
            'eval_result_path': str(sealed_folder / 'eval_result.jsonl'),
            'evaluation_role': 'final_test',
            'receipt_path': receipt,
        }
        spec_path = folder / 'spec.json'
        atomic_json(spec_path, spec)

        def reused(step, job_id, depends_on):
            # A reused job carries no launch command; its plan_sha differs from the original
            # plan's, so the committed job_id must be named explicitly for reconciliation.
            return {
                **{
                    key: value
                    for key, value in step.items() if key != 'argv'
                }, 'reuse_job_id': job_id,
                'depends_on': depends_on
            }

        plan = {
            'schema_version':
            1,
            'id':
            f'test_panel_gen{generation}',
            'researcher_checkpoint':
            active['checkpoint'],
            'run_root':
            str(self.root),
            'capacity': {
                'gpus': self.config['gpus'],
                'cpu_slots': max(1, int(self.config.get('cpu_slots', 2)))
            },
            'steps': [
                reused(dev_step, dev_job, []),
                reused(selection_step, selection_job, [dev_step['id']]),
                {
                    'id':
                    'final_test',
                    'kind':
                    'eval',
                    'evaluation_role':
                    'final_test',
                    'gpus':
                    _world_size(template['distributed_config']),
                    'cwd':
                    str(folder),
                    'result_path':
                    receipt,
                    'argv': [sys.executable, SHIM, 'eval', str(spec_path)],
                    'inputs': [{
                        'path': str(spec_path),
                        'sha256': file_sha(spec_path)
                    }, {
                        'path': SHIM,
                        'sha256': file_sha(SHIM)
                    }],
                    'artifacts': [{
                        'path': receipt,
                        'json': [{
                            'field': '/status',
                            'op': 'eq',
                            'value': 'succeeded'
                        }]
                    }],
                    'depends_on': [selection_step['id']],
                },
            ],
        }
        harness = Harness(self.root / 'experiments' / ('panel-' + digest(plan)), plan, self.backend)
        harness.initialize()
        self.panel = harness
        self.event('test_panel_started', generation=generation)

    def reattach_panel(self):
        """Resume a controller crash mid-panel: the frozen plan rebuilds its own harness."""
        for state_file in sorted((self.root / 'experiments').glob('panel-*/state.json')):
            plan = read_json(state_file.parent / 'plan.json')
            harness = Harness(state_file.parent, plan, self.backend)
            if harness.load().get('status') not in TERMINAL:
                self.panel = harness
                return

    def tick_panel(self):
        if not self.panel:
            return
        harness = self.panel
        with harness.coordinator_lease(self.lease):
            state = harness.tick()
        if state['status'] in TERMINAL:
            self.event(
                'test_panel_finished',
                generation=harness.plan['steps'][-1]['result_path'].split('gen')[-1].split('/')[0],
                status=state['status'],
                receipt=harness.plan['steps'][-1]['result_path'] if state['status'] == 'completed' else None)
            self.panel = None

    def execute(self, name, args):
        # Repeating an identical call with identical arguments returns the identical result:
        # past a few diagnostic repeats the call is pure turn burn, so hard-stop it and point
        # back at the phase hint. experiment_status polls stay legal while the experiment is
        # mid-flight (the model has no sleep), so only a frozen terminal status counts there.
        if name == 'experiment_status':
            reply = self.status()
            if reply.get('status') in TERMINAL:
                self._status_polls = getattr(self, '_status_polls', 0) + 1
                if self._status_polls > 4:
                    return {
                        'error':
                        'the experiment is terminal (' + reply['status'] + ') and ' + str(self._status_polls)
                        + ' polls reported the same frozen status -- it '
                        'will not change by itself. ' + self._next_hint()
                    }
            return reply
        signature = name + ':' + json.dumps(args, sort_keys=True, ensure_ascii=False)
        self._repeats = getattr(self, '_repeats', {})
        self._repeats[signature] = self._repeats.get(signature, 0) + 1
        if self._repeats[signature] > 3:
            return {
                'error':
                'This exact call has repeated ' + str(self._repeats[signature])
                + ' times with identical arguments and returns the same result every time -- '
                'change the arguments or take a different action. ' + self._next_hint()
            }
        if name == 'read_file':
            path = self.path(args['path'])
            lines = path.read_text().splitlines()
            offset = args.get('offset', 0)
            # The digest covers the whole file regardless of offset/limit: one read is enough
            # to cite the file in review/plan inputs (the review binds that sha for real).
            return {
                'content': '\n'.join(lines[offset:offset + 200])[:24000],
                'total_lines': len(lines),
                'sha256': file_sha(path)
            }
        if name == 'write_file':
            path = self.path(args['path'], write=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.harness() and self.harness().load().get('status') not in TERMINAL:
                raise ValueError('Preserve active experiment inputs; wait for its receipt')
            content = args['content']
            if not isinstance(content, str):
                # A JSON file's content IS JSON: the researcher hands over the object and the
                # loop encodes it -- demanding a doubly-escaped string only burns turns on
                # escaping the researcher keeps getting wrong.
                if isinstance(content, (dict, list)) and path.suffix == '.json':
                    content = json.dumps(content, ensure_ascii=False, indent=2)
                else:
                    raise ValueError('content must be a string; json.dumps objects before writing them')
            path.write_text(content)
            return {'path': str(path), 'sha256': file_sha(path)}
        if name == 'submit_experiment_plan':
            self._status_polls = 0
            self._repeats = {}
            return self.submit(**args)
        if name == 'complete_review':
            path = self.path(args['path'])
            lineage = self.checkpoints.load()
            self.state['review'] = validate_review(
                path,
                lineage['checkpoint'],
                self.completed_artifacts(),
                generation=lineage['generation'],
                data_roots=self.config.get('read_roots'))
            self.state['phase'] = 'design'
            self.save()
            return self.state['review']
        if name == 'adopt_checkpoint':
            return self.adopt(**args)
        raise ValueError('Unknown tool: ' + name)

    def tick(self):
        harness = self.harness()
        if harness and harness.load().get('status') not in TERMINAL:
            with harness.coordinator_lease(self.lease):
                state = harness.tick()
            observed = self.state.setdefault('observed_steps', {})
            for step in harness.plan['steps']:
                entry = state['steps'][step['id']]
                key = harness.plan_sha + ':' + step['id']
                signature = [entry['status'], entry.get('progress_value')]
                if observed.get(key) != signature:
                    if entry['status'] in ('succeeded', 'failed', 'blocked'):
                        self.event(
                            'task_completed',
                            job_id=entry.get('job_id'),
                            status=entry['status'],
                            task_kind=step['kind'])
                    elif entry['status'] == 'running':
                        self.event('process_started', job_id=entry.get('job_id'), task_kind=step['kind'])
                    if step['kind'] == 'sft' and step.get(
                            'progress', {}).get('field') in ('/optimizer_updates', '/optimizer_update',
                                                             '/step') and 'progress_value' in entry:
                        self.event('training_step', optimizer_updates=entry['progress_value'])
                    observed[key] = signature
            self.save()
            if state['status'] not in TERMINAL:
                self.tick_panel()
                return 'waiting_for_receipt'
        self.tick_panel()
        resources = self.backend.active_resources()
        if resources.get('uncertain') or resources.get('gpus', 0):
            return 'waiting_for_receipt'
        active = self.checkpoints.load()
        if active['generation'] != self.state['generation']:
            self.state.update(generation=active['generation'], phase='review', review=None)
        # A crash can happen after dispatch/adoption but before saving the tool reply.
        # Receipts and checkpoint state are authoritative; do not replay those actions.
        pending = {}
        for message in self.history:
            if message['role'] == 'assistant':
                pending = {call['id']: call for call in message.get('tool_calls', [])}
            elif message['role'] == 'tool':
                pending.pop(message['tool_call_id'], None)
        for ident in pending:
            self.history.append({
                'role':
                'tool',
                'tool_call_id':
                ident,
                'content':
                json.dumps({
                    'interrupted':
                    'Controller resumed; inspect actual experiment/selection state. Action was not replayed.'
                })
            })
        if pending:
            self.save()
        request = Path(self.config['request_file']).read_text() if self.config.get('request_file') else ''
        messages = [
            {
                'role':
                'system',
                'content':
                'You are the selected researcher. Review actual paired errors and encoded supervision, design '
                'small post-training experiments on the audited pool, and inspect real receipts. Independent dev '
                'selects among the candidate checkpoints a training step saved; final test reports acceptance. '
                'Keep test examples out of training. Read the local contracts before writing review/plan JSON. '
                'After adoption all decisions use the selected trained checkpoint. Use tools to execute, inspect '
                'failures and repair.'
            },
            {
                'role': 'user',
                'content': request
            },
            *self.history,
            {
                'role':
                'user',
                'content':
                json.dumps({
                    'checkpoint':
                    active['checkpoint'],
                    'generation':
                    active['generation'],
                    'workspace':
                    str(self.work),
                    'state':
                    self.state,
                    'experiment':
                    self.status(),
                    # Phase-driven next action: the contracts hold the full protocol, but a turn-local
                    # pointer keeps a fresh researcher from drifting between the phase transitions.
                    'next':
                    self._next_hint(),
                    'test_panel': ({
                        'status': self.panel.load()['status'],
                        'plan': str(self.panel.directory)
                    } if self.panel else None),
                    'contracts':
                    self.config['contracts']
                })
            }
        ]
        response = self.policy.complete(active['checkpoint'], messages, TOOLS)
        if response['checkpoint'] != active['checkpoint']:
            raise ValueError('Research inference used a different checkpoint')
        message = response['message']
        self.history.append(message)
        self.save()
        self.event(
            'research_turn',
            generation=active['generation'],
            checkpoint=active['checkpoint'],
            usage=response.get('usage', {}))
        generation = active['generation']
        for call in message.get('tool_calls', []):
            try:
                if self.checkpoints.load()['generation'] != generation:
                    result = {'deferred': 'Checkpoint adopted; the updated researcher must decide the next action'}
                else:
                    result = self.execute(call['function']['name'], call['function']['arguments'])
            except Exception as exc:
                result = {'error': f'{type(exc).__name__}: {exc}'}
            self.history.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result)})
            self.save()
        return 'researching'

    def run(self, max_turns=None):
        with (self.root / '.coordinator.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lease = lock
            try:
                turns = 0
                while not (self.root / 'STOP_REQUESTED').exists() and (max_turns is None or turns < max_turns):
                    if self.checkpoints.load()['generation'] >= int(self.config.get('max_generations', 10**9)):
                        self.event('run_finished', reason='rsi_max_generations reached')
                        break
                    status = self.tick()
                    turns += status == 'researching'
                    if status == 'waiting_for_receipt':
                        time.sleep(2)
                    # A degenerate researcher can repeat one refused call forever past the guard:
                    # every repeat is a full-history LLM turn, so stop the budget here instead of
                    # replaying the same frozen exchange for the remaining turns.
                    stuck = max(self._repeats.values()) if getattr(self, '_repeats', None) else 0
                    if stuck > 12 or getattr(self, '_status_polls', 0) > 12:
                        self.event(
                            'run_stopped',
                            reason='the same refused call keeps repeating; '
                            'the remaining turn budget would only '
                            'replay the same exchange')
                        break
                # Any stop (generations ceiling, STOP file, turn budget) must not abandon a
                # panel that is already mid-flight: the worker finishes, the controller files it.
                while self.panel and self.panel.load().get('status') not in TERMINAL:
                    self.tick_panel()
                    time.sleep(2)
            finally:
                self.policy.close()
                self.lease = None
