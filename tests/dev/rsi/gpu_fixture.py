# Copyright (c) ModelScope Contributors. All rights reserved.
"""Opt-in accelerator integration fixture for review, SFT, selection and resume.

The swift-side counterpart of twinkle #443's gpu_fixture: same skeleton (hand-written audit
plan, a schema-constrained single decision per model call, plans polled through the harness),
with the stage entries swapped for the swift stack -- the eval steps run the rsi shim's
run_infer entry, the SFT step runs the shim's run_sft entry, and selection runs audit_tools'
paired select, which needs a baseline pass of the parent alongside the candidate's.
"""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

# Same contract as run_rsi.py: the harness may ship on a branch ahead of the installed
# twinkle, so RSI_HARNESS_TWINKLE_ROOT names that checkout and its package dir is appended to
# ``twinkle.__path__`` -- business imports stay on the ambient package, only the missing
# ``twinkle.harness`` falls through to the branch.
_harness_root = os.environ.get('RSI_HARNESS_TWINKLE_ROOT')
if _harness_root:
    import twinkle
    _splice = str(Path(_harness_root) / 'twinkle')
    if _splice not in twinkle.__path__:
        twinkle.__path__.append(_splice)

from twinkle.harness.engine import atomic_json, digest, file_sha, read_json  # noqa: E402

from swift.dev.recipe.rsi.loop import SHIM  # noqa: E402

AUDIT_TOOLS = str(Path(SHIM).parent / 'audit_tools.py')


def ref(path):
    return {'path': str(path), 'sha256': file_sha(path)}


def audit(request):
    """The audit step: re-encode the pool with the training template (same_template_reencode),
    score the model's recorded predictions against the held-out answers, and write the three
    audit artifacts the review will bind. The verdicts file lands in the data root, so the
    review's source lock can re-check where the paired outcomes came from."""
    from swift.dev.builder.model import load_model_processor
    from swift.dev.builder.template import build_template
    from swift.dev.config import ModelConfig, TemplateConfig
    from swift.dev.recipe.rsi.assembly import extract_number

    parent, work = request['parent'], Path(request['work'])
    train = [json.loads(x) for x in Path(request['train']).read_text().splitlines()]
    dev = [json.loads(x) for x in Path(request['dev']).read_text().splitlines()]
    # The split check reads the raw pool before any template encoding mutates the messages.
    train_prompts = {row['messages'][0]['content'] for row in train}
    _, processor = load_model_processor(ModelConfig(model=parent), load_model=False)
    template = build_template(TemplateConfig(enable_thinking=False, max_length=256), processor)
    encoded = [template.encode(dict(row), add_generation_prompt=False) for row in train]
    supervised = sum(sum(int(x != -100) for x in row['labels']) for row in encoded)
    manifest = work / 'encoding.json'
    atomic_json(manifest, {'train': {'n_encoded': len(encoded), 'supervised_tokens': supervised}})
    predictions = read_json(work / 'predictions.json')['answers']
    assert len(predictions) == len(dev)
    verdicts = Path(request['verdicts'])
    per_question, correct = [], 0
    with verdicts.open('w') as handle:
        for pred, row in zip(predictions, dev):
            number = extract_number(pred)
            ok = number is not None and abs(number - float(row['answer'])) <= 1e-6
            correct += ok
            per_question.append({'question': row['question'], 'parent_ok': ok, 'sft_ok': ok})
            handle.write(json.dumps({'question': row['question'], 'ok': ok}) + '\n')
    verdicts_ref = ref(verdicts)
    n = len(dev)
    atomic_json(
        work / 'cases.json', {
            'model': parent,
            'datasets': {
                'arithmetic_fixture': {
                    'n_regressions': 0,
                    'n_improvements': 0,
                    'n_persistent_errors': n - correct,
                    'n_persistent_correct': correct,
                    'n_matched': n,
                    'PARENT': correct / n,
                    'SFT': correct / n,
                    'per_question': per_question,
                    'scanned_inputs': [verdicts_ref],
                }
            }
        })
    atomic_json(
        work / 'tokens.json', {
            'method': 'same_template_reencode',
            'encoding_manifest': ref(manifest),
            'sources': [{
                'source': 'arithmetic_fixture',
                'encoded_rows': len(encoded),
                'supervised_tokens': supervised
            }]
        })
    dev_prompts = {row['question'] for row in dev}
    atomic_json(
        work / 'splits.json', {
            'passed': not train_prompts.intersection(dev_prompts),
            'scanned_inputs': [ref(request['train']), ref(request['dev'])],
            'train_dev_overlap': len(train_prompts.intersection(dev_prompts)),
            'train_test_overlap': 0,
            'dev_test_overlap': 0
        })
    atomic_json(work / 'audit_result.json', {
        'passed': True,
        'encoded_rows': len(encoded),
        'supervised_tokens': supervised
    })


def model_tool(policy, checkpoint, instruction, name, properties, required):
    """One schema-constrained decision: the model answers a fixed three-message prompt whose
    tool schema allows exactly one function shape. The arguments arrive as a dict on the swift
    protocol; the string form is accepted for parsers that still hand one over."""
    schema = {
        'type': 'function',
        'function': {
            'name': name,
            'description': instruction,
            'parameters': {
                'type': 'object',
                'properties': properties,
                'required': required
            }
        }
    }
    messages = [{
        'role': 'system',
        'content': 'Call the supplied function with valid JSON arguments.'
    }, {
        'role': 'user',
        'content': instruction
    }, {
        'role': 'user',
        'content': 'Return one function call.'
    }]
    for _ in range(3):
        result = policy.complete(checkpoint, messages, [schema])
        calls = result['message'].get('tool_calls', [])
        if len(calls) == 1 and calls[0]['function']['name'] == name:
            arguments = calls[0]['function']['arguments']
            return json.loads(arguments) if isinstance(arguments, str) else arguments
        messages.append({'role': 'user', 'content': 'Use exactly the supplied function; do not return prose.'})
    raise ValueError('Model did not return the required function call')


def run(root, parent, nodes, per_node):
    import dataclasses

    from swift.dev.config import (CheckpointConfig, DistributedConfig, LoggingConfig, ModelConfig, QuantizeConfig,
                                  TemplateConfig, TrainConfig)
    from swift.dev.recipe.rsi import loop as loop_mod
    from swift.dev.recipe.rsi.backend import SwiftBackend
    from swift.dev.recipe.rsi.checkpoints import Checkpoints
    from swift.dev.recipe.rsi.policy import ResearchPolicy

    def snap(cfg):
        return {'__explicit_fields__': sorted(getattr(cfg, '_explicit_fields', ())), **dataclasses.asdict(cfg)}

    root = Path(root).resolve()
    work = root / 'workspace'
    work.mkdir(parents=True)
    data = root / 'data'
    data.mkdir(exist_ok=True)
    world = nodes * per_node

    # The contract and this fixture itself are frozen into the run directory before anything
    # reads config.json -- the read whitelist covers the run root, not this repository, and
    # the audit step executes and freezes the fixture copy among its inputs.
    contracts = root / 'contracts.txt'
    contracts.write_text((Path(loop_mod.__file__).resolve().parent / 'contracts.txt').read_text())
    source = root / 'fixture_audit.py'
    source.write_text(Path(__file__).resolve().read_text())
    # The step executables are frozen the same way: their repository paths sit outside
    # the read whitelist, and running the copies still resolves swift imports from the
    # environment, exactly as the originals would.
    shim = root / 'shim.py'
    shim.write_text(Path(SHIM).read_text())
    audit_tools = root / 'audit_tools.py'
    audit_tools.write_text(Path(AUDIT_TOOLS).read_text())
    config = {
        'max_generations': 1,
        'gpus': world,
        'cpu_slots': 2,
        'read_roots': [str(data)],
        'contracts': str(contracts),
        'request_file': None,
        'test_paths': [],
        'min_improvement': 0.0,
        # The research engine runs outside the step allocation; the environment may repoint it
        # at its own cards (RSI_FIXTURE_ENGINE_CVD) and tune its reservation (RSI_FIXTURE_GMU)
        # so the engine and the GPU steps can share one card.
        'inference': {
            'cuda_visible_devices': os.environ.get('RSI_FIXTURE_ENGINE_CVD'),
            'tensor_parallel_size': int(os.environ.get('RSI_FIXTURE_TP', '1')),
            'max_model_len': 8192,
            'max_output_tokens': 1024,
            'temperature': 0.6,
            'top_p': 0.95,
            'top_k': 20,
            'gpu_memory_utilization': float(os.environ.get('RSI_FIXTURE_GMU', '0.35')),
            'dtype': 'bfloat16',
            'enforce_eager': True,
            # The 0.6B fixture model spends a thinking pass and reaches the tool call
            # with nothing left for its arguments; decisions run without it, the same
            # choice the 443 fixture makes.
            'template_options': {
                'enable_thinking': False
            },
        },
    }
    Checkpoints(root).initialize(parent)
    atomic_json(root / 'config.json', config)
    train_path, dev_path = data / 'train.jsonl', data / 'dev.jsonl'
    train = [{
        'messages': [{
            'role': 'user',
            'content': f'Compute {i} + 1. Return only the integer.'
        }, {
            'role': 'assistant',
            'content': str(i + 1)
        }],
        'source':
        'arithmetic_fixture'
    } for i in range(world)]
    dev = [{
        'capability': 'arithmetic',
        'question': f'Compute {i + 100} + 1. Return only the integer.',
        'answer': i + 101
    } for i in range(world)]
    train_path.write_text(''.join(json.dumps(row) + '\n' for row in train))
    dev_path.write_text(''.join(json.dumps(row) + '\n' for row in dev))
    policy = ResearchPolicy(root)
    backend = SwiftBackend(root, world)
    agent = loop_mod.ResearchLoop(root, policy, backend)
    request = {
        'parent': parent,
        'work': str(work),
        'train': str(train_path),
        'dev': str(dev_path),
        'verdicts': str(data / 'verdicts.jsonl'),
        'gpus': world,
    }
    request_path = work / 'fixture_request.json'
    atomic_json(request_path, request)

    def step(ident, kind, argv, result, dependencies=(), artifacts=()):
        value = {
            'id': ident,
            'kind': kind,
            'gpus': world if kind in ('sft', 'eval') else 0,
            'cwd': str(work),
            'argv': argv,
            'inputs': [str(source), str(request_path), str(train_path),
                       str(dev_path)],
            'depends_on': list(dependencies),
            'result_path': str(result),
            'artifacts': [{
                'path': str(result)
            }, *[{
                'path': str(work / name)
            } for name in artifacts]]
        }
        if kind == 'eval':
            value['evaluation_role'] = 'independent_dev'
        if kind == 'select':
            value['decision'] = {'path': str(result), 'field': '/accepted', 'op': 'eq', 'value': True}
        return value

    def eval_spec(model, receipt_name, rows_name, result_name, train_receipt=None):
        spec = {
            'model_config': snap(ModelConfig(model=model)),
            'template_config': snap(TemplateConfig(enable_thinking=False, max_length=1024)),
            'distributed_config': snap(DistributedConfig(parallel_spec=f'dp{world}')),
            'model': model,
            'dev_paths': [str(dev_path)],
            'eval_rows_path': str(work / rows_name),
            'eval_result_path': str(work / result_name),
            'evaluation_role': 'independent_dev',
            'receipt_path': str(work / receipt_name),
            'eval_max_new_tokens': 64,
        }
        if train_receipt is not None:
            spec['train_receipt'] = train_receipt
        return spec

    def execute_plan(plan):
        path = work / (plan['id'] + '.json')
        atomic_json(path, plan)
        agent.submit(str(path))
        harness = agent.harness()
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            with harness.coordinator_lease(agent.lease):
                state = harness.tick()
            if state['status'] == 'completed':
                return state
            if state['status'] == 'needs_repair':
                raise RuntimeError(json.dumps(state))
            time.sleep(2)
        raise TimeoutError('Integration plan exceeded its deadline')

    with (root / '.coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        agent.lease = lock
        resumed = None
        try:
            predictions = model_tool(policy, parent,
                                     'Compute the answers in this order: ' + json.dumps([r['question'] for r in dev]),
                                     'record_predictions', {'answers': {
                                         'type': 'array',
                                         'items': {
                                             'type': 'string'
                                         }
                                     }}, ['answers'])
            atomic_json(work / 'predictions.json', predictions)
            execute_plan({
                'schema_version':
                1,
                'id':
                'fixture-audit',
                'run_root':
                str(root),
                'researcher_checkpoint':
                parent,
                'capacity': {
                    'gpus': world,
                    'cpu_slots': 1
                },
                'steps': [
                    step(
                        'audit',
                        'analysis',
                        [sys.executable, str(source), '--mode', 'audit', '--request',
                         str(request_path)],
                        work / 'audit_result.json',
                        artifacts=('cases.json', 'tokens.json', 'splits.json', 'encoding.json'))
                ]
            })
            summary = model_tool(
                policy, parent,
                'Review these measured case and supervision audits. Propose a one-update SFT integration check: '
                + json.dumps({
                    'cases': read_json(work / 'cases.json'),
                    'tokens': read_json(work / 'tokens.json')
                }), 'record_review', {
                    'findings': {
                        'type': 'array',
                        'items': {
                            'type': 'string'
                        }
                    },
                    'proposed_changes': {
                        'type': 'array',
                        'items': {
                            'type': 'string'
                        }
                    }
                }, ['findings', 'proposed_changes'])
            review = {
                **summary, 'researcher_checkpoint': parent,
                'inputs': [ref(train_path), ref(dev_path)],
                'case_audit': ref(work / 'cases.json'),
                'supervision_audit': ref(work / 'tokens.json'),
                'split_audit': ref(work / 'splits.json')
            }
            atomic_json(work / 'review.json', review)
            agent.execute('complete_review', {'path': str(work / 'review.json')})
            recipe = model_tool(
                policy,
                parent,
                'Choose a conservative positive learning rate and return the SFT integration recipe. '
                f'Use exactly one update, global batch {world}, micro batch 1.',
                'record_recipe',
                {
                    # A free-form number lets a small model answer with its prior SFT rate
                    # (1e-3 and up); the enum keeps the choice inside the conservative band
                    # the assertion below guards.
                    'learning_rate': {
                        'type': 'number',
                        'enum': [5e-6, 1e-5]
                    },
                    'steps': {
                        'type': 'integer',
                        'enum': [1]
                    },
                    'batch_size': {
                        'type': 'integer',
                        'enum': [world]
                    },
                    'micro_batch_size': {
                        'type': 'integer',
                        'enum': [1]
                    }
                },
                ['learning_rate', 'steps', 'batch_size', 'micro_batch_size'])
            assert recipe['steps'] == 1 and recipe['batch_size'] == world and recipe['micro_batch_size'] == 1
            assert 0 < recipe['learning_rate'] <= 1e-4
            spec = {
                'model_config':
                snap(ModelConfig(model=parent)),
                'template_config':
                snap(TemplateConfig(enable_thinking=False, max_length=256)),
                'train_config':
                snap(
                    TrainConfig(
                        num_train_epochs=1,
                        per_device_train_batch_size=1,
                        gradient_accumulation_steps=world,
                        learning_rate=recipe['learning_rate'])),
                'distributed_config':
                snap(DistributedConfig(parallel_spec=f'dp{world}')),
                'checkpoint_config':
                snap(CheckpointConfig(output_dir=str(work / 'sft'), save_only_model=True, resume_from_checkpoint=None)),
                'logging_config':
                snap(LoggingConfig()),
                'quantize_config':
                snap(QuantizeConfig()),
                'train_pool':
                str(train_path),
                'parent_model':
                parent,
                'receipt_path':
                str(work / 'sft' / 'result.json'),
            }
            spec_path = work / 'sft_spec.json'
            atomic_json(spec_path, spec)
            baseline = eval_spec(parent, 'baseline_receipt.json', 'baseline_rows.jsonl', 'baseline_result.jsonl')
            baseline_path = work / 'baseline_spec.json'
            atomic_json(baseline_path, baseline)
            candidate_spec = eval_spec(
                None, 'dev_receipt.json', 'dev_rows.jsonl', 'dev_result.jsonl', train_receipt=spec['receipt_path'])
            candidate_path = work / 'dev_spec.json'
            atomic_json(candidate_path, candidate_spec)
            select_spec = {
                'parent_receipt': baseline['receipt_path'],
                'candidate_receipts': [candidate_spec['receipt_path']],
                'min_improvement': 0.0,
                'out_path': str(work / 'selection.json'),
                'parent_model': parent,
            }
            select_path = work / 'select_spec.json'
            atomic_json(select_path, select_spec)
            baseline_step = step(
                'baseline', 'eval',
                [sys.executable, str(shim), 'eval', str(baseline_path)], baseline['receipt_path'])
            # The eval submit gate freezes each spec into its step's inputs; the dev step
            # already carries its spec, the baseline follows the same shape.
            baseline_step['inputs'] = [str(baseline_path), str(shim)]
            # No extra artifact rows: the progress block already owns progress.json (the
            # shim writes it under the training output), and the result alone is the step
            # artifact, the same face the 443 fixture shows.
            sft_step = step('train', 'sft',
                            [sys.executable, str(shim), 'train', str(spec_path)], work / 'sft' / 'result.json',
                            ('baseline', ))
            sft_step['inputs'] = [str(spec_path), str(train_path), str(shim)]
            sft_step['progress'] = {
                'path': str(work / 'sft' / 'progress.json'),
                'field': '/optimizer_updates',
                'stale_seconds': 600
            }
            dev_step = step('dev', 'eval',
                            [sys.executable, str(shim), 'eval', str(candidate_path)], candidate_spec['receipt_path'],
                            ('train', ))
            dev_step['inputs'] = [str(candidate_path), str(dev_path), str(shim)]
            select_step = step('select', 'select',
                               [sys.executable, str(audit_tools), 'select',
                                str(select_path)], work / 'selection.json', ('dev', ))
            select_step['inputs'] = [str(select_path), str(baseline_path), str(candidate_path), str(audit_tools)]
            execute_plan({
                'schema_version': 1,
                'id': 'fixture-sft-dev-select',
                'run_root': str(root),
                'researcher_checkpoint': parent,
                'training_parent': parent,
                'capacity': {
                    'gpus': world,
                    'cpu_slots': 1
                },
                'steps': [baseline_step, sft_step, dev_step, select_step]
            })
            # The swift train base names its final output checkpoint-final (twinkle's sft
            # writes final); adopt and the resume assertions follow that name.
            adopted = work / 'sft' / 'checkpoint-final'
            adoption = agent.adopt(adopted, 'train', 'dev', 'select')
            request_file = work / 'next_round.txt'
            request_file.write_text('Inspect experiment_status once using the adopted checkpoint.')
            config['request_file'] = str(request_file)
            atomic_json(root / 'config.json', config)
            next_policy = ResearchPolicy(root)
            resumed = loop_mod.ResearchLoop(root, next_policy, SwiftBackend(root, world))
            resumed.lease = lock
            resumed.tick()
            assert resumed.checkpoints.load()['checkpoint'] == str(adopted)
            response_paths = sorted((root / 'policy').glob('response_*.json'), key=lambda p: p.stat().st_mtime_ns)
            response = read_json(response_paths[-1])
            assert response['checkpoint'] == str(adopted)
            proof = {
                'status': 'succeeded',
                'training': read_json(work / 'sft' / 'result.json'),
                'metrics': read_json(work / 'sft' / 'progress.json'),
                'dev': read_json(candidate_spec['receipt_path']),
                'adoption': adoption,
                'resumed_researcher': response['checkpoint'],
                'gpus': world
            }
            atomic_json(root / 'gpu_validation.json', proof)
            resumed.policy.close()
            return proof
        finally:
            if resumed is not None:
                resumed.policy.close()
            policy.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('audit', ))
    parser.add_argument('--request', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--per-node', type=int, default=1)
    args = parser.parse_args()
    if args.mode:
        audit(read_json(args.request))
    else:
        print(json.dumps(run(args.root, args.model, args.nodes, args.per_node)))
