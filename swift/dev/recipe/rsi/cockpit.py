# Copyright (c) ModelScope Contributors. All rights reserved.
"""The prepare stage's cockpit: the pluggable inner harness that authors training rows.

One argv, one task JSON, one receipt: ``python cockpit.py <implementation> <task>`` runs
inside the workspace with the task's ``mode`` deciding where rows come from -- ``self``
re-stamps rows the researcher already wrote, ``api`` runs a lightweight agent loop over the
configured OpenAI-compatible endpoint whose tool calls author rows in the workspace. Every
produced row leaves with a cockpit-issued ``source`` stamp, so a row's origin is decided by
the cockpit, never by whoever wrote it. The agent's full request/reply stream lands beside
the output as ``trajectory.jsonl``: audit material, while the rows are the training material.
"""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

# The step's argv runs in a fresh subprocess that never sees the worker_entry splice:
# append the branch checkout onto twinkle's search path before importing the harness module.
_extra = os.environ.get('RSI_HARNESS_TWINKLE_ROOT')
if _extra:
    import twinkle
    _splice = str(Path(_extra) / 'twinkle')
    if _splice not in twinkle.__path__:
        twinkle.__path__.append(_splice)
from twinkle.harness.engine import atomic_json, read_json  # noqa: E402

API_KEY_ENV = 'RSI_DATA_API_KEY'
AGENT_MAX_TURNS = 12
RUN_TIMEOUT = 60
SYNTH_SEED_ROWS = 5
TRAJECTORY_NAME = 'trajectory.jsonl'

SYNTH_PROMPT = ('Author {count} training rows as jsonl, one row per line, no markdown fences and no '
                'commentary. Each row is {{"messages": [{{"role": ..., "content": ...}}, ...]}} -- a '
                'complete conversation starting with a user turn; tool turns are allowed.\n'
                'Task: {instruction}\n{capabilities}{seed}')

TOOLS_SPEC = [
    {
        'type': 'function',
        'function': {
            'name': 'write_file',
            'description': 'Write text into the workspace. Writing the task\'s output path records the content as the '
            'final data rows (one json row per line, replacing earlier rows); other paths write normally.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {
                        'type': 'string'
                    },
                    'content': {
                        'type': 'string'
                    }
                },
                'required': ['path', 'content']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'read_file',
            'description': 'Read a workspace file (seed rows, drafts, checks).',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {
                        'type': 'string'
                    }
                },
                'required': ['path']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'run_python',
            'description': 'Run a short python snippet with the workspace as cwd (read-only checks, '
            'row validation). Sixty-second budget.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'code': {
                        'type': 'string'
                    }
                },
                'required': ['code']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'data_synthesize',
            'description': 'Ask the API model itself for {count} fresh rows in one call; appended to '
            'the rows you recorded with write_file.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'instruction': {
                        'type': 'string'
                    },
                    'count': {
                        'type': 'integer'
                    }
                },
                'required': ['instruction', 'count']
            }
        }
    },
]


def _inside(value, root, label):
    """A task path must be absolute and stay inside the workspace the cockpit runs in."""
    if not isinstance(value, str) or not value:
        raise ValueError(f'task[{label!r}] must be a nonempty absolute path')
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f'task[{label!r}] must be an absolute path')
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'task[{label!r}] is outside the workspace')


def validate_task(task, workspace):
    """The task JSON's shape; every path the cockpit will read or write stays in the workspace."""
    if not isinstance(task, dict):
        raise ValueError('the task must be a JSON object')
    mode = task.get('mode')
    if mode not in ('self', 'api'):
        raise ValueError("task['mode'] must be 'self' (rows already written) or 'api' (agent authors them)")
    for key in ('output_path', 'receipt_path'):
        _inside(task.get(key), workspace, key)
    if Path(task['output_path']).resolve() == Path(task['receipt_path']).resolve():
        raise ValueError("task['receipt_path'] must differ from output_path: the receipt would overwrite the rows")
    if Path(task['output_path']).name == TRAJECTORY_NAME:
        raise ValueError(f'output_path must not be named {TRAJECTORY_NAME}: '
                         'the api trajectory would overwrite the rows')
    if mode == 'self':
        if not task.get('rows_path'):
            raise ValueError("mode 'self' needs task['rows_path']: the rows the researcher authored")
        _inside(task['rows_path'], workspace, 'rows_path')
    else:
        if not task.get('instruction'):
            raise ValueError("mode 'api' needs task['instruction']: the agent's authoring goal")
        if task.get('seed_rows_path'):
            _inside(task['seed_rows_path'], workspace, 'seed_rows_path')
    quota = task.get('quota')
    if quota is not None:
        if not isinstance(quota, dict) or type(quota.get('rows')) is not int or quota['rows'] < 1:
            raise ValueError("task['quota'], when present, needs a positive integer 'rows'")


def _row_ok(row):
    """A training row: a nonempty conversation whose first turn is the user's."""
    if not isinstance(row, dict):
        return False
    messages = row.get('messages')
    if not isinstance(messages, list) or not messages:
        return False
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get('role'), str) \
                or not isinstance(message.get('content'), str):
            return False
    return messages[0]['role'] == 'user'


def _read_rows(path):
    """Rows from a jsonl file; anything malformed is a loud failure, not a silently dropped row."""
    rows = []
    with open(path, encoding='utf-8') as handle:
        for index, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{index} is not json: {exc}') from exc
            if not _row_ok(row):
                raise ValueError(f'{path}:{index} is not a data row (nonempty "messages" starting with user)')
            rows.append(row)
    if not rows:
        raise ValueError(f'{path} holds no data rows')
    return rows


def _atomic_jsonl(path, rows):
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def _stamp(rows, source):
    """The cockpit owns every produced row's origin: whatever the row claimed before is replaced."""
    for row in rows:
        row['source'] = source
    return rows


def _run_root(workspace):
    """The run root is the nearest ancestor (or the workspace itself) holding config.json."""
    for candidate in [workspace, *workspace.parents]:
        if (candidate / 'config.json').exists():
            return candidate
    return workspace


def _client(base, key):
    """The OpenAI-compatible client factory; tests patch this to feed canned responses."""
    from openai import OpenAI

    return OpenAI(base_url=base, api_key=key)


def _synthesize_rows(client, model, instruction, count, seed_rows, capabilities):
    seed = ''
    if seed_rows:
        seed = 'Follow the shape of these examples:\n' + '\n'.join(
            json.dumps(row, ensure_ascii=False) for row in seed_rows) + '\n'
    caps = f'Cover these capabilities: {", ".join(capabilities)}.\n' if capabilities else ''
    prompt = SYNTH_PROMPT.format(count=count, instruction=instruction, capabilities=caps, seed=seed)
    reply = client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': prompt}])
    text = reply.choices[0].message.content or ''
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if _row_ok(row):
            rows.append(row)
    return rows[:count]


def _snapshot(message):
    """One reply as a plain dict for the trajectory file (tool calls included verbatim)."""
    snapshot = {'role': message.role, 'content': message.content}
    if getattr(message, 'tool_calls', None):
        snapshot['tool_calls'] = [{
            'id': call.id,
            'function': {
                'name': call.function.name,
                'arguments': call.function.arguments
            }
        } for call in message.tool_calls]
    return snapshot


def _agent_loop(task, workspace, config):
    """The api mode's worker: an agent that authors rows with the workspace as its desk.

    Each turn's request and reply append to ``trajectory.jsonl``; the rows it recorded via
    write_file (replacing semantics) plus its data_synthesize additions come back as the
    run's product. A turn without a tool call ends the loop -- the reply is the sign-off.
    """
    base, model = config.get('data_api_base'), config.get('data_api_model')
    if not base or not model:
        raise ValueError('config.json needs data_api_base/data_api_model for api mode')
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise ValueError(f'{API_KEY_ENV} is not set: the cockpit agent cannot call the data API')
    client = _client(base, key)
    quota = task.get('quota') or {}
    target = quota.get('rows')
    seed_rows = _read_rows(task['seed_rows_path'])[:SYNTH_SEED_ROWS] if task.get('seed_rows_path') else []
    output = Path(task['output_path']).resolve()
    system = ("You are the data-authoring agent inside a research run's cockpit. Your product is training "
              'rows: jsonl lines of {"messages": [...], ...}, each a complete conversation starting with a '
              f'user turn. Record the final rows with write_file to {output} (one row per line; writing it '
              f"again replaces earlier rows) and add more with data_synthesize. Goal: {task['instruction']}. "
              f'Target rows: {target}. You may check your rows with run_python. Finish by replying without '
              'a tool call.')
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': task['instruction']}]
    trajectory_path = output.parent / TRAJECTORY_NAME
    trajectory = []
    authored, synthesized = [], []
    for turn in range(AGENT_MAX_TURNS):
        reply = client.chat.completions.create(model=model, messages=messages, tools=TOOLS_SPEC, tool_choice='auto')
        message = reply.choices[0].message
        trajectory.append({'turn': turn, 'messages': [dict(item) for item in messages], 'reply': _snapshot(message)})
        if not getattr(message, 'tool_calls', None):
            break
        messages.append({
            'role':
            'assistant',
            'content':
            message.content or '',
            'tool_calls': [{
                'id': call.id,
                'type': 'function',
                'function': {
                    'name': call.function.name,
                    'arguments': call.function.arguments
                }
            } for call in message.tool_calls]
        })
        for call in message.tool_calls:
            try:
                arguments = json.loads(call.function.arguments or '{}')
                result = _tool(
                    call.function.name, arguments, workspace, task, {
                        'client': client,
                        'model': model,
                        'seed_rows': seed_rows,
                        'authored': authored,
                        'synthesized': synthesized,
                    })
            except Exception as exc:  # a broken tool call is a tool result, not a dead agent
                result = f'error: {type(exc).__name__}: {exc}'
            messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': result})
    _atomic_jsonl(str(trajectory_path), trajectory)
    rows = authored + synthesized
    if not rows:
        raise ValueError('the cockpit agent produced no data rows')
    return rows, trajectory_path


def _tool(name, args, workspace, task, state):
    """One tool call's execution; every outcome returns as text the agent can read."""
    if name == 'write_file':
        content = args.get('content')
        if not isinstance(content, str):
            return 'error: content must be a string'
        raw = args.get('path')
        if not isinstance(raw, str) or not Path(raw).is_absolute():
            return 'error: path must be an absolute workspace path'
        resolved = Path(raw).resolve()
        if resolved == Path(task['output_path']).resolve():
            try:
                rows = [json.loads(line) for line in content.splitlines() if line.strip()]
            except json.JSONDecodeError as exc:
                return f'error: not jsonl: {exc}'
            bad = [index for index, row in enumerate(rows) if not _row_ok(row)]
            if bad:
                return ('error: rows {} are not data rows (nonempty "messages" starting with a user '
                        'turn)').format(bad)
            state['authored'][:] = rows
            return f'recorded {len(rows)} rows; the cockpit writes the output file itself at the end'
        if not resolved.is_relative_to(workspace):
            return 'error: path is outside the workspace'
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding='utf-8')
        return f'wrote {len(content)} bytes to {raw}'
    if name == 'read_file':
        raw = args.get('path')
        if not isinstance(raw, str) or not Path(raw).is_absolute() \
                or not Path(raw).resolve().is_relative_to(workspace):
            return 'error: path must be an absolute workspace path'
        text = Path(raw).resolve().read_text(encoding='utf-8')
        return text[:20000]
    if name == 'run_python':
        code = args.get('code')
        if not isinstance(code, str):
            return 'error: code must be a string'
        try:
            proc = subprocess.run([sys.executable, '-c', code],
                                  cwd=str(workspace),
                                  capture_output=True,
                                  text=True,
                                  timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            return 'error: the snippet exceeded its 60-second budget'
        stdout = (proc.stdout or '')[-4000:]
        stderr = (proc.stderr or '')[-4000:]
        return f'exit={proc.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}'
    if name == 'data_synthesize':
        count = args.get('count')
        if type(count) is not int or count < 1:
            return 'error: count must be a positive integer'
        instruction = args.get('instruction')
        if not isinstance(instruction, str) or not instruction:
            return 'error: instruction must be a nonempty string'
        quota = task.get('quota') or {}
        rows = _synthesize_rows(state['client'], state['model'], instruction, count, state['seed_rows'],
                                quota.get('capabilities') or [])
        state['synthesized'].extend(rows)
        return f'synthesized {len(rows)} rows (synthesized total {len(state["synthesized"])})'
    return f'error: unknown tool {name!r}'


def _execute_builtin(task, workspace, run_root):
    """The 'agent' implementation: mode self re-stamps, mode api runs the authoring loop."""
    if task['mode'] == 'self':
        return _read_rows(task['rows_path']), {'status': 'succeeded', 'mode': 'self', 'source_rows': task['rows_path']}
    rows, trajectory_path = _agent_loop(task, workspace, read_json(str(Path(run_root) / 'config.json')))
    return rows, {
        'status': 'succeeded',
        'mode': 'api',
        'trajectory': str(trajectory_path),
    }


def _run_custom(name, task, workspace):
    """A dotted 'pkg.mod:func' implementation: run_cockpit(task, run_root) -> receipt dict."""
    module_name, _, func_name = name.partition(':')
    func = getattr(importlib.import_module(module_name), func_name)
    return func(task, str(_run_root(workspace)))


def main(argv=None):
    """Cockpit entry: validate the task, dispatch to the implementation, stamp and file rows.

    A failure writes a ``failed`` receipt (when the task named one) and exits non-zero, so
    the harness records the step as failed and the researcher reads the receipt to repair.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    name, task_path = argv[0], argv[1]
    workspace = Path.cwd().resolve()
    task = read_json(task_path)
    validate_task(task, workspace)
    try:
        if name == 'agent':
            rows, receipt = _execute_builtin(task, workspace, _run_root(workspace))
        else:
            receipt = _run_custom(name, task, workspace)
            rows = _read_rows(task['output_path'])
        rows = _stamp(rows, f"cockpit:{task['mode']}")
        _atomic_jsonl(task['output_path'], rows)
        receipt.setdefault('rows_written', len(rows))
        receipt['implementation'] = name
        atomic_json(task['receipt_path'], receipt)
        return 0
    except Exception as exc:
        atomic_json(task['receipt_path'], {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'})
        raise SystemExit(1)


if __name__ == '__main__':
    raise SystemExit(main())
