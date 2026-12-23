# Copyright (c) ModelScope Contributors. All rights reserved.
"""Export only typed execution metadata from the run's event stream; never conversation text.

The loop's event kinds map onto public event names, checkpoints and job ids become
per-run anonymous aliases, and only a fixed whitelist of numeric fields survives.
``test_panel_started``/``test_panel_finished`` -- the controller's post-adoption panel
events -- project as ``test_panel`` under the same anonymization rules.
"""
import hashlib
import json
import math
from pathlib import Path
from twinkle.harness.engine import atomic_json

KINDS = {
    'model_usage': 'inference',
    'research_turn': 'inference',
    'process_started': 'task_started',
    'task_completed': 'task_completed',
    'plan_submitted': 'plan_submitted',
    'checkpoint_adopted': 'checkpoint_adopted',
    'training_step': 'training_step',
    'test_panel_started': 'test_panel',
    'test_panel_finished': 'test_panel',
}
NUMBERS = ('input_tokens', 'output_tokens', 'seconds', 'optimizer_updates', 'input_tokens_per_second',
           'supervised_tokens_per_second', 'step_count', 'generation')


def export_trace(source, output):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError('Export must not overwrite the private source journal')
    rows, aliases, jobs = [], {}, {}
    snapshot = source.read_bytes()
    for line in snapshot.decode().splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue  # A writer may be appending the last line of a live journal.
        if not isinstance(value, dict) or value.get('kind') not in KINDS:
            continue
        row = {'event': KINDS[value['kind']]}
        if type(value.get('at')) in (int, float) and math.isfinite(value['at']):
            row['at'] = value['at']
        model = value.get('checkpoint', value.get('model'))
        if isinstance(model, str):
            aliases.setdefault(model, 'checkpoint_' + str(len(aliases)))
            row['checkpoint'] = aliases[model]
        if isinstance(value.get('job_id'), str):
            jobs.setdefault(value['job_id'], 'task_' + str(len(jobs)))
            row['task'] = jobs[value['job_id']]
        usage = value.get('usage', {})
        if not isinstance(usage, dict):
            usage = {}
        for key in NUMBERS:
            number = usage.get(key, value.get(key))
            if type(number) in (int, float) and math.isfinite(number) and number >= 0:
                row[key] = number
        status = value.get('status')
        if status in ('running', 'succeeded', 'failed', 'blocked', 'completed'):
            row['status'] = status
        stage = value.get('kind_of_task', value.get('task_kind'))
        if stage in ('analysis', 'prepare', 'baseline', 'sft', 'eval', 'select', 'report'):
            row['stage'] = stage
        rows.append(row)
    atomic_json(
        output, {
            'schema_version': 1,
            'source_sha256': hashlib.sha256(snapshot).hexdigest(),
            'projection': 'typed_execution_metadata',
            'events': rows
        })
    return len(rows)
