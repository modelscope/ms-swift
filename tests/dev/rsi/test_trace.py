# Copyright (c) ModelScope Contributors. All rights reserved.
"""Trace export projection mirrored from twinkle #443's test_trace, on the swift module."""
import pytest

from swift.dev.recipe.rsi.trace import export_trace


def journal(tmp_path):
    lines = [
        '{"kind": "research_turn", "at": 1.0, "checkpoint": "model-a", "generation": 0,'
        ' "usage": {"input_tokens": 10, "output_tokens": 5, "seconds": 1.5, "prompt": "secret"}}',
        '{"kind": "process_started", "at": 2.0, "job_id": "job-1", "task_kind": "sft",'
        ' "argv": ["/private/path/train.py"]}',
        '{"kind": "task_completed", "at": 3.0, "job_id": "job-1", "status": "succeeded", "task_kind": "eval"}',
        '{"kind": "training_step", "at": 4.0, "optimizer_updates": 3, "workspace": "/run/workspace"}',
        '{"kind": "test_panel_started", "at": 5.0, "generation": 1, "checkpoint": "model-a"}',
        '{"kind": "run_stopped", "at": 6.0, "reason": "degenerate repeat"}',
        '{not json',
    ]
    source = tmp_path / 'events.jsonl'
    source.write_text('\n'.join(lines) + '\n')
    return source


def test_export_uses_typed_allowlist_and_excludes_prompts_paths_and_tool_arguments(tmp_path):
    source = journal(tmp_path)
    output = tmp_path / 'trace.json'
    count = export_trace(source, output)
    assert count == 5
    rows = output.read_text()
    assert 'secret' not in rows and '/private/path' not in rows and 'run_stopped' not in rows
    events = output.read_text()
    assert '"event": "inference"' in events and '"event": "test_panel"' in events
    assert '"checkpoint": "checkpoint_0"' in events and '"task": "task_0"' in events
    assert '"optimizer_updates": 3' in events


def test_export_never_overwrites_the_private_journal(tmp_path):
    source = journal(tmp_path)
    with pytest.raises(ValueError, match='overwrite'):
        export_trace(source, source)
