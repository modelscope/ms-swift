# Copyright (c) ModelScope Contributors. All rights reserved.
"""RSI loop building blocks shared by the orchestration layer and the harness step scripts.

The loop reshapes a frozen pool the model's prepare step acts on; every held-out answer is
checked by recomputation (the reply's stated number against the frozen answer), never by
trusting the model's word. The proposal schema and the action application live in
``swift.dev.recipe.rsi.audit_tools``; the loop config in ``swift.dev.config.rsi_config``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_NUMBER_RE = re.compile(r'-?\d+(?:\.\d+)?')
# No end-of-line anchor: replies may append units or punctuation after the number.
_ANSWER_LINE_RE = re.compile(r'Answer:\s*(-?\d+(?:\.\d+)?)', re.IGNORECASE)

_EVAL_SYSTEM = "Solve the problem. End your reply with 'Answer: <number>'."


def read_jsonl(paths: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def extract_json_objects(text: str) -> List[Dict[str, Any]]:
    """JSON objects from a model reply wherever they sit: bare JSON lines, code fences, or
    pretty-printed multi-line objects. Models fence-wrap constantly despite the prompt, so a
    streaming decoder scan replaces line-by-line parsing; malformed candidates are skipped."""
    objects: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos, size = 0, len(text)
    while pos < size:
        start = text.find('{', pos)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        pos = end
    return objects


def extract_number(text: str) -> Optional[float]:
    """The reply's stated result: the last 'Answer: <number>' match the training rows teach, else the last number."""
    text = text or ''
    answers = _ANSWER_LINE_RE.findall(text)
    if answers:
        return float(answers[-1])
    numbers = _NUMBER_RE.findall(text)
    if not numbers:
        return None
    try:
        return float(numbers[-1])
    except ValueError:
        return None


def norm_question(text: str) -> str:
    """Case- and whitespace-folded question text: the overlap-audit and paired-comparison key."""
    return ' '.join(text.lower().split())


def build_eval_row(question: str, answer: Any, capability: Optional[str] = None) -> Dict[str, Any]:
    """One held-out eval prompt; question/answer/capability survive the infer result for scoring."""
    row: Dict[str, Any] = {
        'messages': [
            {
                'role': 'system',
                'content': _EVAL_SYSTEM
            },
            {
                'role': 'user',
                'content': question.strip()
            },
        ],
        'question': question.strip(),
        'answer': answer,
    }
    if capability is not None:
        row['capability'] = capability
    return row


def latest_checkpoint(output_dir: str) -> Optional[str]:
    """The freshest checkpoint directory a finished training step left behind."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    candidates = [path for path in root.glob('checkpoint*') if path.is_dir()]
    if not candidates:
        return None
    return str(max(candidates, key=lambda path: path.stat().st_mtime).resolve())
