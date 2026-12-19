# Copyright (c) ModelScope Contributors. All rights reserved.
"""Self-improvement loop building blocks: the verifier, and prompt/metric helpers.

The RSI recipe keeps the auditable core small and execution-based (the loop config lives in
``swift.dev.config.rsi_config``):

- PROPOSE: the current model authors new arithmetic problems as JSON lines.
- VERIFY: an execution-based check keeps only problems whose expression really evaluates to the
  stated answer, whose operands are exactly the numbers the problem statement uses, and whose
  solution ends on the same number. Model claims are never trusted -- only recomputation is.
- EVALUATE: the held-out dev set is scored by the same recomputation discipline. The dev set is
  never touched by proposing or training, so a round that games its own training data still has
  to move the frozen dev number.
- ADOPT: a round replaces the active checkpoint only when dev accuracy does not regress.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: JSON object fields a proposer row must carry before verification looks at it.
PROPOSAL_FIELDS = ('question', 'expression', 'answer', 'solution')

_VERIFIER_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_VERIFIER_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_NUMBER_RE = re.compile(r'-?\d+(?:\.\d+)?')
# No end-of-line anchor: replies may append units or punctuation after the number.
_ANSWER_LINE_RE = re.compile(r'Answer:\s*(-?\d+(?:\.\d+)?)', re.IGNORECASE)

_PROPOSER_SYSTEM = ('You generate fresh arithmetic practice problems for a self-improvement loop. '
                    'Reply with JSON lines only, one object per line, no prose and no code fences.')

#: Two worked examples anchor the JSON shape; the verifier rejects anything that strays from it.
#: Neither problem overlaps the frozen dev set -- the proposer prompt must not leak its answers.
_PROPOSER_FEWSHOT = (
    '{"question": "A library has 720 books arranged on 9 shelves with the same number on each. '
    'How many books are on one shelf?", "expression": "720 / 9", "answer": 80, '
    '"solution": "720 / 9 = 80, so one shelf holds 80 books. Answer: 80"}',
    '{"question": "A gym charges 30 dollars per month. How much does a 14-month membership cost?", '
    '"expression": "30 * 14", "answer": 420, '
    '"solution": "30 * 14 = 420, so the membership costs 420 dollars. Answer: 420"}',
)

_EVAL_SYSTEM = "Solve the arithmetic problem. End your reply with 'Answer: <number>'."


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


def _eval_expression(node: ast.AST) -> float:
    """Recompute the proposer's expression; anything outside plain arithmetic is refused."""
    if isinstance(node, ast.Expression):
        return _eval_expression(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _VERIFIER_BINOPS:
        return _VERIFIER_BINOPS[type(node.op)](_eval_expression(node.left), _eval_expression(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _VERIFIER_UNARYOPS:
        return _VERIFIER_UNARYOPS[type(node.op)](_eval_expression(node.operand))
    raise ValueError(f'unsupported syntax: {ast.dump(node)}')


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


def verify_proposal(row: Dict[str, Any]) -> Tuple[bool, str]:
    """Recompute every claim in an authored problem; the model's word is never the check."""
    for key in PROPOSAL_FIELDS:
        if key not in row:
            return False, f'missing field {key}'
    question, expression, answer, solution = (row[k] for k in PROPOSAL_FIELDS)
    if not all(isinstance(x, str) and x.strip() for x in (question, expression, solution)):
        return False, 'question/expression/solution must be nonempty strings'
    if isinstance(answer, bool):
        return False, 'answer must be a finite number'
    if isinstance(answer, str):
        # Models quote answers ("23") far too often to reject; recompute against the number.
        try:
            answer = float(answer)
        except ValueError:
            return False, 'answer must be a finite number'
    if not isinstance(answer, (int, float)) or not math.isfinite(answer):
        return False, 'answer must be a finite number'
    try:
        tree = ast.parse(expression, mode='eval')
        computed = _eval_expression(tree)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        return False, f'expression rejected: {exc}'
    # A negative Pow base yields complex; isinstance must lead so isfinite/abs never see it.
    if isinstance(computed, complex) or not math.isfinite(computed) or abs(computed - float(answer)) > 1e-6:
        return False, f'expression {expression!r} evaluates to {computed}, not {answer}'
    # The statement's numbers must be exactly the expression's operands: a problem whose text
    # mentions 24 apples but computes 30 - 9 is self-contradicting data, not a hard problem.
    stated = sorted(float(x) for x in _NUMBER_RE.findall(question))
    operands = sorted(float(x.value) for x in ast.walk(tree) if isinstance(x, ast.Constant))
    if stated != operands:
        return False, f'question numbers {stated} differ from expression operands {operands}'
    if extract_number(solution) != float(answer):
        return False, 'solution does not end on the stated answer'
    return True, 'ok'


def build_proposer_messages(problems_per_prompt: int) -> List[Dict[str, str]]:
    """One proposer prompt; identical prompts at proposal temperature give the diversity."""
    examples = '\n'.join(_PROPOSER_FEWSHOT)
    user = (f'Write {problems_per_prompt} new arithmetic word problems as JSON lines, one object per line.\n'
            'Each object: {"question": ..., "expression": ..., "answer": ..., "solution": ...}\n'
            'Rules: the numbers stated in the question are exactly the operands of the expression; '
            'the expression is plain Python arithmetic that evaluates to the answer; the solution is a '
            'short worked derivation ending with "Answer: <number>".\n'
            'Vary the scenarios (shopping, travel, sharing, measuring) and the operators.\n'
            f'Examples:\n{examples}')
    return [{'role': 'system', 'content': _PROPOSER_SYSTEM}, {'role': 'user', 'content': user}]


def to_train_rows(verified: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Verified problems become SFT rows; the assistant text ends on 'Answer: <number>' so the
    eval-time extraction reads the same surface the training taught."""
    rows: List[Dict[str, Any]] = []
    for row in verified:
        solution = row['solution'].strip()
        if not _ANSWER_LINE_RE.search(solution):
            solution = f'{solution}\nAnswer: {row["answer"]}'
        rows.append({
            'messages': [
                {
                    'role': 'user',
                    'content': row['question'].strip()
                },
                {
                    'role': 'assistant',
                    'content': solution
                },
            ]
        })
    return rows


def build_eval_row(question: str, answer: Any) -> Dict[str, Any]:
    """One held-out eval prompt; question/answer survive the infer result for scoring."""
    return {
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


def accuracy_from_results(rows: List[Dict[str, Any]], total: Optional[int] = None) -> Tuple[float, int]:
    """Dev accuracy by recomputation: the reply's last number against the row's frozen answer.

    ``total`` sizes the denominator when result rows may be dropped -- an unparseable reply is a
    wrong answer, not an absent question -- and defaults to ``len(rows)``."""
    if not rows:
        raise ValueError('The dev-eval result is empty; check the infer log.')
    correct = 0
    for row in rows:
        reply, answer = row.get('response'), row.get('answer')
        if reply is None or answer is None:
            continue
        number = extract_number(reply)
        if number is not None and abs(number - float(answer)) <= 1e-6:
            correct += 1
    return correct / (total if total is not None else len(rows)), correct


def latest_checkpoint(output_dir: str) -> Optional[str]:
    """The freshest checkpoint directory a finished training step left behind."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    candidates = [path for path in root.glob('checkpoint*') if path.is_dir()]
    if not candidates:
        return None
    return str(max(candidates, key=lambda path: path.stat().st_mtime).resolve())
