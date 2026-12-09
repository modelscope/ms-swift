# Copyright (c) ModelScope Contributors. All rights reserved.
"""External tool plugin: ``--external_plugins <this file> --tools calculator`` (also needs ``--max_turns``).

``ToolPlugin.build()`` returns twinkle Tools; each implements ``__call__(tool_name, arguments) -> str``
and ``tool_info()`` (the OpenAI-shaped function schema).
"""
from __future__ import annotations

import ast
import operator
from typing import Any, Dict, List

from swift.dev.utils.plugin import PluginRegistry, ToolPlugin
from twinkle.data_format.message import Tool as ToolInfo

# Only numbers and arithmetic operators are evaluated -- never names, calls or attributes -- so a
# completion cannot run arbitrary code through this tool (no eval/exec anywhere).
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_arith(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_arith(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_safe_arith(node.left), _safe_arith(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_safe_arith(node.operand))
    raise ValueError(f'unsupported expression: {ast.dump(node)}')


class _Calculator:
    """A minimal twinkle ``Tool``: evaluate an arithmetic expression, return the result as a string."""

    def __call__(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        expression = str(arguments.get('expression', ''))
        try:
            return str(_safe_arith(ast.parse(expression, mode='eval')))
        except Exception as exc:  # noqa: BLE001 - the observation is whatever the model reads back
            return f'Error: {type(exc).__name__}: {exc}'

    def tool_info(self) -> ToolInfo:
        return {
            'type': 'function',
            'function': {
                'name': 'calculator',
                'description': 'Evaluate an arithmetic expression (+ - * / // % **) and return the number.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'expression': {
                            'type': 'string',
                            'description': 'The arithmetic expression to evaluate, e.g. "2*(3+4)".'
                        }
                    },
                    'required': ['expression'],
                },
            },
        }


@PluginRegistry.register('tool', 'calculator')
class CalculatorTools(ToolPlugin):
    """Expose the calculator tool. Selected with ``--tools calculator`` after ``--external_plugins`` this file."""

    def build(self) -> List[Any]:
        # Stateless and touching no workspace; return [] to contribute nothing.
        return [_Calculator()]
