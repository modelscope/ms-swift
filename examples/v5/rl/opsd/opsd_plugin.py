# Copyright (c) ModelScope Contributors. All rights reserved.
"""OPSD dataset plugin: derives the privileged ``teacher_prompt`` column (question + reference solution).

Load with ``--external_plugins <this file>``; select ``--dataset opsd_numina`` or ``opsd_synthetic``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from datasets import Dataset as HfDataset

from swift.dev.dataset.loader import DatasetLoader, register_dataset

SYSTEM_PROMPT = 'Solve the problem step by step, and put your final answer within \\boxed{}.'

TRANSITION_PROMPT = ('After understanding the reference solution and the rationale behind each step, '
                     'now articulate your own step-by-step reasoning that derives the final answer.')

#: (problem, reference solution) pairs. ``_ROWS`` stands in for a real dataset's problem/solution columns.
_ROWS: List[Dict[str, str]] = [
    {
        'problem': 'What is 12 * 8?',
        'solution': '12 * 8 = 96, so the answer is 96.'
    },
    {
        'problem': 'What is 15 + 27?',
        'solution': '15 + 27 = 42, so the answer is 42.'
    },
    {
        'problem': 'A shop sells pens 3 for $2. How many dollars do 9 pens cost?',
        'solution': '9 pens is 9 / 3 = 3 groups of 3, and each group costs $2, so 3 * 2 = $6.'
    },
    {
        'problem': 'What is the area of a rectangle with sides 5 and 4?',
        'solution': 'Area = length * width = 5 * 4 = 20.'
    },
]


def _build_row(problem: str, solution: Optional[str]) -> Dict[str, Any]:
    """Student messages (question only) plus ``teacher_prompt``, the FULL replacement for the first user turn.

    No reference solution -> no ``teacher_prompt``; run_opsd rejects such datasets (the signal would be zero).
    """
    messages = [
        {
            'role': 'system',
            'content': SYSTEM_PROMPT
        },
        {
            'role': 'user',
            'content': problem
        },
    ]
    row: Dict[str, Any] = {'messages': messages}
    if solution:
        row['teacher_prompt'] = (f'{problem}\n\n'
                                 f'Here is a reference solution to this problem:\n{solution}\n\n'
                                 f'{TRANSITION_PROMPT}')
    return row


@register_dataset
class OPSDSyntheticLoader(DatasetLoader):
    """``--dataset opsd_synthetic``: standard messages rows plus ``teacher_prompt``, no hub access."""

    dataset_type = 'opsd_synthetic'

    def build_dataset(self, subset, split, **kwargs):
        rows = [_build_row(raw['problem'], raw.get('solution')) for raw in _ROWS]
        return HfDataset.from_list(rows)


def _numina_row(raw: Dict[str, Any]) -> Dict[str, Any]:
    """NuminaMath-TIR row -> OPSD row. Module-level (not a closure) so ``datasets.map`` can pickle it."""
    return _build_row(raw['problem'], raw.get('solution'))


@register_dataset
class OPSDNuminaLoader(DatasetLoader):
    """``--dataset opsd_numina``: hub-backed NuminaMath-TIR mapped through ``_numina_row``; ``#N`` slicing works."""

    dataset_type = 'opsd_numina'
    datasets = [('AI-MO/NuminaMath-TIR', 'AI-MO/NuminaMath-TIR')]
    tags = ('grpo', 'math', 'distill')

    def build_dataset(self, subset, split, **kwargs):
        raw = super().build_dataset(subset, split, **kwargs)
        return raw.map(_numina_row, remove_columns=['problem', 'solution'])
