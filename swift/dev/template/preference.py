# Copyright (c) ModelScope Contributors. All rights reserved.
"""Preference / KTO batch-encoding policy shared by every encoder of paired data.

The recipe's ``PreferenceBatchEncoder`` and the canvas's ``encode`` node both turn raw rows into
(chosen, rejected) features; the decisions that are NOT about a particular caller live here so the
two can never drift: which completion a KTO row is, how the mismatched KL batch is paired, and how
an over-length synthesized pair is truncated. The callers keep what IS theirs: which template
instance encodes, the row -> sample conversion, and the shape they read the result in.
"""
from __future__ import annotations

from typing import Any, Callable, List, Sequence

__all__ = ['encode_kto_pair', 'last_assistant_content', 'mismatched_completions']


def last_assistant_content(row: dict) -> Any:
    """The completion of a KTO row: the content of its final (assistant) message."""
    messages = row.get('messages') or []
    if not messages or messages[-1].get('role') != 'assistant':
        raise ValueError('KTO rows must end with an assistant completion (last message '
                         f"role='assistant'); got messages={messages!r}.")
    return messages[-1]['content']


def mismatched_completions(completions: Sequence[Any]) -> List[Any]:
    """Pair every prompt with a completion from a DIFFERENT row (the KTO "KL batch").

    Each row takes the first completion in rotation order that differs from its own: a plain
    rotate-by-one would hand a row its own text whenever adjacent rows share a completion, which
    the template's user-input guard (rejected == response) then rejects.
    """
    n = len(completions)
    rotated: List[Any] = []
    for i, completion in enumerate(completions):
        for offset in range(1, n):
            candidate = completions[(i + offset) % n]
            if candidate != completion:
                rotated.append(candidate)
                break
        else:
            raise ValueError(
                f'KTO cannot build its mismatched KL batch from {n} row(s): z_KL pairs each prompt '
                'with a completion from a DIFFERENT row, but this batch has no two distinct completions '
                'to pair. Batch >= 2 with non-identical completions is intrinsic to the unpaired KTO '
                'objective -- raise the batch size (or shuffle the data) so the KL batch can be formed.')
    return rotated


def encode_kto_pair(template: Any, encode_pair: Callable[[], dict], encode_own: Callable[[], Any]) -> dict:
    """Encode one (chosen, mismatched-KL) pair, keeping the KL side within ``max_length``.

    The KL side is SYNTHESIZED by the caller (prompt_i + completion_j from a different row), so even
    when every user row fits ``max_length`` the mismatched pair can exceed it. z_KL is a detached
    reference point, not a training target -- an over-length synthesized pair must be truncated,
    not crash the run (TRL's KTO truncates its KL batch the same way). The chosen side keeps the
    user's truncation contract: ``encode_own`` runs first on a failure, so a genuinely over-length
    user row still raises / deletes per the configured strategy, and the fallback truncation can
    only ever touch the synthesized rejected side.
    """
    from twinkle.template.contract.types import MaxLengthError

    try:
        return encode_pair()
    except MaxLengthError:
        encode_own()  # raises again under 'raise' / 'delete' when the user's OWN row is over-length
        strategy = template.truncation_strategy
        template.truncation_strategy = 'right'
        try:
            return encode_pair()
        finally:
            template.truncation_strategy = strategy

