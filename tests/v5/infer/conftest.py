# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fast-tier fixtures stay offline: with ``sampler='no'`` every prompt must be served from ``cache_files``."""
from typing import Any, Dict, List, Optional

import json
import pytest


def make_candidate(text: str, *, multi_turn: bool = False, messages: Optional[List[Dict[str,
                                                                                   Any]]] = None,
                   rollout_infos: Optional[Dict[str, Any]] = None, truncated: bool = False,
                   response_token_ids: Optional[List[int]] = None,
                   rollout_logprobs: Optional[List[float]] = None) -> Any:
    """Build one trajectory dict -- the shape emit and the candidate cache read.

    Emit reads ``messages`` and ``rollout_logps``; the ``rollout_logprobs`` kwarg maps onto the
    ``rollout_logps`` column. ``multi_turn`` is a row field, not an emit argument.
    """
    if messages is None:  # default shape: prompt + one assistant turn
        messages = [{'role': 'user', 'content': 'q'},
                    {'role': 'assistant', 'content': text}]
    trajectory: Dict[str, Any] = {
        'messages': messages,
        'rollout_infos': rollout_infos or {},
        'truncated': truncated,
        'response_token_ids': list(response_token_ids or []),
        'rollout_logps': list(rollout_logprobs or []),
    }
    if multi_turn:
        trajectory['multi_turn'] = True
    return trajectory


def write_cache_file(path: str, prompt_responses: List[tuple]) -> str:
    """Write a ``cache_files`` jsonl: one ``(prompt_messages, [response texts])`` pair per line.

    Each response becomes its own row (``messages`` = prompt + one assistant turn), the shape the
    candidate cache keys on via ``_prompt_key(messages[:-1])``.
    """
    with open(path, 'w', encoding='utf-8') as f:
        for prompt_messages, responses in prompt_responses:
            for response in responses:
                row = {'messages': list(prompt_messages) + [{'role': 'assistant', 'content': response}]}
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return path


class ScriptedSampler:
    """Sampler stub returning canned text: one response per (trajectory, sample), each with a
    ``sequences[0]`` carrying ``tokens`` / ``logprobs`` / ``decoded``."""

    def __init__(self, replies: Optional[List[str]] = None):
        self.replies = replies or ['answer']
        self.calls: List[Any] = []

    def sample(self, trajectories, params=None, *, sampling_params=None, **kwargs):
        from types import SimpleNamespace
        self.calls.append((trajectories, params or sampling_params))
        responses = []
        for index in range(len(trajectories)):
            text = self.replies[index % len(self.replies)]
            sequence = SimpleNamespace(
                tokens=[1, 2, 3], logprobs=[[(1, -0.1), (2, -0.2), (3, -0.3)]], decoded=text, stop_reason='stop')
            responses.append(SimpleNamespace(sequences=[sequence], prompt_token_ids=[9, 9]))
        return responses

    def sample_stream(self, trajectories, params=None, **kwargs):
        yield from self.sample(trajectories, params)

    def shutdown(self):
        pass

    def close(self):
        pass


@pytest.fixture
def patch_prompt_rows(monkeypatch):
    """Patch ``swift.dev.builder.load_prompt_only_rows`` to return a caller-supplied batch.

    Callers import it from ``swift.dev.builder`` at call time, so patch the attribute there.
    """

    def _patch(rows: List[Dict[str, Any]]):
        import swift.dev.builder as builders
        monkeypatch.setattr(builders, 'load_prompt_only_rows', lambda *a, **k: list(rows))
        return rows

    return _patch
