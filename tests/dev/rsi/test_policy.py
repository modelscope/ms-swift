# Copyright (c) ModelScope Contributors. All rights reserved.
"""Context-fitting semantics mirrored from twinkle #443's test_policy, on the swift module."""
import pytest

from swift.dev.recipe.rsi.policy import fit_messages


class FakeTokenizer:

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=True):
        return {'input_ids': list(range(sum(len(m['content']) for m in messages)))}


def history():
    return [{
        'role': 'system',
        'content': 'sys'
    }, {
        'role': 'user',
        'content': 'goal'
    }, {
        'role': 'assistant',
        'content': 'old question'
    }, {
        'role': 'tool',
        'content': 'old answer'
    }, {
        'role': 'assistant',
        'content': 'new'
    }, {
        'role': 'tool',
        'content': 'reply'
    }, {
        'role': 'user',
        'content': 'current'
    }]


def test_context_fit_keeps_complete_tool_exchanges_and_current_state():
    fitted = fit_messages(history(), [], FakeTokenizer(), 25)
    texts = [m['content'] for m in fitted]
    assert 'old question' not in texts and 'old answer' not in texts
    assert 'new' in texts and 'reply' in texts and 'current' in texts


def test_current_state_too_large_returns_concrete_error():
    with pytest.raises(ValueError, match='exceed'):
        fit_messages(history(), [], FakeTokenizer(), 10)
