# Copyright (c) ModelScope Contributors. All rights reserved.
"""Execs the docs' plugin blocks against the real product registry; entries added by the exec are
removed afterwards (other chains share this tree)."""
import pytest
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def _first_python_block(rel):
    text = (REPO / rel).read_text(encoding='utf-8')
    match = re.search(r'```python\n(.*?)```', text, re.S)
    assert match, f'{rel}: no python block'
    return match.group(1)


def _exec_block(source):
    namespace = {}
    exec(compile(source, '<docs-plugin-block>', 'exec'), namespace)
    return namespace


@pytest.fixture
def registry_snapshot():
    import swift.dev.reward  # noqa: F401 -- registers the 'reward' plugin kind
    from swift.dev.utils.plugin import PluginRegistry
    entries = PluginRegistry.kind('reward').entries
    before = dict(entries)
    yield entries
    for key in list(entries):
        if key not in before:
            del entries[key]


def _trajectory(completion, **extras):
    row = {'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': completion}]}
    row.update(extras)
    return row


def test_en_docs_math_bonus_boundary(registry_snapshot):
    from swift.dev.reward import RewardRule
    source = _first_python_block('docs/v5/source_en/interfaces/plugins.mdx')
    _exec_block(source)
    cls = registry_snapshot['math_bonus']
    assert issubclass(cls, RewardRule)
    rule = cls(args=None)
    assert rule([_trajectory('the answer is 42', solution='42')]) == [1.0]
    assert rule([_trajectory('no idea', solution='42')]) == [0.0]


def test_zh_docs_math_bonus_boundary(registry_snapshot):
    from swift.dev.reward import RewardRule
    source = _first_python_block('docs/v5/source_zh/interfaces/plugins.mdx')
    _exec_block(source)
    cls = registry_snapshot['math_bonus']
    assert issubclass(cls, RewardRule)
    rule = cls(args=None)
    assert rule([_trajectory('the answer is 42', solution='42')]) == [1.0]
    assert rule([_trajectory('no idea', solution='42')]) == [0.0]


def test_plugin_docstring_names_reward_rule():
    import swift.dev.utils.plugin as plugin
    doc = plugin.__doc__ or ''
    assert 'RewardRule' in doc
    assert 'ORM' not in doc and 'RewardPlugin' not in doc


def test_en_docs_reverse_perturbed_membership_flips_the_boundary(registry_snapshot):
    """Reverse: membership ``in`` -> ``not in`` in a scratch copy; the matching answer must score 0.0."""
    source = _first_python_block('docs/v5/source_en/interfaces/plugins.mdx')
    perturbed = source.replace('answer in self.completion(t)',
                               'answer not in self.completion(t)').replace("'math_bonus'", "'math_bonus_f13_rev'")
    assert perturbed != source
    _exec_block(perturbed)
    rule = registry_snapshot['math_bonus_f13_rev'](args=None)
    assert rule([_trajectory('the answer is 42', solution='42')]) == [0.0]  # the green case above would go RED here
    assert rule([_trajectory('no idea', solution='42')]) == [1.0]
