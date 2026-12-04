# Copyright (c) ModelScope Contributors. All rights reserved.
"""F13 (gap_20261129) — 03-F-5 (U5c:16): the plugins.mdx reward examples really run, PR tier.

Execs the FIRST python block of each plugins.mdx (en + zh) against the real product registry,
then scores the documented boundary cases:
  en ``length_bonus``: completion 'x'*101 -> 1.0, 'x'*100 -> 0.0 (the doc's >100 threshold);
  zh ``math_bonus``:   solution '42' present in the completion -> 1.0, absent -> 0.0.
Oracle: the threshold arithmetic hand-computed from the doc prose — not another product path.
Also pins ``swift.dev.utils.plugin.__doc__`` naming ``RewardRule`` (not the retired ORM /
RewardPlugin names).

Reverse (single input point): re-exec a copy of the en block with the threshold perturbed
(>100 -> >1000) under a scratch name; the SAME boundary input must then score 0.0, proving the
assertion reads the executed code rather than a hardcoded expectation.

Registry hygiene: entries added by the exec are removed afterwards (other chains share this tree).
CPU-only, unmarked L1.
"""
import re
from pathlib import Path

import pytest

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


def test_en_docs_length_bonus_boundary(registry_snapshot):
    from swift.dev.reward import RewardRule
    source = _first_python_block('docs/v5/source_en/interfaces/plugins.mdx')
    _exec_block(source)
    cls = registry_snapshot['length_bonus']
    assert issubclass(cls, RewardRule)
    rule = cls(args=None)
    assert rule([_trajectory('x' * 101)]) == [1.0]
    assert rule([_trajectory('x' * 100)]) == [0.0]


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


def test_en_docs_reverse_perturbed_threshold_flips_the_boundary(registry_snapshot):
    """Reverse: threshold >100 -> >1000 in a scratch copy; 'x'*101 must now score 0.0."""
    source = _first_python_block('docs/v5/source_en/interfaces/plugins.mdx')
    perturbed = source.replace('> 100', '> 1000').replace("'length_bonus'", "'length_bonus_f13_rev'")
    assert perturbed != source
    _exec_block(perturbed)
    rule = registry_snapshot['length_bonus_f13_rev'](args=None)
    assert rule([_trajectory('x' * 101)]) == [0.0]  # the green case above would go RED here
    assert rule([_trajectory('x' * 1001)]) == [1.0]
