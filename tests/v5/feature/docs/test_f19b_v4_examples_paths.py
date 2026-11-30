# Copyright (c) ModelScope Contributors. All rights reserved.
"""F19(b): every ``examples/...`` path referenced under docs/v4 resolves on this checkout.

Same scan as test_v4_examples_reference_existing_example_paths, but over the v4 DOCUMENTATION tree
(docs/v4/**/*.md) instead of the examples tree. A dangling reference is a path the reader cannot
open. The two Decision.md references to ``ablation_jev_confidence.py`` are a REGISTERED doc defect
(the script was never committed; no safe rename target exists) -- allowlisted until the doc owner
adds the script or corrects the reference. Any NEW dangling path fails this guard.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
_PATTERN = re.compile(r'(?<![\w/])examples/[\w\-./]+')

# Registered dangling target (gap_20261129 F19(b)): the temperature-ablation script named by
# docs/v4/{source,source_en}/BestPractices/Decision.md does not exist anywhere in the checkout.
_REGISTERED_DANGLING = {'examples/v4/train/decision/ablation_jev_confidence.py'}


def _dangling():
    out = []
    for path in sorted((ROOT / 'docs' / 'v4').rglob('*.md')):
        for lineno, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if 'github.com/modelscope/ms-swift/' in line:
                continue  # a permalink into repository history, not a checkout path
            for match in _PATTERN.findall(line):
                target = match.rstrip('.,;:)\'"')
                if not (ROOT / target.split('#')[0]).exists():
                    out.append((str(path.relative_to(ROOT)), lineno, target))
    return out


def test_v4_docs_example_paths_resolve():
    dangling = _dangling()
    new = [f'{f}:{ln}: {t}' for f, ln, t in dangling if t not in _REGISTERED_DANGLING]
    assert not new, f'docs/v4 references example paths that do not exist: {new}'


def test_registered_dangling_is_still_the_only_one():
    # Pins the registered defect so it is not silently forgotten; shrinks when the doc is fixed.
    targets = {t for _, _, t in _dangling()}
    assert targets <= _REGISTERED_DANGLING, targets - _REGISTERED_DANGLING
