# Copyright (c) ModelScope Contributors. All rights reserved.
"""F19(b): every ``examples/...`` path referenced under docs/v4 resolves on this checkout.

Same scan as test_v4_examples_reference_existing_example_paths, but over the v4 DOCUMENTATION tree
(docs/v4/**/*.md) instead of the examples tree. A dangling reference is a path the reader cannot
open. The two Decision.md references to ``ablation_jev_confidence.py`` were a REGISTERED doc defect
(the script was never committed); QFIX-1205 item 9 corrected both language pairs, so the allowlist
is empty and ANY dangling path fails this guard.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
_PATTERN = re.compile(r'(?<![\w/])examples/[\w\-./]+')

# No registered dangling target remains: the Decision.md temperature-ablation reference was
# corrected in both docs/v4 trees (gap_20261129 QFIX-1205 item 9).
_REGISTERED_DANGLING: set = set()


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
