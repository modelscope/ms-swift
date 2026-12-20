# Copyright (c) ModelScope Contributors. All rights reserved.
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
_PATTERN = re.compile(r'(?<![\w/])examples/[\w\-./]+')

# Allowlist of known dangling doc targets; empty, so any dangling path fails this guard.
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
