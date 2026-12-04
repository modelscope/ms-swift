# Copyright (c) ModelScope Contributors. All rights reserved.
"""F19(c): every ``--flag`` taught in docs/v5 names a live Config field (or a documented alias /
retired spelling), per the U3 D01-1/2 three-layer design.

A doc that shows a flag the parser does not know is a command the reader pastes and gets refused
for. The full cross-check: flag name ∈ (union of Config fields over every CLI surface) ∪
LEGACY_ALIASES ∪ (flags the migration page documents as removed/renamed). Flags belonging to OTHER
tools (docker / ray / pip / uv / twinkle-server / rocm-smi / CANN installer / venv / --help /
print-config --format) are allowlisted by name -- none of them is a swift Config field.

Excluded by design: migration.mdx (lists old names next to replacements) and platforms/amd-support.mdx
(its v4 ``megatron rlhf`` block is the registered owed-GPU F19(a) item, pinned only by a real run).
Lines that say a flag was removed are skipped (retired-with-note, e.g. --enable_npu_model_patch).
"""
import dataclasses
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
_FLAG = re.compile(r'--([a-zA-Z][a-zA-Z0-9_]*)')
_REMOVAL_NOTE = re.compile(r'已移除|[Rr]emoved|[Rr]etired|no longer|there is no')

# Flags of OTHER tools, never swift Config fields (docker/ray/pip/uv/twinkle-server/rocm-smi/CANN/venv).
_EXTERNAL_FLAGS = {
    'gpus', 'ipc', 'privileged', 'device', 'shm', 'ulimit', 'security', 'cap', 'name', 'network',
    'net', 'uts', 'env', 'group', 'head', 'num', 'config', 'torch', 'no', 'extra', 'without',
    'image_type', 'python_version', 'soc_version', 'arch', 'showtopo', 'showmeminfo', 'format', 'help',
}
_EXCLUDED_PAGES = ('migration.mdx', 'platforms/amd-support.mdx')


def _universe():
    from swift.dev import config as C
    from swift.dev.cli.legacy_coverage import LEGACY_ALIASES
    from swift.dev.cli.rl import RlCliCompatConfig
    from swift.dev.cli.infer import InferCliConfig
    from swift.dev.cli.merge import MergeCliConfig
    fields = set()
    for name in dir(C):
        obj = getattr(C, name)
        if isinstance(obj, type) and dataclasses.is_dataclass(obj):
            fields |= {f.name for f in dataclasses.fields(obj)}
    for cls in (RlCliCompatConfig, InferCliConfig, MergeCliConfig):
        fields |= {f.name for f in dataclasses.fields(cls)}
    retired = set()
    for p in (ROOT / 'docs' / 'v5').rglob('migration.mdx'):
        retired |= set(_FLAG.findall(p.read_text(encoding='utf-8')))
    return fields, set(LEGACY_ALIASES), retired


def test_v5_docs_flags_name_live_fields():
    fields, aliases, retired = _universe()
    known = fields | aliases | retired | _EXTERNAL_FLAGS
    offenders = []
    for path in sorted((ROOT / 'docs' / 'v5').rglob('*.mdx')):
        rel = path.relative_to(ROOT / 'docs' / 'v5').as_posix()
        if path.name == 'migration.mdx' or rel.endswith('platforms/amd-support.mdx'):
            continue
        for lineno, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if _REMOVAL_NOTE.search(line):
                continue
            for flag in _FLAG.findall(line):
                if flag not in known:
                    offenders.append(f'{rel}:{lineno}: --{flag}')
    assert not offenders, f'docs/v5 teach flags that name no live Config field: {offenders}'


def test_reasoning_effort_is_not_taught_as_a_cli_flag():
    # Regression pin for the F19(c) fix: reasoning_effort is a chat_template_kwargs KEY, not a --flag
    # (the real SFT parser rejects --reasoning_effort). It must not appear as a command-line flag.
    for path in (ROOT / 'docs' / 'v5').rglob('custom-dataset.mdx'):
        text = path.read_text(encoding='utf-8')
        assert '--reasoning_effort' not in text, path
