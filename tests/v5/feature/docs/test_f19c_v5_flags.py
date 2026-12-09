# Copyright (c) ModelScope Contributors. All rights reserved.
import dataclasses
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
_FLAG = re.compile(r'--([a-zA-Z][a-zA-Z0-9_]*)')
_REMOVAL_NOTE = re.compile(r'已移除|[Rr]emoved|[Rr]etired|no longer|there is no')

# Flags of OTHER tools, never swift Config fields (docker/ray/pip/uv/twinkle-server/rocm-smi/CANN/venv).
_EXTERNAL_FLAGS = {
    'gpus',
    'ipc',
    'privileged',
    'device',
    'shm',
    'ulimit',
    'security',
    'cap',
    'name',
    'network',
    'net',
    'uts',
    'env',
    'group',
    'head',
    'num',
    'config',
    'torch',
    'no',
    'extra',
    'without',
    'image_type',
    'python_version',
    'soc_version',
    'arch',
    'showtopo',
    'showmeminfo',
    'format',
    'help',
}
# Excluded by design: migration.mdx lists old names next to replacements; amd-support.mdx's v4 block
# is only pinned by a real GPU run.
_EXCLUDED_PAGES = ('migration.mdx', 'platforms/amd-support.mdx')


def _universe():
    from swift.dev import config as C
    from swift.dev.cli.infer import InferCliConfig
    from swift.dev.cli.legacy_coverage import LEGACY_ALIASES
    from swift.dev.cli.merge import MergeCliConfig
    from swift.dev.cli.rl import RlCliCompatConfig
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
    # reasoning_effort is a chat_template_kwargs key, not a CLI flag (the SFT parser rejects
    # --reasoning_effort); it must not be taught as a command-line flag.
    for path in (ROOT / 'docs' / 'v5').rglob('custom-dataset.mdx'):
        text = path.read_text(encoding='utf-8')
        assert '--reasoning_effort' not in text, path
