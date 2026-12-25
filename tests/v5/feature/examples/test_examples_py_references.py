# Copyright (c) ModelScope Contributors. All rights reserved.
import ast
import importlib
import importlib.util
import inspect
import os
import pytest
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

# Anchor at examples/v5 (the dev-CLI examples); the clean-interpreter PYTHONPATH below points at
# the repo root (EXAMPLES.parents[1]) so `import swift`/`twinkle` still resolve.
EXAMPLES = Path(__file__).parents[4] / 'examples' / 'v5'

#: (file, kind, registered name) for files whose point is the registration.
PLUGIN_FILES = [
    ('infer/plugin/custom_plugins.py', 'reward', 'length_bonus'),
    ('infer/plugin/custom_plugins.py', 'tool', 'word_count'),
    ('infer/plugin/custom_tools.py', 'tool', 'calculator'),
    ('train/plugins/my_plugin.py', 'callback', 'progress_printer'),
]

#: Files whose point is being importable (code-mode entries + client); import must be clean.
IMPORT_ONLY_FILES = [
    'deploy/code/deploy.py',
    'train/custom/model_template/model.py',
    'server/client.py',
]


def _spec_of(rel):
    path = EXAMPLES / rel
    assert path.exists(), f'{rel} disappeared from examples/; update this test with the tree'
    spec = importlib.util.spec_from_file_location(f'_examples_smoke_{path.stem}_{abs(hash(str(path))) & 0xffff}', path)
    module = importlib.util.module_from_spec(spec)
    return module, spec


def _load_in_clean_interpreter(rel, check_code):
    """Import ONE example file in a fresh subprocess and run ``check_code`` (a string with an
    ``m`` placeholder bound to the loaded module) inside it; print the result as the last line."""
    script = f'''
import importlib.util, sys
spec = importlib.util.spec_from_file_location("m", r"{EXAMPLES / rel}")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
result = None
{check_code}
print("RESULT:", result)
'''
    # Everything is stripped so a stray env var cannot mask a real import problem -- except the
    # two library-location vars TransformerEngine needs to find cudnn/nvrtc/curand in the system
    # nvidia wheels; without them the import dies for reasons unrelated to the example file.
    env = {
        'PATH': '/usr/local/bin:/usr/bin:/bin',
        'PYTHONPATH': str(EXAMPLES.parents[1]),
        'HOME': '/root',
    }
    env.update({k: os.environ[k] for k in ('CUDNN_PATH', 'LD_LIBRARY_PATH') if k in os.environ})
    proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300, env=env)
    assert proc.returncode == 0, f'{rel} failed to import in a clean interpreter:\n{proc.stderr[-3000:]}'
    return proc.stdout.strip().splitlines()[-1]


def test_plugin_reference_files_register_their_names():
    """Plugin example files register exactly the promised names through the real ``load_external`` path."""
    for rel, kind, name in PLUGIN_FILES:
        if name is None:
            continue
        script = f'''
from swift.dev.utils.plugin import PluginRegistry
PluginRegistry.load_external(r"{EXAMPLES / rel}")
item = PluginRegistry.get("{kind}", "{name}")
print("RESULT:", type(item).__name__)
'''
        proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, f'{rel} failed load_external + get({kind},{name}):\n{proc.stderr[-3000:]}'
        assert proc.stdout.strip().splitlines()[-1].startswith('RESULT:'), proc.stdout[-500:]


@pytest.mark.parametrize('rel', IMPORT_ONLY_FILES)
def test_code_entry_files_import_cleanly(rel):
    """Code-mode entries, the custom model template and the server client import without error."""
    _load_in_clean_interpreter(rel, 'result = "imported"')


# AST-resolved recipe-call audit: calls are found statically (never executed) and bound against the
# LIVE swift.dev.recipe.* signatures (names/arity only); *args/**kwargs calls are PARTIAL, none skipped.
ALL_PY_FILES = sorted(p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.rglob('*.py'))


def _dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f'{base}.{node.attr}' if base else None
    return None


def _recipe_symbols(tree):
    """local name -> swift.dev.recipe.* dotted target, from the import statements."""
    symbols = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('swift.dev.recipe'):
            for a in node.names:
                symbols[a.asname or a.name] = f'{node.module}.{a.name}'
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith('swift.dev.recipe'):
                    symbols[a.asname or a.name] = a.name
    return _propagate_aliases(tree, symbols)


def _propagate_aliases(tree, symbols):
    """one-level alias propagation: fn = imported_name"""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in symbols:
            for t in node.targets:
                if isinstance(t, ast.Name):
                    symbols[t.id] = symbols[node.value.id]
    return symbols


def _resolve_recipe_calls(tree):
    symbols = _recipe_symbols(tree)
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _dotted_name(node.func)
        if not dotted:
            continue
        root = dotted.split('.')[0]
        if root in symbols:
            target = symbols[root] + dotted[len(root):]
            if target.startswith('swift.dev.recipe'):
                calls.append((node, target))
    return calls


@lru_cache(maxsize=None)
def _resolve_obj(target):
    parts = target.split('.')
    obj = None
    rest = []
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module('.'.join(parts[:i]))
            rest = parts[i:]
            break
        except ImportError:
            continue
    assert obj is not None, f'cannot import any prefix of {target}'
    for attr in rest:
        obj = getattr(obj, attr)
    return obj


def _literal_or_none(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return None


def _bind_call(node, target):
    """(verdict, error) for one statically resolved call against the live signature."""
    sig = inspect.signature(_resolve_obj(target))
    args = []
    var_positional = False
    var_keyword = False
    for a in node.args:
        if isinstance(a, ast.Starred):
            var_positional = True
        else:
            args.append(_literal_or_none(a))
    kwargs = {}
    for kw in node.keywords:
        if kw.arg is None:
            var_keyword = True
        else:
            kwargs[kw.arg] = _literal_or_none(kw.value)
    if var_positional:
        return 'PARTIAL(*args)', None
    try:
        sig.bind(*args, **kwargs)
    except TypeError as exc:
        return 'FAIL', str(exc)
    return ('PARTIAL(**kwargs)' if var_keyword else 'OK'), None


@pytest.mark.parametrize('rel', ALL_PY_FILES)
def test_recipe_call_signatures_bind(rel):
    """Every statically resolved swift.dev.recipe.* call binds against the live signature, without
    executing the example."""
    if '/rsi/' in rel and not os.environ.get('RSI_HARNESS_TWINKLE_ROOT'):
        pytest.skip('the rsi recipe imports the harness branch at import time; binding its calls '
                    'requires the research run environment (RSI_HARNESS_TWINKLE_ROOT)')
    tree = ast.parse((EXAMPLES / rel).read_text())
    calls = _resolve_recipe_calls(tree)
    failures = []
    for node, target in calls:
        verdict, error = _bind_call(node, target)
        if verdict in ('FAIL', 'RESOLVE-FAIL'):
            failures.append(f'{rel}:{node.lineno} {target}: {error}')
    assert not failures, '\n'.join(failures)


def test_example_py_audit_coverage_is_exhaustive():
    """The parametrized audit covers EVERY .py under examples/v5; no new file slips past it."""
    on_disk = sorted(p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.rglob('*.py'))
    assert ALL_PY_FILES == on_disk
    # OPSD/MOPD were folded into GKD/GRPO, so their three Python examples were removed.
    assert len(on_disk) >= 58, f'examples/v5 shrank to {len(on_disk)} files; re-adjudicate the audit scope'
    for rel in on_disk:
        ast.parse((EXAMPLES / rel).read_text())  # every file must at least parse


def test_bind_control_rejects_an_unknown_keyword():
    """Oracle control: a non-existent keyword on a real recipe function must fail the bind."""
    fn = _resolve_obj('swift.dev.recipe.batching.micro_batch_config_from')
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    assert params, 'control needs a named parameter to bind'
    bogus = 'f11_no_such_keyword_xyz'
    assert bogus not in sig.parameters
    with pytest.raises(TypeError):
        sig.bind(**{bogus: None})
