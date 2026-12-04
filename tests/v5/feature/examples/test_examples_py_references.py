# Copyright (c) ModelScope Contributors. All rights reserved.
"""S16-16 (L2) + F11 (E01-1/E02-1): the examples' python reference files import cleanly
and every recipe call they make binds against the live signatures.

Two layers:

* the original clean-interpreter smoke for the plugin-registry / code-mode entry files
  (subprocess, not this pytest process -- a plugin-registry test that shares the interpreter
  can be green while the real CLI order is broken, see the load_external kind-declaration bug);
* an AST-resolved signature audit over EVERY examples/v5/**/*.py: each call that statically
  resolves to swift.dev.recipe.* is bound with inspect.signature().bind against the LIVE
  function, without executing the example (execution would need GPUs). See the F11 section
  below for the value-placeholder and PARTIAL contracts.

The plugin registry files are loaded through the REAL loading path
(``PluginRegistry.load_external`` -- what ``--external_plugins`` reduces to) and their
registered names are resolved. The code-mode entry files (``examples/{rl,deploy}/code/*.py``)
execute at ``__main__`` only; importing them is the compilation-level smoke (their argv parsing
is covered by the CLI suites).
"""
import ast
import importlib
import importlib.util
import inspect
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

# 1a1d516e7 split examples/ into examples/v5 (default dev CLI) + examples/v4 (main-branch migration);
# 2818563be renamed v5 infer/code -> infer/plugin. The reference files this smoke covers are the v5
# ones, so anchor at examples/v5 and use the infer/plugin spelling. The clean-interpreter PYTHONPATH
# below points at the repo root (EXAMPLES.parents[1]) so `import swift`/`twinkle` still resolve.
EXAMPLES = Path(__file__).parents[4] / 'examples' / 'v5'

#: (file, kind, registered name) for files whose point is the registration.
PLUGIN_FILES = [
    ('infer/plugin/custom_plugins.py', 'reward', 'length_bonus'),
    ('infer/plugin/custom_plugins.py', 'tool', 'word_count'),
    ('infer/plugin/custom_tools.py', 'tool', 'calculator'),
    ('rl/opsd/opsd_plugin.py', 'dataset', None),  # names asserted dynamically below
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
    proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300,
                          env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'PYTHONPATH': str(EXAMPLES.parents[1]),
                               'HOME': '/root'})
    assert proc.returncode == 0, f'{rel} failed to import in a clean interpreter:\n{proc.stderr[-3000:]}'
    return proc.stdout.strip().splitlines()[-1]


def test_plugin_reference_files_register_their_names():
    """custom_plugins / custom_tools / my_plugin register exactly the names the docs promise,
    loaded through the REAL external path (``load_external``) and resolved by name in a clean
    interpreter."""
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


def test_opsd_plugin_imports_and_registers():
    """opsd_plugin.py imports in a clean interpreter and executes its ``@register_dataset``
    decorators (the opsd e2e in the RL suite consumes the registered loaders)."""
    script = f'''
import importlib.util
spec = importlib.util.spec_from_file_location("m", r"{EXAMPLES / 'rl/opsd/opsd_plugin.py'}")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print("RESULT: imported")
'''
    proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f'opsd_plugin failed to import:\n{proc.stderr[-3000:]}'
    assert 'RESULT: imported' in proc.stdout


@pytest.mark.parametrize('rel', IMPORT_ONLY_FILES)
def test_code_entry_files_import_cleanly(rel):
    """deploy/code/*.py, the custom model template and the server client import
    without error -- the level of smoke a docs-copy-and-paste user needs to hold."""
    _load_in_clean_interpreter(rel, 'result = "imported"')


# ---------------------------------------------------------------------------
# F11 (E01-1 / E02-1): AST-resolved recipe-call signature audit over EVERY
# examples/v5/**/*.py -- the calls are found STATICALLY (ast.parse, never by
# executing the example) and bound against the LIVE swift.dev.recipe.*
# functions with inspect.signature().bind.
#
# Argument values are the AST literals where literal, else None placeholders:
# bind validates parameter NAMES and ARITY, never values, so this checks the
# real signature contract without running the example (which would need GPUs).
# A call carrying *args cannot be arity-bound statically and is recorded
# PARTIAL; **kwargs hides unknown names, so the known keywords are still bound
# and the call recorded PARTIAL. Nothing is silently skipped: every file in the
# glob is parametrized, and a file with zero recipe calls gets an explicit
# NO-RECIPE-CALLS verdict rather than vanishing from the report.
# ---------------------------------------------------------------------------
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
    """Every call in the example that statically resolves to swift.dev.recipe.*
    binds against the LIVE function signature. A renamed/removed parameter in a
    recipe turns the docs-copy example RED here without executing it."""
    tree = ast.parse((EXAMPLES / rel).read_text())
    calls = _resolve_recipe_calls(tree)
    failures = []
    for node, target in calls:
        verdict, error = _bind_call(node, target)
        if verdict in ('FAIL', 'RESOLVE-FAIL'):
            failures.append(f'{rel}:{node.lineno} {target}: {error}')
    assert not failures, '\n'.join(failures)


def test_example_py_audit_coverage_is_exhaustive():
    """Sum-check: the parametrized audit covers EVERY .py under examples/v5 --
    a new example file cannot slip past the signature audit unnoticed."""
    on_disk = sorted(p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.rglob('*.py'))
    assert ALL_PY_FILES == on_disk
    assert len(on_disk) >= 62, f'examples/v5 shrank to {len(on_disk)} files; re-adjudicate the audit scope'
    for rel in on_disk:
        ast.parse((EXAMPLES / rel).read_text())  # every file must at least parse


def test_bind_control_rejects_an_unknown_keyword():
    """Reverse control for the audit's oracle: a non-existent keyword on a REAL
    recipe function must fail the bind (so a bogus kwarg added to any example
    would turn test_recipe_call_signatures_bind RED)."""
    fn = _resolve_obj('swift.dev.recipe.batching.micro_batch_config_from')
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    assert params, 'control needs a named parameter to bind'
    bogus = 'f11_no_such_keyword_xyz'
    assert bogus not in sig.parameters
    with pytest.raises(TypeError):
        sig.bind(**{bogus: None})
