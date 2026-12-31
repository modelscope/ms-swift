#!/usr/bin/env python3
"""PR-tier test selection: run the tests that statically depend on the files a pull request changes.

The pull-request CI tier passes ``CI_SELECT_BASE`` (the PR's base sha); this script diffs the base
against HEAD and prints one path per line for pytest:

* every test file the PR touches, plus the test files importing those;
* every test file that imports -- directly or through the import graph -- a module the PR touched,
  including non-.py resources inside a package and ``import_module('swift.…')`` targets;
* every test file with no static import of the packages (CLI / subprocess end-to-end tests and the
  source-text architecture guards), because the graph cannot see what they depend on.

The graph is one AST scan over every package file, so namespace subpackages (directories without
``__init__.py``) and imports crossing package boundaries are followed like any other edge; a module
the PR deleted stays resolvable, so the tests importing it are selected too.

A change to the CI, dependency or pytest configuration runs the whole suite instead, and so does a
selection that already reaches ``--threshold`` of the test tree. A PR touching only docs or examples
runs ``SMOKE``. Output on stderr explains the selection; the push / schedule tiers never call this.
"""
import argparse
import ast
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (package name, directory holding it); the graph spans all of them as one import space.
PACKAGES = [('swift', '.')]  # the package directory is the repository root
TESTS_ROOT = 'tests/v5'
SMOKE = ['tests/v5/test_s0_infra.py']
THRESHOLD = 0.7
# A change to any of these is a change to the harness itself: the graph says nothing about it.
HARNESS_BASENAMES = {'conftest.py', 'pyproject.toml', 'setup.py', 'setup.cfg', 'pytest.ini', 'tox.ini', '.coveragerc'}
DYNAMIC_IMPORT = re.compile(r"""import_module\(\s*['"]((?:%s)[\w.]*)""" % '|'.join(p for p, _ in PACKAGES))


def git(*args):
    return subprocess.run(['git', *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def to_module(path):
    """Dotted module for a file inside a package (resources count as their package), else None."""
    for pkg, directory in PACKAGES:
        prefix = f'{directory}/{pkg}/' if directory != '.' else f'{pkg}/'
        if not path.startswith(prefix):
            continue
        parts = path[len(prefix):].split('/')
        if path.endswith('.py'):
            parts = parts[:-1] + ([parts[-1][:-3]] if parts[-1] != '__init__.py' else [])
        else:
            while parts and not os.path.exists(os.path.join(REPO, directory, pkg, *parts, '__init__.py')):
                parts.pop()
        return '.'.join([pkg, *parts])
    return None


def package_files():
    """Every importable module file under the packages, namespace subpackages included."""
    for pkg, directory in PACKAGES:
        base = REPO if directory == '.' else os.path.join(REPO, directory)
        for dirpath, dirs, files in os.walk(os.path.join(base, pkg)):
            dirs[:] = [d for d in dirs if d.isidentifier() and not d.startswith('.')]
            for filename in files:
                if not filename.endswith('.py') or not filename[:-3].isidentifier():
                    continue
                path = os.path.join(dirpath, filename)
                name = os.path.relpath(path, base).replace(os.sep, '/')[:-3].replace('/', '.')
                if name.endswith('.__init__'):
                    name = name[:-len('.__init__')]
                yield name, path


def imports_of(text, modules, prefixes, package=None):
    """Modules (in ``modules``) the source imports, resolved to the longest known prefix.

    ``package`` is the importing module's own package; given it, relative imports resolve too
    (product code uses them). Without it only absolute imports count, as for the test files.
    """
    found = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if package is None:
                    continue
                base = package
                for _ in range(node.level - 1):
                    base = base.rpartition('.')[0]
                stem = f'{base}.{node.module}' if node.module else base
                names = [stem] + [f'{stem}.{a.name}' for a in node.names]
            elif node.module:
                names = [node.module] + [f'{node.module}.{a.name}' for a in node.names]
            else:
                continue
        else:
            continue
        for name in names:
            if name.split('.')[0] not in prefixes:
                continue
            parts = name.split('.')
            while parts and '.'.join(parts) not in modules:
                parts.pop()
            if parts:
                found.add('.'.join(parts))
    return found


def resolve(name, modules):
    parts = name.split('.')
    while parts and '.'.join(parts) not in modules:
        parts.pop()
    return '.'.join(parts) if parts else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--base', required=True, help='commit the pull request is compared against')
    opt = parser.parse_args()

    changed = [p for p in git('diff', '--name-only', '--no-renames', '-z', opt.base, 'HEAD').split('\0') if p]
    test_files = sorted(
        os.path.relpath(os.path.join(root, f), REPO).replace(os.sep, '/')
        for root, _, files in os.walk(os.path.join(REPO, TESTS_ROOT)) for f in files
        if f.startswith('test_') and f.endswith('.py'))
    test_set = set(test_files)

    def emit(paths, why):
        paths = sorted(p for p in paths if os.path.exists(os.path.join(REPO, p)))
        print(f'ci_select: {why}; pytest gets {len(paths)} path(s) under {TESTS_ROOT}', file=sys.stderr)
        print('\n'.join(paths or SMOKE))

    harness = [
        p for p in changed if p.startswith('.github/') or os.path.basename(p) in HARNESS_BASENAMES or (
            os.path.basename(p).startswith('requirements') and p.endswith('.txt'))
    ]
    if harness:
        return emit([TESTS_ROOT], f'harness file changed ({harness[0]}) -> full suite')
    if not changed:
        return emit(SMOKE, 'no changes')

    prefixes = {pkg for pkg, _ in PACKAGES}
    files = dict(package_files())
    product_modules = {to_module(p) for p in changed} - {None}
    # A deleted module is gone from the tree, but the tests importing it must still resolve to it.
    modules = set(files) | product_modules

    # One reverse import graph over all packages: static imports plus import_module('pkg.x') literals.
    imported_by = {}
    for name, path in files.items():
        text = open(path, encoding='utf-8').read()
        package = name if path.endswith('__init__.py') else name.rpartition('.')[0]
        deps = imports_of(text, modules, prefixes, package=package)
        deps.update(filter(None, (resolve(t, modules) for t in DYNAMIC_IMPORT.findall(text))))
        for dep in deps:
            imported_by.setdefault(dep, set()).add(name)

    # Downstream closure of the changed modules; a changed package also covers its submodules.
    affected, frontier = set(), list(product_modules)
    while frontier:
        module = frontier.pop()
        if module in affected:
            continue
        affected.add(module)
        frontier.extend(imported_by.get(module, ()))
        frontier.extend(m for m in modules if m.startswith(module + '.'))

    # test file -> product modules it imports; test files with none are always run (the graph is blind to them)
    selected, touched_tests, test_imports = set(), set(), {}
    for t in test_files:
        imports = imports_of(open(os.path.join(REPO, t), encoding='utf-8').read(), modules, prefixes)
        test_imports[t] = imports
        if not imports or imports & affected:
            selected.add(t)
    for path in changed:
        if not path.startswith(TESTS_ROOT + '/'):
            continue
        if path in test_set:
            touched_tests.add(path)
        else:
            # a fixture / data file next to the tests: run the tests that share its directory
            selected |= {t for t in test_files if t.startswith(path.rsplit('/', 1)[0] + '/')}
    selected |= touched_tests
    # test files importing a touched test file (fixtures shared between test modules)
    test_pkg = TESTS_ROOT.replace('/', '.')
    touched_modules = {f'{test_pkg}.{p[len(TESTS_ROOT) + 1:-3].replace("/", ".")}' for p in touched_tests}
    for t in test_files:
        text = open(os.path.join(REPO, t), encoding='utf-8').read()
        if imports_of(text, touched_modules, {test_pkg}):
            selected.add(t)
    if len(selected) >= THRESHOLD * len(test_files):
        return emit([TESTS_ROOT], f'selection reaches {len(selected)} test files -> full suite')
    blind = {t for t in test_files if not test_imports[t]}
    emit(
        selected, f'{len(changed)} changed files, {len(product_modules)} product modules, '
        f'{len(affected)} affected modules, {len(blind)} graph-blind test files')


if __name__ == '__main__':
    main()
