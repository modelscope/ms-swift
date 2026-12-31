#!/usr/bin/env python3
"""PR-tier test selection: run the tests that statically depend on the files a pull request changes.

The pull-request CI tier passes ``CI_SELECT_BASE`` (the PR's base sha); this script diffs the base
against HEAD and prints one path per line for pytest:

* every test file the PR touches, plus the test files importing those;
* every test file that imports -- directly or through the package import graph -- a module the PR
  touched, including non-.py resources inside a package and ``import_module('swift.…')`` targets;
* every test file with no static import of the packages (CLI / subprocess end-to-end tests and the
  source-text architecture guards), because the graph cannot see what they depend on.

A change to the CI, dependency or pytest configuration runs the whole suite instead, and so does a
selection that already reaches ``--threshold`` of the test tree. A PR touching only docs or examples
runs ``SMOKE``. Output on stderr explains the selection; the push / schedule tiers never call this.
"""
import argparse
import ast
import grimp
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (package name, directory holding it); every directory goes on sys.path so grimp can find the package.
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


def static_imports(path, modules, prefixes):
    """Modules (in ``modules``) that the file imports, resolved to the longest known prefix."""
    found = set()
    tree = ast.parse(open(path, encoding='utf-8').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module] + [f'{node.module}.{a.name}' for a in node.names]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--base', required=True, help='commit the pull request is compared against')
    opt = parser.parse_args()

    changed = [p for p in git('diff', '--name-only', '--no-renames', '--diff-filter=ADMR', '-z', opt.base,
                              'HEAD').split('\0') if p]
    test_files = sorted(
        os.path.relpath(os.path.join(root, f), REPO).replace(os.sep, '/')
        for root, _, files in os.walk(os.path.join(REPO, TESTS_ROOT)) for f in files
        if f.startswith('test_') and f.endswith('.py'))
    test_set = set(test_files)

    def emit(paths, why):
        paths = sorted(p for p in paths if os.path.exists(os.path.join(REPO, p)))
        print(f'ci_select: {why}; pytest gets {len(paths)} path(s) under {TESTS_ROOT}', file=sys.stderr)
        print('\n'.join(paths or SMOKE))

    harness = [p for p in changed if p.startswith('.github/') or os.path.basename(p) in HARNESS_BASENAMES
               or (os.path.basename(p).startswith('requirements') and p.endswith('.txt'))]
    if harness:
        return emit([TESTS_ROOT], f'harness file changed ({harness[0]}) -> full suite')
    if not changed:
        return emit(SMOKE, 'no changes')

    for _, directory in PACKAGES:
        sys.path.insert(0, os.path.join(REPO, directory))
    graphs = {pkg: grimp.build_graph(pkg) for pkg, _ in PACKAGES}
    modules = set().union(*(set(g.modules) for g in graphs.values()))
    prefixes = {pkg for pkg, _ in PACKAGES}

    # import_module('pkg.x') inside a module makes that module depend on the target, like a static import.
    dynamic = {}
    package_dirs = [d for _, d in PACKAGES]
    for path in git('ls-files', '-z', '--', *package_dirs).split('\0'):
        if not path.endswith('.py') or not to_module(path):
            continue
        for target in DYNAMIC_IMPORT.findall(open(os.path.join(REPO, path), encoding='utf-8').read()):
            parts = target.split('.')
            while parts and '.'.join(parts) not in modules:
                parts.pop()
            if parts:
                dynamic.setdefault('.'.join(parts), set()).add(to_module(path))

    def downstream(module):
        out = {module}
        graph = graphs.get(module.split('.')[0])
        if graph is not None and module in graph.modules:
            out |= set(graph.find_descendants(module))
            out |= set(graph.find_downstream_modules(module, as_package=True)) - {module}
        return out

    product_modules = {to_module(p) for p in changed} - {None}
    affected = set().union(*(downstream(m) for m in product_modules)) if product_modules else set()
    while dynamic:
        importers_of_hit = set().union(*(as_ for t, as_ in dynamic.items() if t in affected))
        extra = set().union(*(downstream(a) for a in importers_of_hit)) - affected
        if not extra:
            break
        affected |= extra

    # test file -> product modules it imports; test files with none are always run (the graph is blind to them)
    importers, blind, test_imports = {}, set(), {}
    for t in test_files:
        imports = static_imports(os.path.join(REPO, t), modules, prefixes)
        test_imports[t] = imports
        if not imports:
            blind.add(t)
        for m in imports:
            importers.setdefault(m, set()).add(t)

    selected = set(blind)
    touched_tests = set()
    for path in changed:
        if not path.startswith(TESTS_ROOT + '/'):
            continue
        if path in test_set:
            touched_tests.add(path)
        else:
            # a fixture / data file next to the tests: run the tests that share its directory
            selected |= {t for t in test_files if t.startswith(path.rsplit('/', 1)[0] + '/')}
    selected |= touched_tests
    selected |= {t for t in test_files if test_imports[t] & affected}
    # test files importing a touched test file (fixtures shared between test modules)
    test_pkg = TESTS_ROOT.replace('/', '.')
    touched_modules = {f'{test_pkg}.{p[len(TESTS_ROOT) + 1:-3].replace("/", ".")}' for p in touched_tests}
    selected |= {t for t in test_files if static_imports(os.path.join(REPO, t), touched_modules, {test_pkg})}
    if len(selected) >= THRESHOLD * len(test_files):
        return emit([TESTS_ROOT], f'selection reaches {len(selected)} test files -> full suite')
    emit(selected, f'{len(changed)} changed files, {len(product_modules)} product modules, '
                   f'{len(affected)} affected modules, {len(blind)} graph-blind test files')


if __name__ == '__main__':
    main()
