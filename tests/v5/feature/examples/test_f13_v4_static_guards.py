# Copyright (c) ModelScope Contributors. All rights reserved.
"""F13 (gap_20261129, QUEUE:136) — U5c static/doc guards + 02-D-1 teardown structure, PR tier.

Rows covered (report line -> test):
  01-F-3 / R-5 (U5c:13)  -> test_v4_docs_prefix_every_routed_cli_with_the_v4_flag
  01-F-4      (U5c:15)  -> test_v4_py_env_assignments_only_in_rft
  01-D-1      (U5c:14)  -> test_v4_readme_documents_the_routing_prefix
  R-17        (U5c:19)  -> test_router_replay_docs_point_at_live_flags
  02-D-1      (U5c:17)  -> test_rl_examples_teardown_closes_driver_before_reclaim /
                           test_rl_examples_reclaim_sleeps_sampler_before_reclaim
                           (the 2-GPU colocate smoke of U5c:18 is owed-a-GPU, registered in VERDICT)

Every guard is a pure function over text/AST so the reverse control perturbs ONE point of the
INPUT in-process (no product-source injection): the guard must go red on the perturbed input and
stay green on the real tree. Oracle: ``swift/cli/main.py::ROUTE_MAPPING`` (which subcommands the
v4 router actually routes), the filesystem, and the处置表 structure — not another product path.

CPU-only, unmarked L1.
"""
import ast
import json
import re
import shlex
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]

RL_TEARDOWN_FILES = [
    'examples/v5/rl/agentic/agentic.py',
    'examples/v5/rl/gkd/gkd.py',
    'examples/v5/rl/grpo/grpo.py',
    'examples/v5/rl/mopd/mopd.py',
    'examples/v5/rl/opsd/opsd.py',
    'examples/v5/rl/ppo/ppo.py',
]


def _route_mapping():
    from swift.cli.main import ROUTE_MAPPING
    return set(ROUTE_MAPPING)


# --- shell-block extraction -----------------------------------------------------------------

def _md_shell_blocks(text):
    """Fenced code blocks that are shell (explicit shell/bash/sh language or no language)."""
    blocks = []
    for match in re.finditer(r'```([\w-]*)[^\n]*\n(.*?)```', text, re.S):
        lang, body = match.group(1).lower(), match.group(2)
        if lang in ('', 'shell', 'bash', 'sh', 'console'):
            blocks.append(body)
    return blocks


def _logical_lines(block):
    lines = []
    pending = ''
    for raw in block.splitlines():
        line = raw.split('#', 1)[0].rstrip() if not raw.lstrip().startswith('#') else ''
        if not line.strip():
            continue
        if line.endswith('\\'):
            pending += line[:-1] + ' '
            continue
        lines.append(pending + line)
        pending = ''
    if pending.strip():
        lines.append(pending)
    return lines


def _routed_violations(text, route_names):
    """Routed CLI invocations whose env prefix lacks USE_SWIFT_V5=0.

    A block with ``export USE_SWIFT_V5=0`` is exempt as a whole; ``web-ui`` is exempt (no v4 route
    conflict). Returns [(line, subcommand)] for every violation.
    """
    violations = []
    for block in _md_shell_blocks(text):
        if re.search(r'export\s+USE_SWIFT_V5=0', block):
            continue
        for line in _logical_lines(block):
            try:
                tokens = shlex.split(line)
            except ValueError:
                continue
            for i, token in enumerate(tokens):
                if token in ('swift', 'megatron') and i + 1 < len(tokens) and tokens[i + 1] in route_names:
                    if tokens[i + 1] == 'web-ui':
                        continue
                    if 'USE_SWIFT_V5=0' not in tokens[:i]:
                        violations.append((line.strip()[:120], tokens[i + 1]))
    return violations


def _v4_doc_files():
    files = sorted((REPO / 'docs' / 'v4').rglob('*.md'))
    files += sorted((REPO / 'examples' / 'v4').rglob('*.md'))
    files += sorted((REPO / 'examples').rglob('*.ipynb')) + sorted((REPO / 'docs').rglob('*.ipynb'))
    return [f for f in files if '.qoder' not in f.parts and 'node_modules' not in f.parts]


def _doc_texts(path):
    if path.suffix == '.ipynb':
        try:
            cells = json.loads(path.read_text(encoding='utf-8')).get('cells', [])
        except (ValueError, UnicodeDecodeError):
            return []
        return [''.join(c.get('source', [])) for c in cells if c.get('cell_type') == 'markdown']
    return [path.read_text(encoding='utf-8')]


def test_v4_docs_prefix_every_routed_cli_with_the_v4_flag():
    """01-F-3: every routed `swift <sub>` / `megatron <sub>` line in v4 docs/examples carries the
    USE_SWIFT_V5=0 prefix (or its block exports it)."""
    routes = _route_mapping()
    bad = []
    for path in _v4_doc_files():
        for text in _doc_texts(path):
            for line, sub in _routed_violations(text, routes):
                bad.append(f'{path.relative_to(REPO)}: {sub}: {line}')
    assert not bad, 'routed v4 CLI lines without USE_SWIFT_V5=0:\n' + '\n'.join(bad[:20])


def test_v4_docs_prefix_reverse_unprefixed_line_is_caught():
    """Reverse (single input point): drop the prefix from one routed line -> the guard sees it."""
    routes = _route_mapping()
    good = '```shell\nUSE_SWIFT_V5=0 swift sft --model x\n```'
    bad = '```shell\nswift sft --model x\n```'
    assert _routed_violations(good, routes) == []
    assert _routed_violations(bad, routes) != []
    # the export exemption and the web-ui exemption are real, not blanket passes
    assert _routed_violations('```shell\nexport USE_SWIFT_V5=0\nswift sft\n```', routes) == []
    assert _routed_violations('```shell\nswift web-ui\n```', routes) == []


# --- 01-F-4: env assignments in v4 python ----------------------------------------------------

def _env_assignment_files(sources):
    """sources: {relpath: source}. Returns the set of files assigning USE_SWIFT_V5 into the env."""
    hits = set()
    for rel, source in sources.items():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (isinstance(target, ast.Subscript) and ast.unparse(target) == "os.environ['USE_SWIFT_V5']"):
                        hits.add(rel)
            elif isinstance(node, ast.Call):
                func = ast.unparse(node.func)
                if func == 'os.environ.update':
                    if any(kw.arg == 'USE_SWIFT_V5' for kw in node.keywords):
                        hits.add(rel)
                    if node.args and isinstance(node.args[0], ast.Dict):
                        if any(isinstance(k, ast.Constant) and k.value == 'USE_SWIFT_V5'
                               for k in node.args[0].keys):
                            hits.add(rel)
                if func == 'os.putenv' and node.args and isinstance(node.args[0], ast.Constant) \
                        and node.args[0].value == 'USE_SWIFT_V5':
                    hits.add(rel)
    return hits


def test_v4_py_env_assignments_only_in_rft():
    sources = {
        str(p.relative_to(REPO / 'examples' / 'v4')): p.read_text(encoding='utf-8')
        for p in sorted((REPO / 'examples' / 'v4').rglob('*.py'))
    }
    assert _env_assignment_files(sources) == {'train/rft/rft.py'}


def test_v4_py_env_assignments_reverse_new_assignment_is_caught():
    synthetic = {'train/sft/extra.py': "import os\nos.environ['USE_SWIFT_V5'] = '0'\n"}
    assert _env_assignment_files(synthetic) == {'train/sft/extra.py'}
    assert _env_assignment_files({'x.py': "os.environ.update({'USE_SWIFT_V5': '0'})\n"}) == {'x.py'}
    assert _env_assignment_files({'x.py': "os.putenv('USE_SWIFT_V5', '0')\n"}) == {'x.py'}


# --- 01-D-1: README routing section -----------------------------------------------------------

def _readme_routing_ok(text):
    return ('## Routing to the v4 CLI' in text and 'USE_SWIFT_V5=0 swift sft' in text
            and 'USE_SWIFT_V5=0 megatron sft' in text)


def test_v4_readme_documents_the_routing_prefix():
    text = (REPO / 'examples' / 'v4' / 'README.md').read_text(encoding='utf-8')
    assert _readme_routing_ok(text)


def test_v4_readme_reverse_removed_section_is_caught():
    text = (REPO / 'examples' / 'v4' / 'README.md').read_text(encoding='utf-8')
    perturbed = text.replace('## Routing to the v4 CLI', '## Something else')
    assert not _readme_routing_ok(perturbed)


# --- R-17: router replay docs point at live flags ----------------------------------------------

def _section_order_ok(text, first_heading, second_heading, needle):
    i, j = text.find(first_heading), text.find(second_heading)
    return 0 <= i < j and needle in text[i:j]


def test_router_replay_docs_point_at_live_flags():
    # (1) the two v4 router_replay.md carry no runnable swift/megatron CLI and point at online-rl.mdx
    for rel in ('docs/v4/source/Instruction/GRPO/AdvancedResearch/router_replay.md',
                'docs/v4/source_en/Instruction/GRPO/AdvancedResearch/router_replay.md'):
        text = (REPO / rel).read_text(encoding='utf-8')
        for block in _md_shell_blocks(text):
            assert not re.search(r'(^|\s)(swift|megatron)\s+\w', block), rel
        assert 'online-rl.mdx' in text, rel
    # (2) online-rl.mdx: the router-replay section precedes the other-workflows section and
    #     documents --vllm_engine_kwargs
    for rel, first, second in (
            ('docs/v5/source_zh/algorithms/online-rl.mdx', '## 🔁 路由回放', '## 🎯 其他在线训练流程'),
            ('docs/v5/source_en/algorithms/online-rl.mdx', '## Router replay', '## Other online workflows')):
        text = (REPO / rel).read_text(encoding='utf-8')
        assert _section_order_ok(text, first, second, '--vllm_engine_kwargs'), rel
    # (3) the referenced example exists
    assert (REPO / 'examples/v5/rl/grpo/router_replay/router_replay.sh').is_file()
    # (4) the doc table's first column == the config Literal's values
    tree = ast.parse((REPO / 'swift/dev/config/rl_config.py').read_text(encoding='utf-8'))
    literal = None
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, 'id', None) == 'router_replay_mode':
            literal = [elt.value for elt in node.annotation.slice.elts]
    assert literal == ['disabled', 'R2', 'R3']
    text = (REPO / 'docs/v5/source_zh/algorithms/online-rl.mdx').read_text(encoding='utf-8')
    section = text[text.find('## 🔁 路由回放'):text.find('## 🎯 其他在线训练流程')]
    rows = [line for line in section.splitlines() if line.strip().startswith('|')]
    first_col = [re.search(r'`(\w+)`', r.split('|')[1]).group(1) for r in rows[2:]]  # skip header + separator
    assert first_col == literal, (first_col, literal)
    # (5) vllm_engine_kwargs is a live RolloutConfig field
    from swift.dev.config import RolloutConfig
    assert 'vllm_engine_kwargs' in RolloutConfig.__dataclass_fields__


def test_router_replay_reverse_swapped_sections_are_caught():
    text = (REPO / 'docs/v5/source_zh/algorithms/online-rl.mdx').read_text(encoding='utf-8')
    i, j = text.find('## 🔁 路由回放'), text.find('## 🎯 其他在线训练流程')
    swapped = text[:i] + text[j:] + '\n' + text[i:j]
    assert not _section_order_ok(swapped, '## 🔁 路由回放', '## 🎯 其他在线训练流程', '--vllm_engine_kwargs')


# --- 02-D-1: RL example teardown structure -----------------------------------------------------

def _call_name(node):
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return ast.unparse(node.value.func)
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
        return ast.unparse(node.value.func)
    return None


def _teardown_structure(source):
    """Return (inner_ok, outer_ok, post_ok, nonlocal_ok) for the nested-Try teardown contract."""
    tree = ast.parse(source)
    outer = inner = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and node.finalbody:
            names = [_call_name(s) for s in node.finalbody]
            if 'finalize_rl_resources' in names:
                outer = node
            elif any(n == 'close_driver_preserving_error' for n in names):
                inner = node
    if outer is None or inner is None:
        return False, False, False, False
    names = [_call_name(s) for s in inner.finalbody]
    close_idx = next(i for i, n in enumerate(names) if n == 'close_driver_preserving_error')
    reclaim_idx = [i for i, n in enumerate(names) if n == 'reclaim']
    inner_ok = bool(reclaim_idx) and close_idx < reclaim_idx[-1] and names[-1] == 'reclaim'
    outer_ok = 'finalize_rl_resources' in [_call_name(s) for s in outer.finalbody]
    # the statements right after the inner Try: on_train_end() first, a final checkpoint save
    # before the outer finally (a critic wait_async_saves may sit between them). The examples
    # migrated the final save from save_final_checkpoint(...) to the checkpoint manager ckpts.final().
    body = outer.body
    idx = body.index(inner)
    following = [_call_name(s) for s in body[idx + 1:]]
    post_ok = bool(following) and following[0] == 'state.handler.on_train_end' \
        and any(n in ('save_final_checkpoint', 'ckpts.final') for n in following)
    nonlocal_ok = True
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ('sync', 'reclaim'):
            has = any(isinstance(s, ast.Nonlocal) and 'lent' in s.names for s in ast.walk(node))
            if node.name == 'reclaim':
                nonlocal_ok = nonlocal_ok and has
    return inner_ok, outer_ok, post_ok, nonlocal_ok


@pytest.mark.parametrize('rel', RL_TEARDOWN_FILES)
def test_rl_examples_teardown_closes_driver_before_reclaim(rel):
    source = (REPO / rel).read_text(encoding='utf-8')
    inner_ok, outer_ok, post_ok, nonlocal_ok = _teardown_structure(source)
    assert inner_ok, f'{rel}: inner finally must close the driver BEFORE reclaim(), reclaim last'
    assert outer_ok, f'{rel}: outer finally must call finalize_rl_resources'
    assert post_ok, f'{rel}: on_train_end() then save_final_checkpoint must follow the inner Try'
    assert nonlocal_ok, f'{rel}: reclaim must carry nonlocal lent'


def test_rl_examples_teardown_reverse_reordered_finally_is_caught():
    """Reverse (single AST point): swap close/reclaim order in the inner finally -> guard red."""
    source = (REPO / 'examples/v5/rl/grpo/grpo.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and node.finalbody:
            names = [_call_name(s) for s in node.finalbody]
            if 'close_driver_preserving_error' in names and 'reclaim' in names:
                node.finalbody = list(reversed(node.finalbody))
                break
    perturbed = ast.unparse(tree)
    inner_ok, *_ = _teardown_structure(perturbed)
    assert not inner_ok


def _exec_sync_reclaim(source, colocate):
    """Exec the example's own sync/reclaim closures against recording stubs; return the call log."""
    tree = ast.parse(source)
    wanted = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ('sync', 'reclaim', 'mark_lent'):
            wanted[node.name] = ast.get_source_segment(source, node)
    assert {'sync', 'reclaim', 'mark_lent'} <= set(wanted)
    calls = []

    class Resources:
        engine = object()
        model = object()
        sampler = object()

    Resources.colocate = colocate

    def publish_policy(engine, rollout_config, *, colocate, on_lend, companion_models=()):
        calls.append('publish')
        if colocate:
            on_lend()  # the real publication lends the trainer devices under colocate

    def reclaim_training_devices(model, sampler, rollout_config, *, companion_models=()):
        calls.append('reclaim_devices')

    stub = Resources()
    # The examples' sync/reclaim closures reference their component locals by bare name
    # (model/sampler/engine/rollout/...); the recording stubs below ignore the arguments, so
    # benign objects let the closures run and record the call order under test.
    components = {name: object() for name in
                  ('model', 'sampler', 'engine', 'reference', 'reward', 'trainer', 'critic', 'teacher', 'rollout')}
    env = dict(publish_policy=publish_policy, reclaim_training_devices=reclaim_training_devices,
               resources=stub, cluster=stub, rollout_config=object(), companions=(), **components)
    import textwrap
    bodies = '\n'.join(textwrap.indent(textwrap.dedent(wanted[name]), '    ')
                       for name in ('mark_lent', 'sync', 'reclaim'))
    wrapper = 'def _outer():\n    lent = False\n' + bodies + '\n    return sync, reclaim\n'
    exec(wrapper, env)
    sync, reclaim = env['_outer']()
    sync()
    reclaim()
    reclaim()  # idempotent: the lent flag is cleared, no second device handover
    return calls


@pytest.mark.parametrize('rel', RL_TEARDOWN_FILES)
def test_rl_examples_reclaim_sleeps_sampler_before_reclaim(rel):
    source = (REPO / rel).read_text(encoding='utf-8')
    assert _exec_sync_reclaim(source, colocate=True) == ['publish', 'reclaim_devices']
    assert _exec_sync_reclaim(source, colocate=False) == ['publish']
    # the product handover itself sleeps the sampler BEFORE reloading the policy (recording stubs)
    from swift.dev.config import RolloutConfig
    from swift.dev.recipe.online import reclaim_training_devices
    order = []

    class Sampler:
        def sleep(self, *a, **k):
            order.append('sleep')

    class Model:
        def reload_to_gpu(self):
            order.append('reload')

    reclaim_training_devices(Model(), Sampler(), RolloutConfig(sleep_level=1), companion_models=[Model()])
    assert order == ['sleep', 'reload', 'reload']


def test_rl_examples_reclaim_reverse_unconditional_reclaim_is_caught():
    """Reverse: drop the `if lent:` gate -> reclaim fires even without a publication (colocate=False)."""
    source = (REPO / 'examples/v5/rl/grpo/grpo.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'reclaim':
            for stmt in node.body:
                if isinstance(stmt, ast.If):
                    node.body = [s for s in node.body if isinstance(s, ast.Nonlocal)] + stmt.body
                    break
    perturbed = ast.unparse(tree)
    assert _exec_sync_reclaim(perturbed, colocate=False) != ['publish']
