# Copyright (c) ModelScope Contributors. All rights reserved.
"""Pytest config for all swift/dev tests.

Tiering + capability gating live here because the repo root carries no pytest ini the dev tree can
lean on: markers are self-registered and deselection happens at collection, so ``pytest -m "not
slow"`` on any box -- CPU runner, CUDA box, NPU box -- stays green without CI carrying test lists.

Levels (the ut_plan contract):
  * unmarked / L1: must finish in minutes, runs with every PR (``-m "not slow"``).
  * ``@pytest.mark.slow`` / L2: daily. Add ``@pytest.mark.accel(N)`` to pin the GPU count; a box with
    fewer accelerators skips rather than fails.

Optional engines (vllm / sglang / megatron / unsloth / sentence-transformers) are NOT hard
requirements of every environment: a case that needs one carries ``@pytest.mark.requires_<engine>``
and is skipped where the import is missing, instead of erroring mid-run.

Skips are accounted per reason (``skips [bucket]`` sections in the terminal summary):
  * ``capability`` -- accelerators / optional engines this box lacks: reported, never a failure.
  * ``whole_file`` / ``artifact`` -- a module whose every test skipped, or a model / tokenizer /
    processor the test could not get: a hole in the tier. Reported everywhere; with
    ``SWIFT_UT_STRICT_SKIP=1`` (CI) any one of them fails the run.
  * ``other`` -- environment skips that are neither (a missing optional tool, a second GPU asked
    for in the body): reported so they stay visible.
Single-process accounting: under ``-n`` the workers, not the controller, hold the reports.
"""
import ctypes
import importlib.util
import os
import re
import shutil

import pytest


def _preload_pip_cudnn():
    """Pin cuDNN symbol resolution to the pip wheel before Transformer Engine loads.

    On boxes carrying BOTH a system cuDNN (/usr/lib, e.g. 9.14) and torch's pip nvidia-cudnn
    (e.g. 9.19), TE's DT_NEEDED libcudnn.so.9 maps the system main library alongside the pip
    one (same SONAME, two objects). cuDNN then lazily dlopens its sublibraries across the two
    installations and a 9.14 main + 9.19 sublibrary mix dies with
    CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED inside fused attention -- order-dependent suite
    pollution. Loading the pip main + every sublibrary RTLD_GLOBAL first makes all later
    resolutions reuse one consistent family. No-op where the pip wheel is absent.
    """
    try:
        spec = importlib.util.find_spec('nvidia.cudnn')
    except ModuleNotFoundError:
        return
    if spec is None or not spec.submodule_search_locations:
        return
    libdir = os.path.join(spec.submodule_search_locations[0], 'lib')
    main = os.path.join(libdir, 'libcudnn.so.9')
    if not os.path.exists(main):
        return
    ctypes.CDLL(main, mode=ctypes.RTLD_GLOBAL)
    for name in sorted(os.listdir(libdir)):
        if name.startswith('libcudnn_') and name.endswith('.so.9'):
            ctypes.CDLL(os.path.join(libdir, name), mode=ctypes.RTLD_GLOBAL)


_preload_pip_cudnn()

#: marker -> the import whose absence means the engine is unavailable on this box.
REQUIREMENTS = {
    'requires_megatron': ('megatron.core', ),
    'requires_vllm': ('vllm', ),
    'requires_sglang': ('sglang', ),
    'requires_unsloth': ('unsloth', ),
    'requires_st': ('sentence_transformers', ),
}
_requirement_cache: dict = {}


def _has(module: str) -> bool:
    if module not in _requirement_cache:
        try:
            _requirement_cache[module] = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):  # a broken install also counts as absent
            _requirement_cache[module] = False
    return _requirement_cache[module]


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: L2 -- daily tier, may run long')
    config.addinivalue_line('markers', 'accel(N): needs at least N accelerators (skip when fewer)')
    for marker in REQUIREMENTS:
        engine = marker.removeprefix('requires_')
        config.addinivalue_line('markers', f'{marker}: needs the {engine} engine installed (skip when absent)')
    if os.environ.get('SWIFT_UT_STRICT_SKIP') and config.getoption('-n', default=None):
        raise pytest.UsageError('SWIFT_UT_STRICT_SKIP counts skips per process: the buckets live in each xdist '
                                'worker and the controller sees none, so run the strict tier without -n.')


def pytest_collection_modifyitems(config, items):
    """Skip -- never fail -- tests asking for more accelerators or absent engines than this box has."""
    available = _accelerator_count()
    for item in items:
        marker = item.get_closest_marker('accel')
        if marker is not None:
            needed = marker.args[0] if marker.args else 1
            if available < needed:
                item.add_marker(pytest.mark.skip(reason=f'needs {needed} accelerator(s), found {available}'))
        for marker_name, modules in REQUIREMENTS.items():
            if item.get_closest_marker(marker_name) is None:
                continue
            missing = [module for module in modules if not _has(module)]
            if missing:
                item.add_marker(pytest.mark.skip(reason=f'needs {"/".join(missing)}, which is not installed'))


def _accelerator_count() -> int:
    """The box's accelerators, whichever backend it has (CUDA today, NPU on an ascend box)."""
    try:
        import torch
    except ImportError:
        return 0
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    npu = getattr(torch, 'npu', None)
    return npu.device_count() if npu is not None and npu.is_available() else 0


#: Skip reasons ``pytest_collection_modifyitems`` issues itself: the tiering working, not a hole.
_CAPABILITY_REASON = re.compile(r'^(needs \d+ accelerator\(s\)|needs [\w.]+, which is not installed)')
#: The test could not get a model, tokenizer, processor or checkpoint: a hole in the tier.
_ARTIFACT_REASON = re.compile(r'\b(model|tokenizer|processor|checkpoint|weights?|download|network)\b', re.IGNORECASE)
#: Buckets whose count must be 0 under ``SWIFT_UT_STRICT_SKIP=1``.
_LIMITED_BUCKETS = ('whole_file', 'artifact')
_BUCKET_ORDER = _LIMITED_BUCKETS + ('capability', 'other')
#: module path -> {'ran': tests that reached their call phase, 'skipped': {nodeid: reason}}
_skip_stats: dict = {}


def _skip_reason(report) -> str:
    longrepr = report.longrepr
    return longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)


def _skip_stats_for(nodeid: str) -> dict:
    return _skip_stats.setdefault(nodeid.partition('::')[0], {'ran': 0, 'skipped': {}})


def pytest_collectreport(report):
    """Remember modules skipped whole at import (``pytest.skip(allow_module_level=True)``)."""
    if report.skipped and isinstance(report.node, pytest.Module):
        _skip_stats_for(report.nodeid)['skipped'][report.nodeid] = _skip_reason(report)


def pytest_runtest_logreport(report):
    """Count, per module, the tests that ran and the ones skipped before running."""
    if not isinstance(report, pytest.TestReport) or hasattr(report, 'wasxfail'):
        return
    stats = _skip_stats_for(report.nodeid)
    if report.when == 'call':
        if report.skipped:
            # A skip() inside the test body: the module did run, so this one is filed by its reason
            # (never as a whole-file skip).
            stats['skipped'].setdefault(report.nodeid, _skip_reason(report))
        else:
            stats['ran'] += 1
    elif report.when == 'setup' and report.skipped:
        stats['skipped'].setdefault(report.nodeid, _skip_reason(report))


def _skip_buckets() -> dict:
    """bucket -> {reason: [nodeid, ...]}; a module whose every test skipped is filed under its module path."""
    buckets = {name: {} for name in _BUCKET_ORDER}
    for module, stats in _skip_stats.items():
        whole = stats['ran'] == 0
        for nodeid, reason in stats['skipped'].items():
            if _CAPABILITY_REASON.match(reason):
                bucket = 'capability'
            elif whole:
                bucket = 'whole_file'
            elif _ARTIFACT_REASON.search(reason):
                bucket = 'artifact'
            else:
                bucket = 'other'
            buckets[bucket].setdefault(reason, []).append(module if bucket == 'whole_file' else nodeid)
    return buckets


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    buckets = _skip_buckets()
    for name in _BUCKET_ORDER:
        groups = buckets[name]
        if not groups:
            continue
        tail = ' (must be 0 under SWIFT_UT_STRICT_SKIP)' if name in _LIMITED_BUCKETS else ' (reported only)'
        terminalreporter.write_sep('-', f'skips [{name}]: {sum(len(v) for v in groups.values())}{tail}')
        for reason, nodeids in groups.items():
            terminalreporter.write_line(f'  {len(nodeids):4d}  {reason}    e.g. {nodeids[0]}')


@pytest.hookimpl(hookwrapper=True)
def pytest_sessionfinish(session, exitstatus):
    """``SWIFT_UT_STRICT_SKIP=1``: a whole-file or artifact skip is a failure, whatever was skipped."""
    yield
    if not os.environ.get('SWIFT_UT_STRICT_SKIP') or session.exitstatus != pytest.ExitCode.OK:
        return
    buckets = _skip_buckets()
    if any(buckets[name] for name in _LIMITED_BUCKETS):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Stash each phase's report so fixtures can tell whether the test passed."""
    outcome = yield
    setattr(item, f'_report_{outcome.get_result().when}', outcome.get_result())


@pytest.fixture(autouse=True)
def _reclaim_heavy_tmp(request):
    """Delete a PASSING slow test's tmp_path; keep it when the test fails.

    One Megatron run writes 12-15 GB of fp32 checkpoints and pytest keeps the last 3 basetemp
    trees, so two runs fill a 30 GB /tmp and the next save fails with ENOSPC -- which reads like a
    checkpointing bug rather than a full disk (it cost this project one such misdiagnosis).
    """
    # Resolve the path during SETUP: by teardown time the tmp_path fixture may already be gone,
    # and a plain Path needs no live fixture to delete.
    heavy_tmp = None
    if 'slow' in request.keywords and 'tmp_path' in request.fixturenames:
        heavy_tmp = request.getfixturevalue('tmp_path')
    yield
    report = getattr(request.node, '_report_call', None)
    if heavy_tmp is None or report is None or not report.passed:
        return
    shutil.rmtree(heavy_tmp, ignore_errors=True)


@pytest.fixture(autouse=True)
def _isolate_twinkle_runtime():
    """Reset twinkle's Ray cluster and infra globals after every test.

    A pytest session drives MANY recipes through ONE process, so the second ``mode='ray'`` test would
    otherwise reuse the first test's live cluster and collide on twinkle's deterministic worker-actor
    name. The mechanics (and why each step is needed) live in ``reset_twinkle_runtime``; this fixture
    is the between-tests caller, and a multi-session test that runs ``run_sft`` twice in-process calls
    the same helper between its own runs.
    """
    from tests.v5._twinkle_runtime import reset_twinkle_runtime
    yield
    reset_twinkle_runtime()
