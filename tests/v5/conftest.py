# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tiering/capability gating: unmarked tests run per PR, slow/accel(N) gate the daily tier, and
requires_<engine> markers skip absent engines; SWIFT_UT_STRICT_SKIP=1 fails whole-file/artifact skips."""
import ctypes
import importlib.util
import logging
import os
import pytest
import re
import shutil


@pytest.fixture
def dev_caplog(caplog, monkeypatch):
    """Capture warnings from swift.dev, which does not propagate to pytest's root handler."""
    logger = logging.getLogger('swift.dev')
    monkeypatch.setattr(logger, 'handlers', [*logger.handlers, caplog.handler])
    with caplog.at_level(logging.WARNING, logger=logger.name):
        yield caplog


def _preload_pip_cudnn():
    """Load the pip cuDNN main + sublibraries RTLD_GLOBAL before Transformer Engine, so a system/pip
    cuDNN mix cannot resolve sublibraries across installations; no-op without the pip wheel."""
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
#: Explicit environment blockers are known limitations, not missing artifacts.
_ENV_REASON = re.compile(r'^ENV:')
#: Buckets whose count must be 0 under ``SWIFT_UT_STRICT_SKIP=1``.
_LIMITED_BUCKETS = ('whole_file', 'artifact')
_BUCKET_ORDER = _LIMITED_BUCKETS + ('capability', 'other')
#: module path -> {'ran': tests that reached their call phase, 'skipped': {nodeid: reason}}
_skip_stats: dict = {}


def _skip_reason(report) -> str:
    longrepr = report.longrepr
    reason = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
    return reason.removeprefix('Skipped: ')


def _skip_stats_for(nodeid: str) -> dict:
    return _skip_stats.setdefault(nodeid.partition('::')[0], {'ran': 0, 'skipped': {}})


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """Remember modules skipped whole at import (``pytest.skip(allow_module_level=True)``)."""
    outcome = yield
    report = outcome.get_result()
    # Package was a subclass of Module before pytest 8.
    if report.skipped and isinstance(collector, pytest.Module) and not isinstance(collector, pytest.Package):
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
            elif _ENV_REASON.match(reason):
                bucket = 'other'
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
    """Delete a PASSING slow test's tmp_path (keep on failure): Megatron checkpoints fill /tmp across
    runs and the next save would fail with ENOSPC."""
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
    """Reset twinkle's Ray cluster and infra globals after every test: one process drives many recipes,
    and a second mode='ray' test would reuse the first's live cluster and collide on actor names."""
    from tests.v5._twinkle_runtime import reset_twinkle_runtime
    yield
    reset_twinkle_runtime()
