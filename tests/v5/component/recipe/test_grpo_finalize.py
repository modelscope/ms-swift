# Copyright (c) ModelScope Contributors. All rights reserved.

"""RL teardown must not mask the original training exception: an in-flight exception wins and every
cleanup step runs; on the success path all teardown failures aggregate into one BaseExceptionGroup."""

from types import SimpleNamespace as NS
from typing import Any, NamedTuple

import pytest
from twinkle.perf import Perf

from swift.dev.recipe.utils import finalize_rl_resources


class OrigError(Exception):
    pass


class CleanupError(Exception):
    pass


class Cluster(NamedTuple):
    model: Any
    sampler: Any
    rollout: Any
    engine: Any


_FULL_ORDER = ["finish", "driver", "perf", "engine", "rollout", "model", "sampler", "tracker"]


def _build(monkeypatch, raisers=None):
    raisers = raisers or {}
    calls = []

    def mk(label):
        def fn(*a, **k):
            calls.append(label)
            if label in raisers:
                raise raisers[label]

        return fn

    def handle(label):
        return NS(close=mk(label))

    # finalize_rl_resources calls twinkle.perf.Perf.shutdown directly; record it in the same log.
    monkeypatch.setattr(Perf, "shutdown", staticmethod(mk("perf")))
    state = NS(tracker=NS(close=mk("tracker")))
    driver = NS(close=mk("driver"))
    cluster = Cluster(
        model=handle("model"), sampler=handle("sampler"), rollout=handle("rollout"), engine=handle("engine")
    )
    return state, driver, cluster, mk("finish"), calls


def _finalize(args, *, remote_run=False):
    state, driver, cluster, finish, calls = args
    # Keyword-only handles; extra resources go through auxiliary_closers.
    finalize_rl_resources(
        state,
        model=cluster.model,
        sampler=cluster.sampler,
        engine=cluster.engine,
        rollout=cluster.rollout,
        remote_run=remote_run,
        finish=finish,
        driver=driver,
        recipe="policy",
    )


def _with_orig(fn):
    try:
        raise OrigError("training failed")
    finally:
        fn()


@pytest.mark.parametrize("label", ["finish", "driver", "perf", "engine", "rollout", "model", "sampler", "tracker"])
def test_original_exception_preserved_when_cleanup_raises(label, monkeypatch):
    args = _build(monkeypatch, {label: CleanupError(f"{label} cleanup died")})
    with pytest.raises(OrigError):
        _with_orig(lambda: _finalize(args))
    # later steps still ran despite the failing cleanup
    assert "tracker" in args[4]
    assert "perf" in args[4]


def test_original_exception_preserved_when_all_cleanups_raise(monkeypatch):
    labels = ["finish", "driver", "perf", "engine", "rollout", "model", "sampler", "tracker"]
    args = _build(monkeypatch, {k: CleanupError(k) for k in labels})
    with pytest.raises(OrigError):
        _with_orig(lambda: _finalize(args))
    assert args[4] == _FULL_ORDER  # every guarded step was attempted even though each raised


def test_success_path_cleanup_error_still_propagates(monkeypatch):
    err = CleanupError("sampler teardown died")
    args = _build(monkeypatch, {"sampler": err})
    with pytest.raises(BaseExceptionGroup) as caught:
        _finalize(args)
    assert caught.value.exceptions == (err,)


def test_success_path_group_carries_every_failure(monkeypatch):
    e1, e2 = CleanupError("engine died"), CleanupError("tracker died")
    args = _build(monkeypatch, {"engine": e1, "tracker": e2})
    with pytest.raises(BaseExceptionGroup) as caught:
        _finalize(args)
    assert caught.value.exceptions == (e1, e2)
    assert "tracker" in args[4]  # the later cleanup ran despite the earlier failure


def test_success_path_all_ok_control(monkeypatch):
    args = _build(monkeypatch)
    _finalize(args)  # must not raise
    assert args[4] == _FULL_ORDER


def test_orig_error_cleanups_ok_control(monkeypatch):
    args = _build(monkeypatch)
    with pytest.raises(OrigError):
        _with_orig(lambda: _finalize(args))


def test_cleanup_order(monkeypatch):
    args = _build(monkeypatch)
    _finalize(args)
    assert args[4] == _FULL_ORDER


def test_remote_run_skips_server_owned_sampler(monkeypatch):
    args = _build(monkeypatch)
    _finalize(args, remote_run=True)
    assert args[4] == [step for step in _FULL_ORDER if step != "sampler"]


def test_aliased_handle_closed_once(monkeypatch):
    args = _build(monkeypatch)
    state, driver, cluster, finish, calls = args
    aliased = cluster._replace(engine=cluster.sampler)  # engine and sampler are the SAME object
    _finalize((state, driver, aliased, finish, calls))
    assert calls.count("sampler") == 1
    assert "engine" not in calls


def test_none_handles_skipped(monkeypatch):
    args = _build(monkeypatch)
    state, driver, cluster, finish, calls = args
    sparse = cluster._replace(engine=None, model=None)
    _finalize((state, driver, sparse, finish, calls))
    assert calls == [step for step in _FULL_ORDER if step not in ("engine", "model")]
