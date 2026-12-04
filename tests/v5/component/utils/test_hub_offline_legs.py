# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU regression for the TWO-LEG rescue wiring inside ``_ms_offline_load`` (H02 M67).

The fallback itself (``_load_hashed_cache_fallback`` / ``_is_cache_miss`` / the hashed-config
resolver) is already covered by ``test_hub_hashed_cache.py`` (7 cases); what NO test drove is that
``_ms_offline_load`` wires the rescue into BOTH legs:

* leg 1: ``MsDataset.load`` fails with the upstream cache-miss error -> rescued dataset returned;
* a REAL error (404/auth/...) from leg 1 propagates untouched and never reaches leg 2;
* leg 2: a network error falls through to the plain ``datasets`` factory against MS_DATASETS_CACHE,
  and THAT leg's cache miss is rescued too; a real error from leg 2 re-raises.

Only the two hub READERS are stubbed (``MsDataset.load`` / ``datasets.load_dataset`` -- the network
boundary); the rescue runs for real against a genuine hashed-config arrow cache (the same fixture
helper the neighbouring hashed-cache suite uses). No network, no engine.

Reverse control: neutralize both ``rescued = _load_hashed_cache_fallback(...)`` wirings (the pre-fix
offline path had no rescue) -> the two rescue cases go red (the cache-miss error escapes); the two
fail-closed cases stay green.
"""

import pytest

from tests.v5.component.utils.test_hub_hashed_cache import _build_hashed_cache, _cache_miss_error, _point_cache


def _stub_ms_load(monkeypatch, exc):
    from modelscope import MsDataset

    def fake_load(dataset_id, **kwargs):
        raise exc

    monkeypatch.setattr(MsDataset, "load", fake_load)


def _stub_factory(monkeypatch, exc, calls):
    def fake_load_dataset(dataset_id, **kwargs):
        calls.append((dataset_id, kwargs))
        raise exc

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)


def _offline_load():
    from swift.dev.utils import hub

    return hub._ms_offline_load("swift/json", "default", "train", False, None, "reuse_dataset_if_exists", {})


def test_offline_load_rescues_msdataset_cache_miss(tmp_path, monkeypatch):
    """Kills an unwired leg-1 rescue: MsDataset.load's cache-miss ValueError must come back as the
    rescued 5-row dataset, without ever touching the factory leg.
    Reverse control: neutralizing the rescue -> red (ValueError escapes)."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, _cache_miss_error(hashed))
    calls = []
    _stub_factory(monkeypatch, AssertionError("factory leg must not run"), calls)
    ds = _offline_load()
    assert ds is not None and ds.num_rows == 5
    assert calls == []


def test_offline_load_real_error_propagates_untouched(tmp_path, monkeypatch):
    """Kills an over-broad fallback: a real 404 from leg 1 is re-raised as-is, never retried as a
    cache miss and never handed to the factory leg. Reverse control: stays green (fail-closed)."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, ValueError("404 Client Error: repository not found"))
    calls = []
    _stub_factory(monkeypatch, AssertionError("factory leg must not run"), calls)
    with pytest.raises(ValueError, match="404 Client Error"):
        _offline_load()
    assert calls == []


def test_offline_load_network_error_falls_to_factory_leg_and_rescues_its_miss(tmp_path, monkeypatch):
    """Kills an unwired leg-2 rescue: a connectivity failure falls through to datasets.load_dataset
    against MS_DATASETS_CACHE, and that leg's cache miss is rescued into the real 5-row dataset.
    Reverse control: neutralizing the rescue -> red (the factory's ValueError escapes)."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, ConnectionError("network is unreachable"))
    calls = []
    _stub_factory(monkeypatch, _cache_miss_error(hashed), calls)
    ds = _offline_load()
    assert ds is not None and ds.num_rows == 5
    assert len(calls) == 1
    dataset_id, kwargs = calls[0]
    assert dataset_id == "swift/json"
    assert kwargs["name"] == "default" and kwargs["split"] == "train" and kwargs["streaming"] is False
    assert kwargs["cache_dir"] == str(cache)


def test_offline_load_factory_leg_real_error_reraises(tmp_path, monkeypatch):
    """Kills a swallow on leg 2: a non-cache-miss error from the factory re-raises untouched.
    Reverse control: stays green (fail-closed)."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, ConnectionError("network is unreachable"))
    calls = []
    _stub_factory(monkeypatch, ValueError("unrelated factory failure"), calls)
    with pytest.raises(ValueError, match="unrelated factory failure"):
        _offline_load()
    assert len(calls) == 1
