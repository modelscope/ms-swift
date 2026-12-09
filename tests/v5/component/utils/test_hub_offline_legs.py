# Copyright (c) ModelScope Contributors. All rights reserved.
"""_ms_offline_load must wire the hashed-cache rescue into BOTH legs (MsDataset.load and the plain
datasets factory); real errors from either leg propagate untouched. Only the hub readers are stubbed."""

import pytest

from tests.v5.component.utils.test_hub_hashed_cache import _build_hashed_cache, _cache_miss_error, _point_cache


def _stub_ms_load(monkeypatch, exc):
    from modelscope import MsDataset

    def fake_load(dataset_id, **kwargs):
        raise exc

    monkeypatch.setattr(MsDataset, 'load', fake_load)


def _stub_factory(monkeypatch, exc, calls):

    def fake_load_dataset(dataset_id, **kwargs):
        calls.append((dataset_id, kwargs))
        raise exc

    monkeypatch.setattr('datasets.load_dataset', fake_load_dataset)


def _offline_load():
    from swift.dev.utils import hub

    return hub._ms_offline_load('swift/json', 'default', 'train', False, None, 'reuse_dataset_if_exists', {})


def test_offline_load_rescues_msdataset_cache_miss(tmp_path, monkeypatch):
    """MsDataset.load's cache-miss ValueError comes back as the rescued dataset, without ever
    touching the factory leg."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, _cache_miss_error(hashed))
    calls = []
    _stub_factory(monkeypatch, AssertionError('factory leg must not run'), calls)
    ds = _offline_load()
    assert ds is not None and ds.num_rows == 5
    assert calls == []


def test_offline_load_real_error_propagates_untouched(tmp_path, monkeypatch):
    """A real 404 from leg 1 re-raises as-is, never retried as a cache miss or handed to the factory leg."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, ValueError('404 Client Error: repository not found'))
    calls = []
    _stub_factory(monkeypatch, AssertionError('factory leg must not run'), calls)
    with pytest.raises(ValueError, match='404 Client Error'):
        _offline_load()
    assert calls == []


def test_offline_load_network_error_falls_to_factory_leg_and_rescues_its_miss(tmp_path, monkeypatch):
    """A connectivity failure falls through to datasets.load_dataset against MS_DATASETS_CACHE, and
    that leg's cache miss is rescued into the real dataset too."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, ConnectionError('network is unreachable'))
    calls = []
    _stub_factory(monkeypatch, _cache_miss_error(hashed), calls)
    ds = _offline_load()
    assert ds is not None and ds.num_rows == 5
    assert len(calls) == 1
    dataset_id, kwargs = calls[0]
    assert dataset_id == 'swift/json'
    assert kwargs['name'] == 'default' and kwargs['split'] == 'train' and kwargs['streaming'] is False
    assert kwargs['cache_dir'] == str(cache)


def test_offline_load_factory_leg_real_error_reraises(tmp_path, monkeypatch):
    """A non-cache-miss error from the factory leg re-raises untouched."""
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    _stub_ms_load(monkeypatch, ConnectionError('network is unreachable'))
    calls = []
    _stub_factory(monkeypatch, ValueError('unrelated factory failure'), calls)
    with pytest.raises(ValueError, match='unrelated factory failure'):
        _offline_load()
    assert len(calls) == 1
