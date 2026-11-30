# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU regression tests for the hashed-config offline cache rescue (A13) and the R4 half-built guard.

These build a GENUINE datasets cache in a tmp dir (the ``json`` builder with explicit ``data_files``
names the config dir ``default-<hash>`` while ``dataset_info.json`` records ``config_name='default'`` --
exactly the modelscope situation), relocate it under a ``swift___json`` root, and point
``MS_DATASETS_CACHE`` there. Nothing is mocked: the real ``_resolve_hashed_cache_config`` and
``_load_hashed_cache_fallback`` (datasets' own ``Cache`` builder) run against real arrow files.

R4 covers two defects:
  * the no-op guard must require a *complete* plain-name build (``dataset_info.json`` under
    ``<version>/<hash>``), so a half-built residue does not block the rescue;
  * the ambiguity policy stays "most recent + warning" (mirrors upstream), never "refuse".
"""
import logging
import os
import shutil

import json
import pytest


def _build_hashed_cache(tmp_path, rows=5):
    """Create a real hashed-config datasets cache; return (cache_root, hashed_config_dirname)."""
    import datasets
    data = tmp_path / 'data.jsonl'
    data.write_text(''.join(json.dumps({'text': f'row{i}', 'label': i}) + '\n' for i in range(rows)))
    cache = tmp_path / 'cache'
    datasets.load_dataset('json', data_files={'train': str(data)}, cache_dir=str(cache))
    # relocate the builder's `json/` root to the dataset-id root the hub resolver expects
    src = cache / 'json'
    dst = cache / 'swift___json'
    shutil.move(str(src), str(dst))
    hashed = next(p.name for p in dst.iterdir() if p.is_dir() and p.name.startswith('default-'))
    return cache, hashed


def _leaf(cache, config_dir):
    """Return the <config>/<version>/<hash> leaf dir of a build."""
    base = cache / 'swift___json' / config_dir
    version = next(p for p in base.iterdir() if p.is_dir())
    return next(p for p in version.iterdir() if p.is_dir())


def _point_cache(monkeypatch, cache):
    from modelscope.utils import config_ds
    monkeypatch.setattr(config_ds, 'MS_DATASETS_CACHE', str(cache))


def _cache_miss_error(hashed):
    return ValueError(f"Couldn't find cache for swift/json for config 'default'\n"
                      f"Available configs in the cache: ['{hashed}']")


def _add_half_built_flat(cache):
    """A plain `default/` holding 2 real arrow shards but NO dataset_info.json and no version/hash leaf."""
    root = cache / 'swift___json'
    leaf = _leaf(cache, next(p.name for p in root.iterdir() if p.name.startswith('default-')))
    arrows = sorted(p for p in leaf.iterdir() if p.suffix == '.arrow')[:2]
    plain = root / 'default'
    plain.mkdir()
    for i, a in enumerate(arrows):
        shutil.copyfile(str(a), str(plain / f'cache-r4half_{i:05d}_of_00004.arrow'))
    assert not (plain / 'dataset_info.json').exists()


def test_hashed_only_rescue_loads_real_rows(tmp_path, monkeypatch):
    from swift.dev.utils import hub
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    resolved = hub._resolve_hashed_cache_config('swift/json', 'default')
    assert resolved is not None and resolved[0] == hashed
    ds = hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                         'reuse_dataset_if_exists', _cache_miss_error(hashed))
    assert ds is not None and ds.num_rows == 5


def test_half_built_plain_dir_does_not_block_rescue(tmp_path, monkeypatch):
    """R4 defect 2: a half-built plain `default/` (shards, no dataset_info.json) must NOT no-op the rescue."""
    from swift.dev.utils import hub
    cache, hashed = _build_hashed_cache(tmp_path)
    _add_half_built_flat(cache)
    _point_cache(monkeypatch, cache)
    # pre-fix the isdir-only guard returned None here; now the incomplete plain dir is ignored
    resolved = hub._resolve_hashed_cache_config('swift/json', 'default')
    assert resolved is not None and resolved[0] == hashed
    ds = hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                         'reuse_dataset_if_exists', _cache_miss_error(hashed))
    assert ds is not None and ds.num_rows == 5


def test_half_built_leaf_resolver_does_not_noop(tmp_path, monkeypatch):
    """The lead's exact residue layout `default/0.0.0/master/` (shards, no info) also no longer no-ops.

    Note: the full load through ``_load_hashed_cache_fallback`` additionally requires the upstream
    cache-miss ValueError; a half-built *leaf* makes upstream raise FileNotFoundError first (a separate
    error-type gate, outside the no-op guard). Here we assert the no-op guard itself is fixed.
    """
    from swift.dev.utils import hub
    cache, hashed = _build_hashed_cache(tmp_path)
    root = cache / 'swift___json'
    leaf = _leaf(cache, hashed)
    arrows = sorted(p for p in leaf.iterdir() if p.suffix == '.arrow')[:2]
    partial = root / 'default' / '0.0.0' / 'master'
    partial.mkdir(parents=True)
    for i, a in enumerate(arrows):
        shutil.copyfile(str(a), str(partial / f'cache-r4half_{i:05d}_of_00004.arrow'))
    _point_cache(monkeypatch, cache)
    resolved = hub._resolve_hashed_cache_config('swift/json', 'default')
    assert resolved is not None and resolved[0] == hashed


def test_complete_plain_dir_short_circuits_exactly_as_before(tmp_path, monkeypatch):
    """A genuinely complete plain `default/` build still no-ops the rescue; upstream serves it directly."""
    import datasets

    from swift.dev.utils import hub
    cache, hashed = _build_hashed_cache(tmp_path)
    root = cache / 'swift___json'
    shutil.copytree(str(root / hashed), str(root / 'default'))
    assert (root / 'default' / '0.0.0').exists()
    _point_cache(monkeypatch, cache)
    # resolver no-ops (complete plain build present) -> fallback returns None, original error untouched
    assert hub._resolve_hashed_cache_config('swift/json', 'default') is None
    assert hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                           'reuse_dataset_if_exists', _cache_miss_error(hashed)) is None
    # and upstream's own reader serves the complete plain cache without any rescue
    with hub._forced_offline():
        ds = datasets.load_dataset('swift/json', name='default', split='train', cache_dir=str(cache))
    assert ds.num_rows == 5


def test_ambiguity_picks_most_recent_and_warns(tmp_path, monkeypatch, caplog):
    """The widened policy must stay: several builds sharing config_name -> newest + warning, NOT refusal."""
    from swift.dev.utils import hub
    cache, hashed = _build_hashed_cache(tmp_path)
    root = cache / 'swift___json'
    older, newer = root / 'default-aaa', root / 'default-bbb'
    shutil.copytree(str(root / hashed), str(older))
    shutil.copytree(str(root / hashed), str(newer))
    shutil.rmtree(str(root / hashed))
    old_leaf, new_leaf = _leaf(cache, 'default-aaa'), _leaf(cache, 'default-bbb')
    os.utime(str(old_leaf), (1_000_000, 1_000_000))
    os.utime(str(new_leaf), (2_000_000, 2_000_000))
    _point_cache(monkeypatch, cache)
    with caplog.at_level(logging.WARNING, logger='swift.dev'):
        resolved = hub._resolve_hashed_cache_config('swift/json', 'default')
    assert resolved is not None and resolved[0] == 'default-bbb'  # most recent, never a refusal
    assert any('most recent' in r.message and 'default-bbb' in r.message for r in caplog.records)
    ds = hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                         'reuse_dataset_if_exists', _cache_miss_error('default-bbb'))
    assert ds is not None and ds.num_rows == 5


def test_fallback_guard_rejects_wrong_error_and_mode(tmp_path, monkeypatch):
    """Fail-closed gates unchanged: non-cache-miss errors and force_redownload are never rescued."""
    from swift.dev.utils import hub
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    assert hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                           'reuse_dataset_if_exists', ConnectionError('offline')) is None
    assert hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                           'reuse_dataset_if_exists', ValueError('unrelated')) is None
    assert hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                           'force_redownload', _cache_miss_error(hashed)) is None


def test_fallback_rescues_the_half_built_leaf_residue(tmp_path, monkeypatch):
    """The ``half_leaf`` layout: a plain-name residue whose ``0.0.0/master/`` has no
    ``dataset_info.json``. datasets opens that missing file BEFORE its cache-miss ``ValueError``, so
    the reload fails with ``FileNotFoundError`` -- the same cache miss, and it must be rescued like
    one (6/6 datasets hit this shape, COMBO/C10). Any OTHER missing file stays a real error."""
    from swift.dev.utils import hub
    cache, hashed = _build_hashed_cache(tmp_path)
    _point_cache(monkeypatch, cache)
    residue = cache / 'default' / '0.0.0' / 'master'
    residue.mkdir(parents=True)
    (residue / 'data-train.arrow').write_bytes(b'')  # a half-written shard, no dataset_info.json

    missing_info = FileNotFoundError(2, 'No such file or directory', str(residue / 'dataset_info.json'))
    ds = hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                         'reuse_dataset_if_exists', missing_info)
    assert ds is not None and ds.num_rows == 5

    other_file = FileNotFoundError(2, 'No such file or directory', str(residue / 'data-train.arrow'))
    assert hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                           'reuse_dataset_if_exists', other_file) is None
    assert hub._load_hashed_cache_fallback('swift/json', 'default', 'train', False,
                                           'force_redownload', missing_info) is None
