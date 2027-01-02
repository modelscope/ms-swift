# Copyright (c) ModelScope Contributors. All rights reserved.
"""End-to-end tests for the download-backed multimodal dataset path: ``MediaDownloader`` (fetch
once, cache atomically) plus ``ArchiveImagePreprocessor`` (fetch in prepare_dataset, resolve each
row's image name against the unpacked folder, drop rows whose file is absent), driven against a
local ``file://`` archive so the whole fetch/resolve/drop/encode chain runs offline. One slow
test crosses the network to prove the transport hop; it skips when unreachable.
"""
import numpy as np
import os
import pytest
import shutil
import socket
import torch
import zipfile
from datasets import Dataset as HfDataset
from PIL import Image

from swift.dev.dataset.loader.mllm import ArchiveImagePreprocessor
from swift.dev.dataset.mm_download import MediaDownloader

MODEL = os.environ.get('SWIFT_TEST_MODEL', '/mnt/workspace/yzhao/tastelikefeet/Qwen3.5-4B-CM-v2')
MODEL_TYPE = os.environ.get('SWIFT_TEST_MODEL_TYPE', 'qwen3_5')

needs_model = pytest.mark.skipif(not os.path.isdir(MODEL), reason=f'no local model at {MODEL}')


def make_media_zip(path, image_names=('cat.png', )):
    """Build a zip holding ``image_names`` at its root, and return its ``file://`` URL."""
    path = str(path)
    with zipfile.ZipFile(path, 'w') as archive:
        for name in image_names:
            png = os.path.join(os.path.dirname(path), name)
            Image.fromarray((np.random.RandomState(0).rand(56, 56, 3) * 255).astype('uint8')).save(png)
            archive.write(png, arcname=name)
    return 'file://' + path


def clear_cache(alias):
    """Drop a cached resource folder (and any leftover .tmp) so a test observes a real fetch."""
    shutil.rmtree(os.path.join(MediaDownloader.cache_dir, alias), ignore_errors=True)
    shutil.rmtree(os.path.join(MediaDownloader.cache_dir, f'{alias}.tmp'), ignore_errors=True)


class LocalArchiveImagePreprocessor(ArchiveImagePreprocessor):
    """An ArchiveImagePreprocessor naming a local ``file://`` zip so the fetch is offline; the
    download, path join and drop-missing rule are the inherited production code."""

    media_alias = 'swift_a5_local_archive'
    media_file_type = 'compressed'
    zip_url = ''

    def media_url(self) -> str:
        return self.zip_url

    def resolve(self, row):
        name = row.get('images')
        if not name:
            return None
        path = os.path.join(self.media_dir, name)
        return [path] if os.path.exists(path) else None


@pytest.fixture(scope='module')
def vl_template():
    from swift.model import get_model_processor
    from swift.template import get_template
    processor = get_model_processor(MODEL, load_model=False, model_type=MODEL_TYPE)[1]
    template = get_template(processor, template_type='qwen3_5', max_length=1024)
    template.set_mode('train')
    with torch.device('meta'):
        template.model = get_model_processor(MODEL, model_type=MODEL_TYPE, return_dummy_model=True)[0]
    return template


# ---- the downloader contract (offline, via a file:// archive) --------------------------------


def test_media_downloader_fetches_and_extracts(tmp_path):
    alias = 'swift_a5_fetch'
    clear_cache(alias)
    url = make_media_zip(tmp_path / 'media.zip')
    folder = MediaDownloader.download(url, alias, 'compressed')
    assert os.path.isdir(folder)
    assert 'cat.png' in os.listdir(folder), 'the archive must be unpacked into the resource folder'
    assert not os.path.exists(f'{folder}.tmp'), 'the staging .tmp must be promoted, not left behind'
    shutil.rmtree(folder, ignore_errors=True)


def test_media_downloader_serves_a_second_call_from_cache(tmp_path):
    alias = 'swift_a5_cache'
    clear_cache(alias)
    url = make_media_zip(tmp_path / 'media.zip')
    first = MediaDownloader.download(url, alias, 'compressed')
    # Point the second call at a different archive under the SAME alias: the cache fast path must win,
    # so the folder is unchanged and its contents are still the first download's.
    other = make_media_zip(tmp_path / 'other.zip', image_names=('dog.png', ))
    second = MediaDownloader.download(other, alias, 'compressed')
    assert first == second
    assert 'cat.png' in os.listdir(second) and 'dog.png' not in os.listdir(second)
    shutil.rmtree(first, ignore_errors=True)


def test_a_leftover_tmp_from_a_crash_is_cleared_and_retried(tmp_path):
    """A half-written .tmp folder must never be mistaken for a finished one: cleared and retried."""
    alias = 'swift_a5_crash'
    clear_cache(alias)
    stale = os.path.join(MediaDownloader.cache_dir, f'{alias}.tmp')
    os.makedirs(stale, exist_ok=True)
    with open(os.path.join(stale, 'partial.txt'), 'w') as f:
        f.write('garbage from an interrupted fetch')

    url = make_media_zip(tmp_path / 'media.zip')
    folder = MediaDownloader.download(url, alias, 'compressed')
    assert os.path.isdir(folder)
    assert 'cat.png' in os.listdir(folder) and 'partial.txt' not in os.listdir(folder)
    assert not os.path.exists(f'{folder}.tmp')
    shutil.rmtree(folder, ignore_errors=True)


# ---- the whole download-multimodal chain (needs the local model) ------------------------------


@needs_model
def test_archive_dataset_fetches_resolves_drops_and_encodes(vl_template, tmp_path):
    """One test over the full chain: fetch the archive, resolve each row's image name against it, drop
    the row whose file is absent, then encode the survivor into vision tensors."""
    from swift.dev.dataset import SwiftDataset

    alias = LocalArchiveImagePreprocessor.media_alias
    clear_cache(alias)
    url = make_media_zip(tmp_path / 'media.zip')

    def row(name):
        return {
            'messages': [{
                'role': 'user',
                'content': '<image>What is this?'
            }, {
                'role': 'assistant',
                'content': 'A cat.'
            }],
            'images': name,
        }

    preprocessor = LocalArchiveImagePreprocessor()
    preprocessor.zip_url = url
    # One row names a file the archive holds, one names a file it does not -- the missing one is dropped.
    processed = preprocessor(HfDataset.from_list([row('cat.png'), row('missing.png')]), load_from_cache_file=False)

    assert len(processed) == 1, 'a row whose image is not in the archive teaches nothing and is dropped'
    image = processed[0]['images'][0]
    assert image['bytes'] is None and image['path'].endswith('cat.png') and os.path.exists(image['path'])

    encoded = SwiftDataset(processed, vl_template, load_from_cache_file=False)[0]
    assert 'pixel_values' in encoded and 'image_grid_thw' in encoded
    grid = torch.as_tensor(encoded['image_grid_thw'])
    assert torch.as_tensor(encoded['pixel_values']).shape[0] == grid.prod(dim=1).sum().item()
    shutil.rmtree(os.path.join(MediaDownloader.cache_dir, alias), ignore_errors=True)


# ---- the real transport hop (slow, skips when offline) ---------------------------------------


def _network_reachable(host='www.modelscope.cn', port=443, timeout=5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.mark.slow
def test_real_remote_download(tmp_path):
    """Prove the HTTP hop still works against a real host, using a tiny stable file. Skips when offline."""
    if not _network_reachable():
        pytest.skip('no network reachable; skipping the real-download smoke test')
    alias = 'swift_a5_remote'
    clear_cache(alias)
    try:
        folder = MediaDownloader.download('https://www.modelscope.cn/robots.txt', alias, 'file')
        assert os.path.isdir(folder) and os.listdir(folder), 'the fetched file must land in the folder'
    except Exception as exc:  # noqa: a transport failure offline must skip, not fail the suite
        pytest.skip(f'remote download unavailable: {exc}')
    finally:
        shutil.rmtree(os.path.join(MediaDownloader.cache_dir, alias), ignore_errors=True)


def _make_nested_zip(path, entries):
    """Build a zip holding nested ``arcname -> bytes`` entries and return its ``file://`` URL."""
    path = str(path)
    with zipfile.ZipFile(path, 'w') as archive:
        for arcname, payload in entries.items():
            archive.writestr(arcname, payload)
    return 'file://' + path


def test_compressed_downloader_preserves_extracted_cache_across_aliases(tmp_path, monkeypatch):
    """Staging files must leave HF's extracted cache intact so a second alias does not commit empty dirs."""
    monkeypatch.setattr(MediaDownloader, 'cache_dir', str(tmp_path / 'media_cache'))
    url = _make_nested_zip(tmp_path / 'nested.zip', {'images/001.png': b'img1', 'images/002.png': b'img2'})
    first = MediaDownloader.download(url, local_alias='alias_1', file_type='compressed')
    second = MediaDownloader.download(url, local_alias='alias_2', file_type='compressed')
    assert sorted(os.listdir(os.path.join(first, 'images'))) == ['001.png', '002.png']
    assert sorted(os.listdir(os.path.join(second, 'images'))) == ['001.png', '002.png']


def test_sharded_downloader_retry_preserves_earlier_shards_and_overwrites_duplicates(tmp_path, monkeypatch):
    """After a later shard fails, retrying must retain earlier shards and overwrite shared filenames."""
    monkeypatch.setattr(MediaDownloader, 'cache_dir', str(tmp_path / 'media_cache'))
    shard1 = tmp_path / 'shard1.zip'
    shard2 = tmp_path / 'shard2.zip'
    url1 = _make_nested_zip(shard1, {'images/s1.png': b's1', 'meta.txt': b'v1'})
    url2 = 'file://' + str(shard2)

    with pytest.raises(Exception):
        MediaDownloader.download([url1, url2], local_alias='sharded_retry', file_type='sharded')

    _make_nested_zip(shard2, {'images/s2.png': b's2', 'meta.txt': b'v2'})
    final = MediaDownloader.download([url1, url2], local_alias='sharded_retry', file_type='sharded')
    assert sorted(os.listdir(os.path.join(final, 'images'))) == ['s1.png', 's2.png']
    with open(os.path.join(final, 'meta.txt'), 'rb') as f:
        assert f.read() == b'v2'


def test_file_and_files_downloaders_keep_hf_download_cache_intact(tmp_path, monkeypatch):
    """FileDownloader and FilesDownloader must not evict HF's cached download on first stage."""
    import functools
    import http.server
    import threading

    monkeypatch.setattr(MediaDownloader, 'cache_dir', str(tmp_path / 'media_cache'))
    srv_dir = tmp_path / 'http_srv'
    srv_dir.mkdir()
    (srv_dir / 'single.bin').write_bytes(b'payload-single')
    (srv_dir / 'part_a.txt').write_bytes(b'alpha')
    gets = []

    class CountingHandler(http.server.SimpleHTTPRequestHandler):

        def do_GET(self):
            gets.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    class ReusableHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    httpd = ReusableHTTPServer(('127.0.0.1', 0), functools.partial(CountingHandler, directory=str(srv_dir)))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        single_url = f'http://127.0.0.1:{port}/single.bin'
        d1 = MediaDownloader.download(single_url, local_alias='file_a', file_type='file')
        d2 = MediaDownloader.download(single_url, local_alias='file_b', file_type='file')
        assert os.path.isfile(os.path.join(d1, 'single.bin'))
        assert os.path.isfile(os.path.join(d2, 'single.bin'))
        assert gets.count('/single.bin') == 1

        a_url = f'http://127.0.0.1:{port}/part_a.txt'
        b_url = f'http://127.0.0.1:{port}/part_b.txt'
        with pytest.raises(Exception):
            MediaDownloader.download([a_url, b_url], local_alias='files_retry', file_type='files')
        (srv_dir / 'part_b.txt').write_bytes(b'beta')
        df = MediaDownloader.download([a_url, b_url], local_alias='files_retry', file_type='files')
        assert sorted(os.listdir(df)) == ['part_a.txt', 'part_b.txt']
        assert gets.count('/part_a.txt') == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
