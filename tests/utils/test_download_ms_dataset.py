# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import tempfile
import unittest
from unittest.mock import patch

from swift.dataset.dataset_meta import BaseDatasetLoader


class TestDownloadMsDataset(unittest.TestCase):

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp_dir.name
        self.urls = []

        def fake_download(url, local_path, cookies=None):
            self.urls.append(url)
            with open(local_path, 'w', encoding='utf-8') as f:
                f.write(url.rsplit('=', 1)[-1])

        self._patches = [
            patch('swift.dataset.dataset_meta.MS_CACHE_HOME', self.tmp_dir),
            patch('swift.dataset.dataset_meta.ModelScopeConfig.get_cookies', return_value=None),
            patch('swift.dataset.dataset_meta.download_ms_file', side_effect=fake_download),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._tmp_dir.cleanup()

    def test_each_file_uses_its_own_url(self):
        local_dir = BaseDatasetLoader.download_ms_dataset('org/dataset', ['a.json', 'b.json'])

        self.assertEqual([url.rsplit('=', 1)[-1] for url in self.urls], ['a.json', 'b.json'])
        for name in ('a.json', 'b.json'):
            with open(os.path.join(local_dir, name), encoding='utf-8') as f:
                self.assertEqual(f.read(), name)

    def test_nested_remote_path(self):
        local_dir = BaseDatasetLoader.download_ms_dataset('org/dataset', ['sub/c.json'])

        self.assertEqual(self.urls[0].rsplit('=', 1)[-1], 'sub/c.json')
        with open(os.path.join(local_dir, 'sub', 'c.json'), encoding='utf-8') as f:
            self.assertEqual(f.read(), 'sub/c.json')

    def test_existing_file_is_not_downloaded_again(self):
        BaseDatasetLoader.download_ms_dataset('org/dataset', ['a.json'])
        BaseDatasetLoader.download_ms_dataset('org/dataset', ['a.json'])

        self.assertEqual(len(self.urls), 1)


if __name__ == '__main__':
    unittest.main()
