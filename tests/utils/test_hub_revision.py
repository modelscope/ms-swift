# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from unittest.mock import patch

from swift.hub import HFHub


class TestHFHubRevision(unittest.TestCase):

    @patch('datasets.load_dataset')
    def test_load_dataset_keeps_explicit_revision(self, mock_load_dataset):
        HFHub.load_dataset('org/dataset', None, 'train', revision='master')

        self.assertEqual(mock_load_dataset.call_args.kwargs['revision'], 'master')

    @patch('huggingface_hub.snapshot_download')
    def test_download_model_keeps_explicit_revision(self, mock_snapshot_download):
        HFHub.download_model('org/model', revision='master')

        self.assertEqual(mock_snapshot_download.call_args.kwargs['revision'], 'master')


if __name__ == '__main__':
    unittest.main()
