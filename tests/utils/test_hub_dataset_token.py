# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

from datasets import Dataset as HfDataset

from swift.dataset import DatasetMeta, DatasetSyntax
from swift.dataset.loader import DatasetLoader
from swift.hub import HFHub, MSHub


class TestHubDatasetToken(unittest.TestCase):

    @patch('datasets.load_dataset')
    def test_hf_load_dataset_forwards_token(self, mock_load_dataset):
        HFHub.load_dataset('org/private-dataset', None, 'train', token='hf_secret')

        self.assertEqual(mock_load_dataset.call_args.kwargs['token'], 'hf_secret')

    @patch('datasets.load_dataset')
    def test_hf_load_dataset_omits_empty_token(self, mock_load_dataset):
        # An explicit token=None overrides the token cached by huggingface_hub.
        HFHub.load_dataset('org/public-dataset', None, 'train')

        self.assertNotIn('token', mock_load_dataset.call_args.kwargs)

    @patch.object(MSHub, 'try_login', return_value=True)
    @patch('modelscope.MsDataset.load')
    def test_ms_load_dataset_forwards_token_to_login(self, mock_load, mock_try_login):
        MSHub.load_dataset('org/private-dataset', None, 'train', token='ms_secret')

        mock_try_login.assert_called_once_with('ms_secret')

    def test_dataset_loader_forwards_hub_token(self):
        hf_dataset = HfDataset.from_list(
            [{'messages': [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}]}])
        hub = MagicMock()
        hub.load_dataset.return_value = hf_dataset
        loader = DatasetLoader(hub_token='hf_secret', num_proc=1)

        with patch('swift.dataset.loader.get_hub', return_value=hub), \
                patch('swift.dataset.loader.safe_ddp_context', lambda *a, **k: nullcontext()):
            loader.load(DatasetSyntax.parse('org/private-dataset'), DatasetMeta(), use_hf=True)

        hub.load_dataset.assert_called_once()
        self.assertEqual(hub.load_dataset.call_args.kwargs['token'], 'hf_secret')


if __name__ == '__main__':
    unittest.main()
