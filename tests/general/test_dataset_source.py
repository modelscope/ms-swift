import os
import tempfile
import unittest
from datasets import Dataset as HfDataset
from unittest.mock import MagicMock, patch

from swift.arguments.base_args.data_args import DataArguments
from swift.dataset import DatasetMeta, DatasetSyntax, load_dataset
from swift.dataset.loader import DatasetLoader, SubsetDataset


class TestDatasetSourceSelection(unittest.TestCase):

    def test_dataset_syntax_parses_explicit_hub_prefixes(self):
        self.assertIs(DatasetSyntax.parse('hf::example-org/dataset').use_hf, True)
        self.assertIs(DatasetSyntax.parse('ms::example-org/dataset').use_hf, False)

    def test_explicit_ms_source_overrides_global_hf_default(self):
        observed = []

        def fake_load_repo_dataset(self, dataset_id, subset, *, use_hf=None, revision=None):
            observed.append((dataset_id, use_hf))
            return HfDataset.from_dict(
                {'messages': [[{
                    'role': 'user',
                    'content': 'hello',
                }, {
                    'role': 'assistant',
                    'content': 'world',
                }]]})

        with patch.object(DatasetSyntax, 'get_dataset_meta', return_value=DatasetMeta()), \
                patch.object(DatasetLoader, '_load_repo_dataset', new=fake_load_repo_dataset):
            train_dataset, val_dataset = load_dataset('ms::example-org/private-dataset', use_hf=True)

        self.assertEqual(observed, [('example-org/private-dataset', False)])
        self.assertEqual(len(train_dataset), 1)
        self.assertIsNone(val_dataset)

    def test_dataset_syntax_parses_revision_and_preserves_paths(self):
        parsed = DatasetSyntax.parse('hf::org/ds@v1.0:sub1/sub2#500')
        self.assertEqual(parsed.dataset, 'org/ds')
        self.assertEqual(parsed.revision, 'v1.0')
        self.assertEqual(parsed.subsets, ['sub1', 'sub2'])
        self.assertEqual(parsed.dataset_sample, 500)
        self.assertIs(parsed.use_hf, True)
        self.assertEqual(parsed.get_raw(), 'org/ds@v1.0:sub1/sub2#500')

        branch = DatasetSyntax.parse('org/ds@feature/v2#10')
        self.assertEqual(branch.dataset, 'org/ds')
        self.assertEqual(branch.revision, 'feature/v2')
        self.assertEqual(branch.dataset_sample, 10)
        self.assertEqual(branch.get_raw(), 'org/ds@feature/v2#10')

        self.assertIsNone(DatasetSyntax.parse('org/ds@').revision)
        self.assertEqual(DatasetSyntax.parse('org/ds@').dataset, 'org/ds')
        self.assertIsNone(DatasetSyntax.parse('@v1').revision)
        self.assertEqual(DatasetSyntax.parse('@v1').dataset, '@v1')

        missing_local = DatasetSyntax.parse('/nonexistent/user@corp/train.jsonl')
        self.assertEqual(missing_local.dataset, '/nonexistent/user@corp/train.jsonl')
        self.assertIsNone(missing_local.revision)

        with tempfile.TemporaryDirectory() as tmpdir:
            local_file = os.path.join(tmpdir, 'user@corp.jsonl')
            with open(local_file, 'w', encoding='utf-8') as f:
                f.write('{}\n')
            self.assertEqual(DatasetSyntax.parse(local_file).dataset, local_file)
            self.assertIsNone(DatasetSyntax.parse(local_file).revision)
            sampled = DatasetSyntax.parse(f'{local_file}#5')
            self.assertEqual(sampled.dataset, local_file)
            self.assertEqual(sampled.dataset_sample, 5)
            self.assertIsNone(sampled.revision)

    def test_dataset_revision_precedence(self):
        observed = []

        def fake_load_repo_dataset(self, dataset_id, subset, *, use_hf=None, revision=None):
            observed.append((dataset_id, use_hf, revision))
            return HfDataset.from_dict(
                {'messages': [[{
                    'role': 'user',
                    'content': 'hello',
                }, {
                    'role': 'assistant',
                    'content': 'world',
                }]]})

        meta = DatasetMeta(hf_revision='meta-hf-rev', ms_revision='meta-ms-rev')
        with patch.object(DatasetSyntax, 'get_dataset_meta', return_value=meta), \
                patch.object(DatasetLoader, '_load_repo_dataset', new=fake_load_repo_dataset):
            load_dataset(['hf::org/ds1@inline-rev', 'hf::org/ds2'], use_hf=True, dataset_revision='cli-rev')
            load_dataset('hf::org/ds3', use_hf=True, dataset_revision='   ')

        expected = [
            ('org/ds1', True, 'inline-rev'),
            ('org/ds2', True, 'cli-rev'),
            ('org/ds3', True, 'meta-hf-rev'),
        ]
        self.assertEqual(observed, expected)

    def test_local_folder_ignores_dataset_revision(self):
        captured = {}

        def fake_hub_load_dataset(dataset_id, subset_name, split, **kwargs):
            captured['dataset_id'] = dataset_id
            captured['revision'] = kwargs.get('revision')
            return HfDataset.from_dict(
                {'messages': [[{
                    'role': 'user',
                    'content': 'hello',
                }, {
                    'role': 'assistant',
                    'content': 'world',
                }]]})

        fake_hub = MagicMock()
        fake_hub.load_dataset.side_effect = fake_hub_load_dataset
        with tempfile.TemporaryDirectory() as tmpdir, \
                patch('swift.dataset.loader.get_hub', return_value=fake_hub):
            loader = DatasetLoader(remove_unused_columns=False)
            subset = SubsetDataset(split=['train'], preprocess_func=lambda ds, **_: ds)
            loader._load_repo_dataset(tmpdir, subset, use_hf=True, revision='v2')

        self.assertEqual(captured['dataset_id'], tmpdir)
        self.assertIsNone(captured['revision'])

    def test_data_arguments_forwards_dataset_revision(self):
        args = DataArguments(dataset_revision='v1.2')
        args.use_hf = True
        args.hub_token = None
        self.assertEqual(args.get_dataset_kwargs()['dataset_revision'], 'v1.2')


if __name__ == '__main__':
    unittest.main()
