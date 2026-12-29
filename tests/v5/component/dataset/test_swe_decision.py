# Copyright (c) ModelScope Contributors. All rights reserved.
import contextlib
import unittest
from datasets import Dataset
from unittest import mock

from swift.dev.dataset.loader.base import DATASET_MAPPING, DatasetLoader, match_dataset_type
from swift.dev.dataset.loader.decision import SweDecisionLoader
from swift.dev.dataset.meta import DatasetInfo, SubsetMeta
from swift.dev.dataset.preprocessor.decision import SweDecisionPreprocessor


def _record(task='routing', **overrides):
    record = {
        'task': task,
        'env': 'The build fails on import.',
        'objective': 'Which fix resolves the failure?',
        'options': [{
            'id': 'a',
            'text': 'Add the missing import'
        }, {
            'id': 'b',
            'text': 'Pin the dependency'
        }],
        'target': {
            'b': 0.2,
            'a': 0.8
        },
    }
    record.update(overrides)
    return record


class SweDecisionPreprocessorTests(unittest.TestCase):

    def setUp(self):
        self.pp = SweDecisionPreprocessor()

    def test_record_becomes_one_choice_question_in_option_order(self):
        out = self.pp.preprocess(_record())
        self.assertEqual(out['kinds'], ['choice'])
        self.assertEqual(out['questions'], ['Which fix resolves the failure?'])
        self.assertEqual(out['options'], [['Add the missing import', 'Pin the dependency']])
        # The target is keyed by option id, so its dict order must not decide the gold order.
        self.assertEqual(out['target_probs'], [[0.8, 0.2]])
        self.assertEqual(out['messages'][0]['content'], 'The build fails on import.')

    def test_json_text_target_is_decoded(self):
        out = self.pp.preprocess(_record(target='{"a": 0.1, "b": 0.9}'))
        self.assertEqual(out['target_probs'], [[0.1, 0.9]])

    def test_unknown_task_and_target_missing_an_option_are_rejected(self):
        with self.assertRaises(ValueError):
            self.pp.preprocess(_record(task='review'))
        with self.assertRaises(ValueError):
            self.pp.preprocess(_record(target={'a': 1.0}))


class SweDecisionLoaderTests(unittest.TestCase):

    def test_weak_subsets_filter_the_task_column(self):
        rows = [_record('programming'), _record('routing'), _record('programming')]
        loader = SweDecisionLoader(DatasetInfo(dataset='swe_decision', source='ms'))
        with mock.patch.object(DatasetLoader, 'load_split', return_value=Dataset.from_list(rows)), \
                mock.patch.object(SweDecisionLoader, 'serialised', return_value=contextlib.nullcontext()):
            routing = loader.load_split(SubsetMeta('routing'), 'train')
            programming = loader.load_split(SubsetMeta('programming'), 'train')
        self.assertEqual([r['task'] for r in routing], ['routing'])
        self.assertEqual([r['task'] for r in programming], ['programming', 'programming'])
        # A materialised split is loaded once and shared between the subsets.
        self.assertEqual(len(loader._raw_splits), 1)

    def test_hub_id_resolves_to_the_train_family(self):
        self.assertEqual(match_dataset_type('uchicagobooth/SWE-Decision'), 'swe_decision')
        self.assertEqual(match_dataset_type('swe_decision_val'), 'swe_decision_val')
        self.assertEqual(DATASET_MAPPING['swe_decision'].split, ('train', ))
        self.assertEqual(DATASET_MAPPING['swe_decision_val'].split, ('validation', ))
        self.assertEqual(DATASET_MAPPING['swe_decision_test'].split, ('test', ))


if __name__ == '__main__':
    unittest.main()
