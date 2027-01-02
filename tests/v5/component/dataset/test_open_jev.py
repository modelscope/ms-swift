# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import unittest

from swift.dev.dataset.loader.base import DATASET_MAPPING, match_dataset_type
from swift.dev.dataset.loader.decision import _OPEN_JEV_SUBSETS
from swift.dev.dataset.preprocessor.decision import OpenJevPreprocessor

_ROW_KEYS = {'messages', 'questions', 'kinds', 'options', 'target_probs'}


def _row(**overrides):
    row = {
        'id': 'customer-control-v1:42:1:category',
        'kind': 'choice',
        'question': 'Which category is the request?',
        'options': ['account', 'bug_report', 'billing', 'other'],
        'target': [1.0, 0.0, 0.0, 0.0],
        'state_json': json.dumps({
            'title': 'A case',
            'body': 'the customer cannot log in'
        }, ensure_ascii=False),
    }
    row.update(overrides)
    return row


class OpenJevPreprocessorTests(unittest.TestCase):

    def setUp(self):
        self.pp = OpenJevPreprocessor()

    def test_choice_row_keeps_option_order_and_aligned_target(self):
        out = self.pp.preprocess(_row())
        self.assertEqual(set(out), _ROW_KEYS)
        self.assertEqual(out['kinds'], ['choice'])
        self.assertEqual(out['questions'], ['Which category is the request?'])
        self.assertEqual(out['options'], [['account', 'bug_report', 'billing', 'other']])
        self.assertEqual(out['target_probs'], [[1.0, 0.0, 0.0, 0.0]])

    def test_structured_state_is_rendered_as_json(self):
        state = {'title': 'A case', 'body': 'the customer cannot log in'}
        content = self.pp.preprocess(_row(state_json=json.dumps(state, ensure_ascii=False)))['messages'][0]['content']
        self.assertEqual(json.loads(content), state)

    def test_plain_state_text_is_kept_verbatim(self):
        content = self.pp.preprocess(_row(state_json='free-form state text'))['messages'][0]['content']
        self.assertEqual(content, 'free-form state text')

    def test_json_encoded_string_state_is_unquoted(self):
        content = self.pp.preprocess(_row(state_json=json.dumps('plain state')))['messages'][0]['content']
        self.assertEqual(content, 'plain state')

    def test_kind_alias_and_option_objects(self):
        out = self.pp.preprocess(
            _row(kind='mcq', options=[{
                'key': 'a',
                'text': 'Account'
            }, {
                'text': 'Billing'
            }], target=[0.0, 1.0]))
        self.assertEqual(out['kinds'], ['choice'])
        self.assertEqual(out['options'], [['Account', 'Billing']])
        self.assertEqual(out['target_probs'], [[0.0, 1.0]])

    def test_noul_is_rendered_on_the_fixed_false_true_slots(self):
        out = self.pp.preprocess(_row(kind='noul', options=['no', 'yes'], target=[1.0, 0.0]))
        self.assertEqual(out['options'], [['false', 'true']])
        self.assertEqual(out['target_probs'], [[1.0, 0.0]])
        reversed_out = self.pp.preprocess(_row(kind='noul', options=['yes', 'no'], target=[1.0, 0.0]))
        self.assertEqual(reversed_out['options'], [['false', 'true']])
        self.assertEqual(reversed_out['target_probs'], [[0.0, 1.0]])

    def test_unlabeled_noul_row_keeps_the_fixed_slots_without_target(self):
        row = _row(kind='noul', options=['no', 'yes'])
        del row['target']
        out = self.pp.preprocess(row)
        self.assertEqual(out['options'], [['false', 'true']])
        self.assertNotIn('target_probs', out)

    def test_noul_options_outside_true_false_are_rejected(self):
        with self.assertRaises(ValueError):
            self.pp.preprocess(_row(kind='noul', options=['maybe', 'no'], target=[1.0, 0.0]))

    def test_noul_target_longer_than_options_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pp.preprocess(_row(kind='noul', options=['no', 'yes'], target=[1.0, 0.0, 0.0]))

    def test_unlabeled_row_has_no_target_probs(self):
        row = _row()
        del row['target']
        out = self.pp.preprocess(row)
        self.assertNotIn('target_probs', out)
        self.assertEqual(set(out), _ROW_KEYS - {'target_probs'})

    def test_missing_options_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pp.preprocess(_row(options=None))

    def test_target_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pp.preprocess(_row(target=[1.0, 0.0]))

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pp.preprocess(_row(kind='ranking'))


class OpenJevRegistrationTests(unittest.TestCase):

    def test_open_jev_family(self):
        cls = DATASET_MAPPING['open_jev']
        self.assertEqual(list(cls.iter_ids()), [('ZefanCai/Open-Jev', None)])
        self.assertEqual(list(cls.subsets), list(_OPEN_JEV_SUBSETS))
        self.assertIs(cls.preprocessor, OpenJevPreprocessor)

    def test_open_jev_v11_family(self):
        cls = DATASET_MAPPING['open_jev_v11']
        self.assertEqual(list(cls.iter_ids()), [('ZefanCai/Open-Jev-v1.1', None)])
        self.assertIs(cls.preprocessor, OpenJevPreprocessor)

    def test_per_model_names_are_gone(self):
        for model in ('jev', 'clef', 'omnijev', 'kev', 'laya', 'startlux'):
            self.assertNotIn(f'open_jev_{model}', DATASET_MAPPING)
            self.assertNotIn(f'open_jev_{model}_v11', DATASET_MAPPING)

    def test_hub_ids_resolve_to_the_family(self):
        self.assertEqual(match_dataset_type('ZefanCai/Open-Jev'), 'open_jev')
        self.assertEqual(match_dataset_type('ZefanCai/Open-Jev-v1.1'), 'open_jev_v11')


if __name__ == '__main__':
    unittest.main()
