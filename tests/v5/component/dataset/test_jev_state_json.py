# Copyright (c) ModelScope Contributors. All rights reserved.

"""v5 reads an Open-Jev record whose state arrives as ``state_json``.

The published corpus encodes the state as a JSON string; JEV renders it verbatim (compact JSON for a
structured value) rather than flattening the dict to its values. A 3-level ``score`` question must keep
its arity so the target distribution lines up with the head's verbalizer slots.
"""
import json
import unittest

from swift.dev.dataset.preprocessor.decision import JevPreprocessor


class JevStateJsonTests(unittest.TestCase):

    def test_state_json_three_level_score(self):
        state = {'title': 'A case', 'body': 'the patient reports mild pain'}
        row = {
            'state_json': json.dumps(state, ensure_ascii=False),
            'kind': 'score',
            'question': 'rate severity',
            'options': ['low', 'mid', 'high'],
            'target_probs': [0.1, 0.2, 0.7],
        }
        rows = JevPreprocessor().preprocess(row)
        self.assertEqual(len(rows), 1)
        out = rows[0]
        content = out['messages'][0]['content']
        self.assertTrue(content.strip())
        self.assertEqual(json.loads(content), state)
        self.assertEqual(out['kinds'], ['score'])
        self.assertEqual(out['options'], [['low', 'mid', 'high']])
        self.assertEqual(len(out['options'][0]), 3)
        self.assertEqual(out['target_probs'], [[0.1, 0.2, 0.7]])

    def test_plain_state_string_is_kept_verbatim(self):
        row = {
            'state_json': 'free-form state text',
            'kind': 'score',
            'question': 'rate severity',
            'options': ['low', 'mid', 'high'],
        }
        out = JevPreprocessor().preprocess(row)[0]
        self.assertEqual(out['messages'][0]['content'], 'free-form state text')


if __name__ == '__main__':
    unittest.main()