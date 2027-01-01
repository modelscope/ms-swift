# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.template.utils import messages_to_history


class TestMessagesToHistoryEmpty(unittest.TestCase):

    def test_empty_messages(self):
        self.assertEqual(
            messages_to_history([]), {
                'history': [],
                'history_roles': [],
                'query': None,
                'query_role': None,
                'response': None,
                'system': None,
            })

    def test_system_only_messages(self):
        res = messages_to_history([{'role': 'system', 'content': 'sys'}])
        self.assertEqual(res['system'], 'sys')
        self.assertIsNone(res['query'])
        self.assertEqual(res['history'], [])

    def test_non_empty_messages_unchanged(self):
        res = messages_to_history([{
            'role': 'system',
            'content': 'sys'
        }, {
            'role': 'user',
            'content': 'q'
        }, {
            'role': 'assistant',
            'content': 'a'
        }])
        self.assertEqual(res['system'], 'sys')
        self.assertEqual(res['query'], 'q')
        self.assertEqual(res['response'], 'a')
        self.assertEqual(res['history'], [])


if __name__ == '__main__':
    unittest.main()
