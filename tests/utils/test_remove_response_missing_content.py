import unittest

from swift.utils.utils import remove_response


class TestRemoveResponseMissingContent(unittest.TestCase):

    def test_tool_call_only_assistant_message(self):
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'tool_calls': []}]
        self.assertIsNone(remove_response(messages))
        self.assertEqual(messages, [{'role': 'user', 'content': 'hi'}])

    def test_assistant_with_content_unchanged(self):
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}]
        self.assertEqual(remove_response(messages), 'hello')
        self.assertEqual(messages, [{'role': 'user', 'content': 'hi'}])

    def test_non_assistant_tail_kept(self):
        messages = [{'role': 'user', 'content': 'hi'}]
        self.assertIsNone(remove_response(messages))
        self.assertEqual(len(messages), 1)


if __name__ == '__main__':
    unittest.main()
