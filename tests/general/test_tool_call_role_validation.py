# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from copy import deepcopy

from swift.dataset import MessagesPreprocessor
from swift.template.template_inputs import StdTemplateInputs, normalize_openai_tool_calls


class TestToolCallRoleValidation(unittest.TestCase):

    @staticmethod
    def _row(role):
        return {
            'messages': [{
                'role':
                role,
                'content':
                'text',
                'tool_calls': [{
                    'type': 'function',
                    'function': {
                        'name': 'search',
                        'arguments': '{"query": "swift"}'
                    }
                }]
            }]
        }

    def test_non_assistant_tool_calls_rejected(self):
        for role in ('user', 'system', 'tool', 'tool_response'):
            with self.subTest(role=role):
                row = self._row(role)
                with self.assertRaisesRegex(ValueError, 'require an assistant role'):
                    normalize_openai_tool_calls(deepcopy(row['messages']))
                with self.assertRaisesRegex(ValueError, 'require an assistant role'):
                    StdTemplateInputs.from_dict(deepcopy(row))
                with self.assertRaisesRegex(ValueError, 'require an assistant role'):
                    MessagesPreprocessor().preprocess(deepcopy(row))

    def test_strict_and_non_strict_preprocessing(self):
        preprocessor = MessagesPreprocessor()
        invalid = self._row('user')['messages']
        valid = [{'role': 'user', 'content': 'Hello'}, {'role': 'assistant', 'content': 'Hi'}]
        with self.assertRaisesRegex(ValueError, 'require an assistant role'):
            preprocessor.batched_preprocess({'messages': [deepcopy(invalid)]},
                                            strict=True,
                                            ignore_max_length_error=False)
        result = preprocessor.batched_preprocess({'messages': [deepcopy(invalid), deepcopy(valid)]},
                                                 strict=False,
                                                 ignore_max_length_error=False)
        self.assertEqual(result['messages'], [valid])

    def test_assistant_tool_calls_preserved(self):
        normalized = normalize_openai_tool_calls(self._row('assistant')['messages'])
        self.assertEqual([message['role'] for message in normalized], ['assistant', 'tool_call'])
        self.assertEqual(normalized[1]['content'], {'name': 'search', 'arguments': {'query': 'swift'}})

    def test_nullable_or_empty_tool_calls(self):
        for empty in (None, []):
            with self.subTest(empty=empty):
                messages = [{'role': 'user', 'content': 'text', 'tool_calls': empty}]
                self.assertEqual(normalize_openai_tool_calls(deepcopy(messages)), messages)

    def test_native_tool_call_unchanged(self):
        messages = [{'role': 'tool_call', 'content': {'name': 'search', 'arguments': {}}}]
        self.assertEqual(normalize_openai_tool_calls(deepcopy(messages)), messages)


if __name__ == '__main__':
    unittest.main()
