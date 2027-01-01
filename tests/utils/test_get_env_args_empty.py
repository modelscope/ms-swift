import os
import unittest
from unittest.mock import patch

from swift.utils.utils import get_env_args


class TestGetEnvArgsEmpty(unittest.TestCase):

    @patch.dict(os.environ, {'SWIFT_TEST_INT_ARG': ''})
    def test_empty_int_env_uses_default(self):
        self.assertEqual(get_env_args('swift_test_int_arg', int, 42), 42)

    @patch.dict(os.environ, {'SWIFT_TEST_BOOL_ARG': '   '})
    def test_whitespace_bool_env_uses_default(self):
        self.assertEqual(get_env_args('swift_test_bool_arg', bool, True), True)

    @patch.dict(os.environ, {'SWIFT_TEST_INT_ARG': '7'})
    def test_non_empty_env_still_parsed(self):
        self.assertEqual(get_env_args('swift_test_int_arg', int, 42), 7)


if __name__ == '__main__':
    unittest.main()
