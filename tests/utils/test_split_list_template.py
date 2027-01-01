import unittest

from swift.template.base import Template


class TestTemplateSplitList(unittest.TestCase):

    def test_sentinel_does_not_create_spurious_empty_segment(self):
        self.assertEqual(Template._split_list([1, 99], 99), [[1]])
        self.assertEqual(Template._split_list([1, 99, 2, 99], 99), [[1], [2]])
        self.assertEqual(Template._split_list([], 99), [])

    def test_normal_splits_unchanged(self):
        self.assertEqual(Template._split_list([1, 99, 2, 99, 3], 99), [[1], [2], [3]])
        self.assertEqual(Template._split_list([99, 1], 99), [[], [1]])
        self.assertEqual(Template._split_list([1, 2], 99), [[1, 2]])


if __name__ == '__main__':
    unittest.main()
