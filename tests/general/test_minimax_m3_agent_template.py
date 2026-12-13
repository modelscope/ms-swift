# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.agent_template.minimax_m3 import _parse_xml_value, _to_xml


class TestMinimaxM3XmlParsing(unittest.TestCase):

    def test_nested_item_lists_round_trip(self):
        samples = [
            [[1, 2], [3, 4]],
            [[[1], [2, 3]], [[4]]],
            [{'a': [1, 2]}, {'b': [{'c': [3, 4]}]}],
            {'matrix': [[1, 2], [3, 4]]},
        ]
        for value in samples:
            with self.subTest(value=value):
                self.assertEqual(_parse_xml_value(_to_xml(value)), value)


if __name__ == '__main__':
    unittest.main()
