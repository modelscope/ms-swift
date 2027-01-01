import os
import unittest
from unittest.mock import patch

from swift.utils.env import get_dist_setting, get_node_setting


class TestEnvEmptyIntVars(unittest.TestCase):

    @patch.dict(os.environ, {'RANK': '', 'LOCAL_RANK': ' ', 'WORLD_SIZE': '', 'LOCAL_WORLD_SIZE': ''}, clear=True)
    def test_empty_dist_vars_fall_back_to_defaults(self):
        self.assertEqual(get_dist_setting(), (-1, -1, 1, 1))

    @patch.dict(os.environ, {'NODE_RANK': '', 'NNODES': ''}, clear=True)
    def test_empty_node_vars_fall_back_to_defaults(self):
        self.assertEqual(get_node_setting(), (0, 1))

    @patch.dict(os.environ, {'RANK': '2', 'LOCAL_RANK': '1', 'WORLD_SIZE': '8', 'LOCAL_WORLD_SIZE': '4'}, clear=True)
    def test_valid_dist_vars_still_parsed(self):
        self.assertEqual(get_dist_setting(), (2, 1, 8, 4))

    @patch.dict(os.environ, {'RANK': 'not-a-number', 'WORLD_SIZE': '4'}, clear=True)
    def test_non_numeric_var_falls_back(self):
        self.assertEqual(get_dist_setting()[0], -1)
        self.assertEqual(get_dist_setting()[2], 4)


if __name__ == '__main__':
    unittest.main()
