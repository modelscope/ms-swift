import json
import unittest

import numpy as np
import torch

from swift.utils.utils import check_json_format


class TestCheckJsonFormatKeys(unittest.TestCase):

    def test_non_json_mapping_keys_are_normalized(self):
        obj = {np.int64(7): np.float32(1.5), torch.float32: 'ok', (1, 2): 'tuple-key'}
        res = check_json_format(obj)
        self.assertEqual(json.loads(json.dumps(res)), {'7': 1.5, 'float32': 'ok', '[1, 2]': 'tuple-key'})
        self.assertEqual(res[7], 1.5)

    def test_token_safe_still_masks_token_values(self):
        obj = {'auth_token': 'secret', np.str_('name'): 'alice'}
        res = check_json_format(obj)
        self.assertEqual(res, {'auth_token': None, 'name': 'alice'})
        self.assertEqual(json.loads(json.dumps(res)), {'auth_token': None, 'name': 'alice'})

    def test_nested_mapping_keys_are_normalized(self):
        obj = {'items': [{np.int32(3): {'x_token': 'abc'}}]}
        res = check_json_format(obj)
        self.assertEqual(json.loads(json.dumps(res)), {'items': [{'3': {'x_token': None}}]})


if __name__ == '__main__':
    unittest.main()
