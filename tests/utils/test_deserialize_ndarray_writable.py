import unittest

import numpy as np
from pydantic import TypeAdapter

from swift.infer_engine.protocol import NumpyArray, deserialize_ndarray, serialize_ndarray


class TestDeserializeNdarray(unittest.TestCase):

    def test_roundtrip_returns_writable_array(self):
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        restored = deserialize_ndarray(serialize_ndarray(arr))
        self.assertTrue(restored.flags.writeable)
        np.testing.assert_array_equal(restored, arr)
        restored[0, 0] = -1.0
        self.assertEqual(restored[0, 0], -1.0)
        self.assertEqual(arr[0, 0], 0.0)

    def test_pydantic_validator_returns_writable_array(self):
        arr = np.array([[1, 2], [3, 4]], dtype=np.int64)
        adapter = TypeAdapter(NumpyArray)
        restored = adapter.validate_python(serialize_ndarray(arr))
        self.assertTrue(restored.flags.writeable)
        np.testing.assert_array_equal(restored, arr)
        restored += 10
        np.testing.assert_array_equal(restored, arr + 10)

    def test_passthrough_values(self):
        self.assertIsNone(deserialize_ndarray(None))
        self.assertEqual(deserialize_ndarray({'a': 1}), {'a': 1})


if __name__ == '__main__':
    unittest.main()
