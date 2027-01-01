import os
import tempfile
import unittest
from unittest.mock import patch

from swift.utils.media_utils import SafeMediaPath


class TestSafeMediaRootDir(unittest.TestCase):

    def test_root_allowed_dir_accepts_absolute_paths(self):
        with patch.dict(os.environ, {'SWIFT_MEDIA_ALLOWED_DIRS': '/'}):
            for path in ['/tmp/example.png', '/Users/example/a.jpg']:
                self.assertEqual(SafeMediaPath.check(path), path)

    def test_specific_dir_still_rejects_outside_and_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            inside = os.path.join(tmpdir, 'ok.png')
            outside = os.path.join(os.path.dirname(tmpdir), 'secret.png')
            with patch.dict(os.environ, {'SWIFT_MEDIA_ALLOWED_DIRS': tmpdir + os.sep}):
                self.assertEqual(SafeMediaPath.check(inside), inside)
                with self.assertRaises(ValueError):
                    SafeMediaPath.check(outside)
                with self.assertRaises(ValueError):
                    SafeMediaPath.check(os.path.join(tmpdir, '..', 'secret.png'))


if __name__ == '__main__':
    unittest.main()
