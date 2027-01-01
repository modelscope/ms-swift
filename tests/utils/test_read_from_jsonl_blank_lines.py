import os
import tempfile
import unittest

from swift.utils.io_utils import read_from_jsonl


class TestReadFromJsonlBlankLines(unittest.TestCase):

    def test_blank_lines_are_skipped(self):
        content = '{"a": 1}\n\n   \n{"a": 2}\n\t\n'
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = os.path.join(tmpdir, 'data.jsonl')
            with open(fpath, 'w', encoding='utf-8') as f:
                f.write(content)
            self.assertEqual(read_from_jsonl(fpath), [{'a': 1}, {'a': 2}])

    def test_empty_file_returns_empty_list(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = os.path.join(tmpdir, 'empty.jsonl')
            with open(fpath, 'w', encoding='utf-8') as f:
                f.write('\n\n')
            self.assertEqual(read_from_jsonl(fpath), [])


if __name__ == '__main__':
    unittest.main()
