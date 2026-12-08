# Copyright (c) ModelScope Contributors. All rights reserved.
"""The cross-rank preprocessing lock key must be identical on every node for the same data."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import json

ROWS = [
    {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(30)
]


class TestPreprocessLockKey(unittest.TestCase):
    def test_preprocess_lock_key_names_the_content(self):
        import datasets

        from swift.dev.dataset.preprocessor.base import Preprocessor

        a = datasets.Dataset.from_list([{"x": 1}, {"x": 2}])
        b = datasets.Dataset.from_list([{"x": 1}, {"x": 3}])
        self.assertEqual(Preprocessor._rank_invariant_key(a), Preprocessor._rank_invariant_key(a.flatten_indices()))
        self.assertNotEqual(Preprocessor._rank_invariant_key(a), Preprocessor._rank_invariant_key(b))

    def test_preprocess_lock_key_ignores_file_mtime(self):
        import datasets

        from swift.dev.dataset.preprocessor import base

        keys = []
        tmp = tempfile.mkdtemp()
        try:
            for n in range(2):  # two nodes: same rows, different file mtime -> different fingerprint
                path = f"{tmp}/n{n}.jsonl"
                with open(path, "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in ROWS[:4])
                os.utime(path, (1000 + n, 1000 + n))
                ds = datasets.load_dataset("json", data_files=path, split="train", cache_dir=f"{tmp}/c{n}")
                base._PREPROCESS_CALLS.clear()  # each node starts the run from scratch
                with mock.patch("twinkle.utils.processing_lock") as lock:
                    base.MessagesRepairPreprocessor()(ds)
                keys.append((ds._fingerprint, lock.call_args.args[0]))
        finally:
            shutil.rmtree(tmp)
        self.assertNotEqual(keys[0][0], keys[1][0])
        self.assertEqual(keys[0][1], keys[1][1])



if __name__ == "__main__":
    unittest.main()
