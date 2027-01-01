# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from types import SimpleNamespace

from swift.callbacks.perf_log import PerfMetricsLogCallback


class TestPerfMetricsLogCallback(unittest.TestCase):

    def _make_callback(self, max_tflops=100., elapsed=2.):
        cb = PerfMetricsLogCallback(None, None)
        cb.max_tflops = max_tflops
        cb.elapsed = elapsed
        return cb

    def test_on_log_writes_mfu(self):
        logs = {}
        state = SimpleNamespace(total_flos=1e14)
        self._make_callback().on_log(None, state, None, logs=logs)
        self.assertEqual(logs['MFU'], 0.5)

    def test_on_log_handles_none_logs(self):
        state = SimpleNamespace(total_flos=1e14)
        self._make_callback().on_log(None, state, None, logs=None)

    def test_on_log_skips_zero_elapsed_or_missing_tflops(self):
        state = SimpleNamespace(total_flos=1e14)
        for max_tflops, elapsed in ((100., 0.), (None, 2.)):
            with self.subTest(max_tflops=max_tflops, elapsed=elapsed):
                logs = {}
                self._make_callback(max_tflops, elapsed).on_log(None, state, None, logs=logs)
                self.assertEqual(logs, {})


if __name__ == '__main__':
    unittest.main()
