import signal
import unittest

from swift.utils.utils import retry_decorator


class TestRetryDecoratorNonpositive(unittest.TestCase):

    @staticmethod
    def _alarm_timeout(signum, frame):
        raise TimeoutError('retry_decorator did not stop retrying')

    def test_nonpositive_retry_does_not_loop_forever(self):
        calls = []

        @retry_decorator(retry=0)
        def always_fails():
            calls.append(1)
            raise RuntimeError('boom')

        old_handler = signal.signal(signal.SIGALRM, self._alarm_timeout)
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        try:
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                always_fails()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        self.assertEqual(len(calls), 1)

    def test_positive_retry_keeps_attempt_count(self):
        calls = []

        @retry_decorator(retry=3)
        def always_fails():
            calls.append(1)
            raise RuntimeError('boom')

        with self.assertRaises(RuntimeError):
            always_fails()
        self.assertEqual(len(calls), 3)

    def test_succeeds_on_retry(self):
        calls = []

        @retry_decorator(retry=3)
        def fails_once():
            calls.append(1)
            if len(calls) < 2:
                raise ValueError('transient')
            return 'ok'

        self.assertEqual(fails_once(), 'ok')
        self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
