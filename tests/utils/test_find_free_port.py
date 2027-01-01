# Copyright (c) ModelScope Contributors. All rights reserved.
import socket
import unittest

from swift.utils import find_free_port


def _bind(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('', port))
    sock.listen(1)
    return sock


class TestFindFreePort(unittest.TestCase):

    def test_returns_free_port_when_available(self):
        port = find_free_port()
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)
        with _bind(port):
            pass

    def test_skips_occupied_ports(self):
        start_port = find_free_port()
        with _bind(start_port), _bind(start_port + 1):
            port = find_free_port(start_port, retry=4)
        self.assertEqual(port, start_port + 2)

    def test_raises_when_all_ports_occupied(self):
        start_port = find_free_port()
        sockets = [_bind(start_port + i) for i in range(3)]
        try:
            with self.assertRaises(RuntimeError):
                find_free_port(start_port, retry=3)
        finally:
            for sock in sockets:
                sock.close()


if __name__ == '__main__':
    unittest.main()
