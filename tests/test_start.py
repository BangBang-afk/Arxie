"""Tests for the one-command launcher. No server, no browser, no network."""
import errno
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import server  # noqa: E402
import start  # noqa: E402


class FakeServer:
    def __init__(self, port):
        self.server_port = port
        self.closed = False

    def serve_forever(self):
        pass

    def server_close(self):
        self.closed = True


class StartArgsTest(unittest.TestCase):
    def test_defaults_are_live_and_use_the_standard_port(self):
        args = start.parse_args([])
        self.assertFalse(args.offline)
        self.assertTrue(args.no_open is False)
        self.assertIsNone(args.port)  # None means "fall back if busy"

    def test_offline_and_port_flags(self):
        args = start.parse_args(["--offline", "--port", "9000", "--no-open"])
        self.assertTrue(args.offline)
        self.assertTrue(args.no_open)
        self.assertEqual(args.port, 9000)


class StartUrlTest(unittest.TestCase):
    def test_a_wildcard_bind_is_opened_through_loopback(self):
        self.assertEqual(start.browser_url("0.0.0.0", 8765), "http://127.0.0.1:8765")
        self.assertEqual(start.browser_url("::", 9000), "http://127.0.0.1:9000")
        self.assertEqual(start.browser_url("192.168.1.5", 8765), "http://192.168.1.5:8765")


class StartFallbackTest(unittest.TestCase):
    def test_busy_default_port_moves_to_the_next_free_one(self):
        seen = []

        def fake_make_server(host, port):
            seen.append(port)
            if len(seen) < 3:
                raise OSError(errno.EADDRINUSE, "in use")
            return FakeServer(port)

        with mock.patch.object(server, "make_server", fake_make_server), \
                mock.patch.dict(os.environ, {"RC_PORT": "8765"}), \
                mock.patch("builtins.print"):
            rc = start.main(["--no-open"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [8765, 8766, 8767])

    def test_explicit_port_fails_instead_of_silently_moving(self):
        def always_busy(host, port):
            raise OSError(errno.EADDRINUSE, "in use")

        with mock.patch.object(server, "make_server", always_busy), \
                mock.patch("builtins.print"):
            rc = start.main(["--port", "9000", "--no-open"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
