"""Offline replay of FFmpeg byte requests. No server, encoder or media access."""
import io
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from relay.youtube_stream import RangeProxy, RangeSession


class StartupRanges(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.tracks = {"audio": bytes(range(256)) * 8192, "video": b"v" * (2 << 20)}

        def open_track(source):
            name = source["kind"]
            data = self.tracks[name]

            def read(first, last):
                self.calls.append((name, first, last))
                for i in range(first, last + 1, 65536):
                    yield data[i:min(i + 65536, last + 1)]

            return Mock(track=data, range=read)

        self.proxy = RangeProxy(upstream=open_track, chunk=512 << 10, reuse=True)
        for name, data in self.tracks.items():
            self.proxy.add(name, "fixture", length=len(data))
        self.addCleanup(self.proxy.stop)

    def request(self, first, last, name="audio"):
        body = io.BytesIO()
        handler = Mock(path="/%s/%s" % (self.proxy.token, name), wfile=body,
                       headers={"Range": "bytes=%d-%d" % (first, last)})
        self.proxy._serve(handler, True)
        self.assertEqual(body.getvalue(), self.tracks[name][first:last+1])

    def test_range_session_uses_memory_only_until_close(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(RangeProxy, "start"):
            session = RangeSession(folder, [{"kind": "muxed", "url": "fixture"}], {})
            try:
                self.assertIsNotNone(session.proxy._buffer)
                self.assertEqual(session.path.stat().st_size, 32)
            finally:
                session.close()
            self.assertFalse(session.path.exists())

    def test_opening_overlap_header_and_unaligned_seek(self):
        # 512 KiB opening check, longer dub read, repeated probe and a seek.
        self.request(0, 524287)
        self.request(0, 620000)
        self.request(0, 65535)
        self.request(455013, 653332)
        self.assertEqual(self.calls, [("audio", 0, 524287), ("audio", 524288, 620000),
                                      ("audio", 620001, 653332)])
        self.assertEqual(self.proxy.bytes_served, 524288 + 620001 + 65536 + 198320)

    def test_track_and_url_refresh_are_isolated(self):
        self.request(0, 99)
        self.request(0, 99, "video")
        self.tracks["audio"] = b"r" * len(self.tracks["audio"])
        self.request(0, 99)
        self.assertEqual([c[0] for c in self.calls], ["audio", "video", "audio"])

    def test_shared_opening_read(self):
        began, waiting = threading.Event(), threading.Event()
        pool = self.proxy._buffer
        original_wait = pool.changed.wait

        def observe_wait(timeout):
            waiting.set()
            return original_wait(timeout)

        def overlap(first, last):
            self.calls.append((first, last))
            began.set()
            self.assertTrue(waiting.wait(2))
            yield self.tracks["audio"][first:last+1]

        self.proxy._upstream = lambda source: Mock(track=source, range=overlap)
        with patch.object(pool.changed, "wait", observe_wait), ThreadPoolExecutor(2) as workers:
            first = workers.submit(self.request, 0, 999)
            self.assertTrue(began.wait(2))
            workers.submit(self.request, 50, 399).result(3)
            first.result(3)
        self.assertEqual(self.calls, [(0, 999)])
        self.assertFalse(pool.reading)

    def test_stall_retries_unsent_and_keeps_good_prefix(self):
        def read(first, last):
            self.calls.append((first, last))
            if first == 0:
                yield self.tracks["audio"][:4]
                raise TimeoutError("stalled")
            yield self.tracks["audio"][first:last+1]

        self.proxy._upstream = lambda source: Mock(track=source, range=read)
        self.request(0, 11)
        self.request(1, 9)
        self.assertEqual(self.calls, [(0, 11), (4, 11)])
        self.assertFalse(self.proxy._buffer.reading)

    def test_lru_and_stop(self):
        pool = self.proxy._buffer
        pool.LIMIT = 2
        for first in (0, 10, 0, 20, 10):
            self.request(first, first + 9)
        self.assertEqual([c[1] for c in self.calls], [0, 10, 20, 10])
        self.assertEqual(len(pool.pieces), 2)
        self.proxy.stop()
        self.assertFalse(pool.pieces)
        self.assertFalse(self.proxy._active)
