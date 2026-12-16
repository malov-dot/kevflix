import base64
import threading
import unittest

from relay.youtube_host import YouTubeHost
from relay.youtube_video import VideoSession, HEADER


class MenuTests(unittest.TestCase):
    def test_auto_keeps_single_changes_and_respects_smaller_sizes(self):
        host = YouTubeHost()
        self.assertTrue(host._opened()["menu_socket"])
        self.assertEqual(host.capture(), (1280, 720, 70, 1))
        host.settings.update(stream_width=960, stream_height=540)
        self.assertEqual(host.capture()[:2], (960, 540))
        for mode in ("jpeg", "video"):
            host.settings["screen_transport"] = mode
            self.assertFalse(host._opened()["menu_socket"])
        host.video_enter()
        self.assertEqual(host.capture()[:2], (1920, 1080))
        host.video_leave()

    def test_waits_for_matching_draw_then_sends_latest_without_encoder(self):
        host = YouTubeHost()
        host.state = "running"
        frames = []
        received = threading.Event()

        def send(data):
            self.assertEqual(data[0], 0x82)
            frames.append((HEADER.unpack_from(data, 2)[3], data[2 + HEADER.size:]))
            received.set()

        session = VideoSession(host, send, "jpeg", host.settings, "unused")
        thread = threading.Thread(target=session._pump, daemon=True)
        thread.start()
        try:
            def picture(data):
                host._on_event("Page.screencastFrame", {"data": base64.b64encode(data)})

            picture(b"first")
            self.assertTrue(received.wait(1))
            received.clear()
            picture(b"stale")
            picture(b"latest")
            session._message({"t": "shown", "n": 0})
            self.assertFalse(received.wait(0.12))
            session._message({"t": "shown", "n": 1})
            self.assertTrue(received.wait(1))
            self.assertEqual(frames, [(1, b"first"), (2, b"latest")])
            self.assertIsNone(session.encoder)
        finally:
            session._stop.set()
            session._displayed.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())
