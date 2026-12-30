import asyncio
import base64
from io import BytesIO
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch

from relay.youtube_host import YouTubeHost, key_events
from relay.youtube_video import VideoSession, HEADER


class MenuTests(unittest.TestCase):
    def test_auto_keeps_single_changes_and_respects_smaller_sizes(self):
        host = YouTubeHost()
        self.assertTrue(host._opened()["menu_socket"])
        self.assertEqual(host.capture(), (1920, 1080, 85, 1))
        host.settings.update(stream_width=960, stream_height=540)
        self.assertEqual(host.capture()[:2], (960, 540))
        for mode in ("jpeg", "video"):
            host.settings["screen_transport"] = mode
            self.assertFalse(host._opened()["menu_socket"])
        host.video_enter()
        self.assertEqual(host.capture()[:2], (1920, 1080))
        host.video_leave()

    def test_fast_tv_gets_original_even_while_navigating(self):
        async def run():
            host = YouTubeHost()
            host.state, host._cdp = "running", Mock(send=AsyncMock())
            await host._send_keys("right", key_events("right"), "press")
            host._on_event("Page.screencastFrame", {"data": base64.b64encode(b"original")})
            with patch("relay.youtube_host._menu_preview") as resize:
                self.assertEqual(host.pull_frame(0, 0, 34), (1, b"original"))
                resize.assert_not_called()
            host._menu_timer.cancel()
            host._settle_menu()
            self.assertIsNone(host.pull_frame(1, 0))
        asyncio.run(run())

    def test_slow_tv_gets_latest_original_without_new_chrome_frame_or_recast(self):
        from PIL import Image

        async def run():
            host = YouTubeHost()
            host.state, host._cdp, host._loop = "running", Mock(send=AsyncMock()), asyncio.get_running_loop()
            await host._screencast(True)
            self.assertEqual(host._cast, (1920, 1080, 85, 1))
            host._on_event("Page.screencastFrame", {"data": base64.b64encode(b"initial")})
            self.assertEqual(host.pull_frame(0, 0), (1, b"initial"))
            await host._send_keys("right", key_events("right"), "press")
            old_timer = host._menu_timer
            await host._send_keys("right", key_events("right"), "press")
            self.assertTrue(old_timer.cancelled())
            for n, color in enumerate(("red", "blue"), 2):
                data = BytesIO()
                Image.new("RGB", (1920, 1080), color).save(data, "JPEG")
                original = data.getvalue()
                host._on_event("Page.screencastFrame", {"data": base64.b64encode(original)})
                counter, preview = host.pull_frame(n - 1, 0, 180 if n == 2 else 35)
                self.assertEqual(counter, n)
                with Image.open(BytesIO(preview)) as picture:
                    self.assertEqual(picture.size, (1280, 720))
                self.assertEqual(host.latest(), (n, original))
            self.assertEqual(await asyncio.to_thread(host.pull_frame, 3, 1.5, 35), (4, original))
            self.assertIsNone(host.pull_frame(4, 0, 500))
            self.assertEqual(host._governor.average, 35)
            host._on_event("Page.screencastFrame", {"data": base64.b64encode(b"animation")})
            self.assertEqual(host.pull_frame(4, 0), (5, b"animation"))
            await asyncio.sleep(0)
            self.assertEqual([call.args[0] for call in host._cdp.send.await_args_list if "Screencast" in call.args[0]],
                             ["Page.startScreencast"])
        asyncio.run(run())

    def test_explicit_jpeg_retains_governed_capture(self):
        host = YouTubeHost({"screen_transport": "jpeg"})
        self.assertEqual(host.capture(), (1920, 1080, 70, 1))
        host._governor.observe(180, 0)
        self.assertEqual(host.capture(), (1440, 810, 62, 1))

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
