"""Local watch history. No relay process, paired TV or external video needed."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay import youtube_progress as progress
from relay.server import Handler
from relay.tv import TVService


FIRST = "aBcD_1234-x"
SECOND = "xYz_1234-AB"


class Config(dict):
    pass


class YouTubeHistory(unittest.TestCase):
    def test_forget_removes_one_video_and_its_bookmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress.save(tmp, FIRST, 'one', 10, 60)
            progress.save(tmp, SECOND, 'two', 60, 60, ended=True)
            self.assertTrue(progress.remove(tmp, FIRST))
            self.assertFalse(progress.remove(tmp, FIRST))
            self.assertEqual([], progress.list_recent(tmp))
            self.assertEqual([SECOND], [r['video_id'] for r in progress.list_history(tmp)])
            with self.assertRaises(ValueError):
                progress.remove(tmp, '../')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.tv = object.__new__(TVService)
        self.tv.config = Config(youtube=dict(enabled=True), tv=dict(enabled=True), setup_only=False)
        self.tv.config.state = self.directory

    def test_existing_rows_are_read_without_rewrite_then_completed_and_replayed(self):
        path = self.directory / "youtube-progress.json"
        legacy = dict(video_id=FIRST, title="Фильм", position=31.5, duration=180)
        text = json.dumps([legacy])
        path.write_text(text, encoding="utf-8")
        self.assertEqual(self.tv.youtube_history(), [dict(legacy, ended=False)])
        self.assertEqual(path.read_text(encoding="utf-8"), text)
        progress.save(self.directory, SECOND, "Another", 10, 130)
        progress.save(self.directory, FIRST, "", 0, 0, ended=True)
        self.assertEqual(self.tv.youtube_history(), [
            dict(legacy, position=0, ended=True),
            dict(video_id=SECOND, title="Another", position=10, duration=130, ended=False)])
        self.assertEqual(self.tv.youtube_recent(), [
            dict(video_id=SECOND, title="Another", position=10, duration=130)])
        self.tv._open_youtube_once = lambda *_: dict(youtube=dict(id=FIRST), duration=180)
        self.assertNotIn("youtube_resume", self.tv.open_youtube("tv", FIRST, wait=0))
        progress.save(self.directory, FIRST, "", 7, 180)
        self.assertEqual(self.tv.open_youtube("tv", FIRST, wait=0)["youtube_resume"], 7)
        self.assertEqual(self.tv.youtube_history()[0], dict(legacy, position=7, ended=False))
        self.assertEqual(len(self.tv.youtube_history()), 2)
        self.assertFalse(progress.list_history(self.directory / "different-profile"))

    def test_history_and_resume_depth_are_independent(self):
        ids = [f"v{i:010}" for i in range(141)]
        for key in ids[:41]:
            progress.save(self.directory, key, key, 5, 60)
        self.tv._open_youtube_once = lambda *_: dict(youtube=dict(id=ids[0]), duration=60)
        self.assertEqual(self.tv.open_youtube("tv", ids[0], wait=0)["youtube_resume"], 5)
        for key in ids[41:]:
            progress.save(self.directory, key, key, 60, 60, ended=True)
        self.assertEqual([r["video_id"] for r in self.tv.youtube_history()], ids[41:][::-1])
        self.assertEqual([r["video_id"] for r in self.tv.youtube_recent()], ids[1:41][::-1])

    def test_authentication_and_handoff_settings(self):
        progress.save(self.directory, FIRST, "Film", 60, 60, ended=True)
        handler = object.__new__(Handler)
        handler.path = "/tv-api/youtube/history"
        handler.server = SimpleNamespace(app=SimpleNamespace(config=self.tv.config, tv=self.tv))
        self.tv.device = lambda token: "device" if token == "paired" else None
        handler.headers = {}
        handler.json_response = Mock()
        with patch.object(self.tv, "youtube_history") as read:
            handler.do_GET()
            read.assert_not_called()
            self.assertIn("Pair this TV", handler.json_response.call_args.args[0]["error"])
        handler.headers["Authorization"] = "Bearer paired"
        handler.do_GET()
        self.assertEqual(handler.json_response.call_args.args[0], self.tv.youtube_history())
        self.tv.config["youtube"]["handoff"] = False
        handler.do_GET()
        self.assertEqual(handler.json_response.call_args.args[0], [])

    def _session(self):
        self.tv.lock = threading.RLock()
        self.tv.store = Mock()
        self.tv.wake = threading.Event()
        self.tv._note_playback_evidence = self.tv._settle_joins = self.tv._cancel_encodes = Mock()
        self.tv.active_session = None
        self.tv._encoder_choice = {}
        value = dict(youtube=dict(id=FIRST), duration=100., position=0., device_id="tv",
                     source="test", title="Film", audio_index=0, generation=2, epoch=1,
                     job_id=None, dub=False, sync_progress=False, watch=False, watch_mode="",
                     state="buffering", paused_intent=False)
        self.tv.sessions = {"id": value}
        self.tv.status = lambda *_: value
        return value

    def test_partial_end_and_abrupt_stop_flush_latest_valid_sample(self):
        self._session()
        with patch("relay.tv.time.monotonic", return_value=100):
            self.tv.heartbeat("id", "tv", 0, "playing", 2)
            self.assertEqual(self.tv.youtube_history(), [])
            self.tv.heartbeat("id", "tv", 42, "playing", 2)
            self.tv.heartbeat("id", "tv", 44, "playing", 2)
            self.tv.heartbeat("id", "tv", 100, "paused", 2)
            self.tv.heartbeat("id", "tv", 100, "ended", 1)
            self.tv.heartbeat("id", "tv", 98, "ended", 2)
            self.assertEqual(self.tv.youtube_history()[0]["position"], 42)
            self.tv.stop("id")
        self.assertEqual(self.tv.youtube_recent()[0]["position"], 44)

    def test_live_and_failed_start_leave_history_untouched(self):
        progress.save(self.directory, FIRST, "Film", 30, 100)
        before = self.tv.youtube_history()
        self._session()
        with patch.object(progress, "atomic_json") as write:
            self.tv.heartbeat("id", "tv", 0, "paused", 2)
            self.tv.heartbeat("id", "tv", 10, "buffering", 2)
            self.tv.stop("id")
            value = self._session()
            value["live"] = True
            self.tv.heartbeat("id", "tv", 50, "playing", 2)
            self.tv.heartbeat("id", "tv", 100, "ended", 2)
            write.assert_not_called()
        self.assertEqual(self.tv.youtube_history(), before)

    def test_repeat_pause_does_not_displace_another_tv(self):
        self._session()
        self.tv.heartbeat("id", "tv", 40, "paused", 2)
        progress.save(self.directory, SECOND, "Another", 13, 100)
        with patch.object(progress, "atomic_json") as write:
            self.tv.heartbeat("id", "tv", 40, "paused", 2)
            self.tv.stop("id")
            write.assert_not_called()
        self.assertEqual(self.tv.youtube_history()[0]["video_id"], SECOND)

    def test_back_and_completion_write_once_each_even_with_duplicate_heartbeats(self):
        self._session()
        with patch.object(progress, "atomic_json", wraps=progress.atomic_json) as write:
            self.tv.heartbeat("id", "tv", 40, "paused", 2)
            self.tv.heartbeat("id", "tv", 40, "paused", 2)
            self.tv.control("id", "tv", "stop")
            self.assertEqual(write.call_count, 1)
            self.assertEqual(self.tv.youtube_history()[0]["position"], 40)
            self._session()
            self.tv.heartbeat("id", "tv", 99.95, "ended", 2)
            self.tv.heartbeat("id", "tv", 100, "ended", 2)
            self.tv.control("id", "tv", "stop")
            self.assertEqual(write.call_count, 2)
        self.assertEqual(self.tv.youtube_recent(), [])
        self.assertTrue(self.tv.youtube_history()[0]["ended"])


class NativeHistory(unittest.TestCase):
    def test_history_destinations_and_back(self):
        from relay.youtube_host import YouTubeHost, history_route
        base = "https://www.youtube.com/tv#/"
        for path in ("history", "library/history", "browse?c=FEhistory", "feed/history"):
            self.assertTrue(history_route(base+path))
        for path in ("search?q=history", "watch?v=abcDEF12345", "library", "browse?c=FEsubscriptions"):
            self.assertFalse(history_route(base+path))
        self.assertFalse(history_route("https://example.org/tv#/history"))
        now = [100]
        host = YouTubeHost(clock=lambda:now[0])
        host._history_selected()
        host._navigated(base+"history")
        self.assertEqual(host.status()["history_visit"], {"seq":1})
        host._navigated(base+"history?focus=1")
        self.assertEqual(host.status()["history_visit"], {"seq":1})
        host._navigated(base+"library")
        self.assertIsNone(host.status()["history_visit"])
        host._navigated(base+"feed/history")
        self.assertEqual(host.status()["history_visit"], {"seq":2})
        now[0] += 5
        self.assertIsNone(host.status()["history_visit"])
        self.assertIsNone(host.status()["play"])
