import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from relay.youtube_progress import list_recent, save


FIRST = "aBcD_1234-x"
SECOND = "xYz_1234-AB"


class YouTubeProgressTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.state = Path(temp.name) / "state"

    def test_persistent_newest_first_distinct_videos_and_profiles(self):
        self.assertEqual(list_recent(self.state), [])
        self.assertTrue(save(self.state, FIRST, "Фильм", 131.75, 8400))
        save(self.state, SECOND, "Other", 11, 130)
        self.assertEqual([r["video_id"] for r in list_recent(str(self.state))], [SECOND, FIRST])
        self.assertEqual(list_recent(self.state.parent / "other"), [])
        save(self.state, FIRST, "", 35.5, 8400)
        self.assertEqual(list_recent(self.state), [
            dict(video_id=FIRST, title="Фильм", position=35.5, duration=8400),
            dict(video_id=SECOND, title="Other", position=11, duration=130)])

    def test_failed_start_and_zero_do_not_move_or_erase_existing_entry(self):
        save(self.state, FIRST, "Film", 131, 8400)
        save(self.state, SECOND, "Other", 100, 500)
        before = list_recent(self.state)
        for position, duration in [(0, 8400), (None, None), (-1, 8400), (20, 0), (True, 50),
                                   (float("nan"), 500), (100, float("inf")), ("bad", 10)]:
            self.assertFalse(save(self.state, FIRST, "Loading", position, duration))
        self.assertEqual(list_recent(self.state), before)

    def test_ended_removes_only_this_video_even_if_player_reset(self):
        save(self.state, FIRST, "Film", 100, 8400)
        save(self.state, SECOND, "Other", 100, 500)
        self.assertTrue(save(self.state, FIRST, "", 0, 0, ended=True))
        self.assertFalse(save(self.state, FIRST, "", 0, 0, ended=True))
        self.assertEqual([r["video_id"] for r in list_recent(self.state)], [SECOND])
        save(self.state, SECOND, "Other", 500, 500)
        self.assertEqual(list_recent(self.state), [])

    def test_invalid_ids_and_corrupt_data(self):
        for bad in (FIRST + "a", FIRST[:-1], "../bad.path", FIRST + "\n", None, 12345678901):
            self.assertFalse(save(self.state, bad, "Film", 10, 20))
        self.assertFalse(self.state.exists())
        save(self.state, FIRST, "Film", 10, 20)
        path = self.state / "youtube-progress.json"
        row = list_recent(self.state)[0]
        path.write_text(json.dumps([None, {}, dict(row, video_id="../bad.path"),
                                    dict(row, position=-1), row, row]), encoding="utf-8")
        self.assertEqual(list_recent(self.state), [row])
        path.write_bytes(b"[{")
        self.assertEqual(list_recent(self.state), [])
        self.assertTrue(save(self.state, FIRST, "Film", 10, 20))
        self.assertEqual(list_recent(self.state), [row])

    def test_failed_replace_preserves_previous_file(self):
        save(self.state, FIRST, "Film", 100, 8400)
        before = list_recent(self.state)
        with patch("relay.media.os.replace", side_effect=OSError("simulated write failure")):
            with self.assertRaises(OSError):
                save(self.state, FIRST, "Film", 150, 8400)
        self.assertEqual(list_recent(self.state), before)

    def test_concurrent_callbacks_keep_all_videos(self):
        ids = [f"v{i:010}" for i in range(12)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda key: save(self.state, key, key, 100, 200), ids))
        self.assertTrue(all(results))
        self.assertCountEqual([r["video_id"] for r in list_recent(self.state)], ids)

    def test_resume_after_service_restart(self):
        from relay.tv import TVService

        class Config(dict):
            state = self.state
        config = Config(youtube=dict(enabled=True))
        service = object.__new__(TVService)
        service.config = config
        video = dict(id=FIRST, dub_default=True)
        value = dict(youtube=video, title="Film", duration=5000, position=2040.9, state="paused")
        service._save_youtube_progress(value)
        value.update(position=30, state="buffering")
        service._save_youtube_progress(value)
        second = object.__new__(TVService)
        second.config = config
        second._open_youtube_once = lambda *a: dict(youtube=video, duration=5000)
        self.assertEqual(second.open_youtube("device", FIRST, wait=0)["youtube_resume"], 2040.9)
        self.assertNotIn("youtube_resume", second.open_youtube("device", SECOND, wait=0))
        second._open_youtube_once = lambda *a: dict(youtube=video, live=True, duration=5000)
        self.assertNotIn("youtube_resume", second.open_youtube("device", FIRST, wait=0))
        value.update(position=5000, state="ended")
        second._save_youtube_progress(value)
        self.assertFalse(second.youtube_recent())
