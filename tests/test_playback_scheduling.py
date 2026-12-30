"""CPU-only regressions for scheduling a dub under load."""
import os
import threading
import unittest
from unittest.mock import Mock, call, patch

from relay import background_gate as gate
from relay.movie_pipeline.pipeline import MoviePipeline, _Record
from relay.movie_pipeline.resident_demucs import ResidentDemucs
from relay.process import ProcessOwner
from relay.tv import TVService


class PlaybackScheduling(unittest.TestCase):
    @patch.object(gate, 'set_priority_class', return_value=True)
    def test_priority_tracks_first_and_last_range_viewer(self, change):
        tv = object.__new__(TVService)
        tv.sessions = {'local': {}}
        tv._youtube_priority_locked()
        change.assert_not_called()
        for key in ['a', 'b']:
            tv.sessions[key] = {'yt_range': True}
            tv._youtube_priority_locked()
        del tv.sessions['a']
        tv._youtube_priority_locked()
        self.assertEqual(change.call_count, 1)
        del tv.sessions['b']
        tv._youtube_priority_locked()
        self.assertEqual(change.call_args_list, [
            call(os.getpid(), gate.NORMAL_PRIORITY_CLASS, gate.BELOW_NORMAL_PRIORITY_CLASS),
            call(os.getpid(), gate.BELOW_NORMAL_PRIORITY_CLASS, gate.NORMAL_PRIORITY_CLASS)])
        change.reset_mock()
        change.return_value = False
        tv.sessions['a'] = {'yt_range': True}
        tv._youtube_priority_locked()
        tv.sessions.clear()
        tv._youtube_priority_locked()
        self.assertEqual(change.call_count, 1)

    @patch.object(gate, 'set_priority_class', return_value=True)
    def test_only_still_running_owned_slow_encode_is_promoted_once(self, change):
        owner = ProcessOwner()
        child = Mock(pid=81)
        child.poll.return_value = None
        owner.priority = 'below_normal'
        owner._resume_slow_encode(child, 40)
        owner.priority_grace = 2.5
        owner._resume_slow_encode(child, 2)
        child.poll.return_value = 0
        owner._resume_slow_encode(child, 3)
        change.assert_not_called()
        child.poll.return_value = None
        owner._resume_slow_encode(child, 3)
        owner._resume_slow_encode(child, 4)
        change.assert_called_once_with(81, gate.NORMAL_PRIORITY_CLASS, gate.BELOW_NORMAL_PRIORITY_CLASS)

    @patch('relay.movie_pipeline.resident_demucs.time.monotonic')
    def test_slow_render_settle_and_next_claim_do_not_restart_separator(self, now):
        pipeline = object.__new__(MoviePipeline)
        worker = pipeline.resident = object.__new__(ResidentDemucs)
        worker.child, worker.zombies, worker.lock = Mock(), [], threading.Lock()
        worker.last_used, worker.idle_seconds = 0., 150.
        worker._close_locked = Mock()
        r = _Record(None, ProcessOwner())
        pipeline.records = {1: r}
        r.state = 'rendering'
        now.return_value = 220.
        pipeline._check_separator_idle()
        r.pending_settle = ('finished',)
        now.return_value = 221.
        pipeline._check_separator_idle()
        pipeline.records.clear()
        pipeline._check_separator_idle()
        now.return_value = 222.
        pipeline.records[2] = _Record(None, ProcessOwner())
        pipeline._check_separator_idle()
        worker._close_locked.assert_not_called()
        self.assertEqual(worker.last_used, 222.)
        pipeline.records[2].owner.cancelled.set()
        now.return_value = 373.
        pipeline._check_separator_idle()
        worker._close_locked.assert_called_once_with('idle')
