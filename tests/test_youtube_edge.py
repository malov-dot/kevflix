"""Exercise the heartbeat written by older TV bundles at an EVENT playlist edge."""
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from relay.tv import TVService
from relay.youtube_progress import list_recent


class PlaylistEdge(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.s = object.__new__(TVService)
        self.s.config = SimpleNamespace(state=Path(folder.name))
        self.s.lock = threading.RLock()
        self.s.store = Mock()
        self.s.wake = threading.Event()
        self.s._note_playback_evidence = Mock()
        self.value = dict(youtube=dict(id='abcDEF12345'), duration=5000., position=2103.7,
                          source='test', title='Test', audio_index=0, generation=2, epoch=1,
                          job_id='job', dub=True, sync_progress=False, watch=False, watch_mode='',
                          state='playing', paused_intent=False)
        self.s.session = self.s.status = lambda *_: self.value
        self.s._save_youtube_progress(self.value)

    def heartbeat(self, position, state='ended'):
        value = self.s.heartbeat('session', 'device', position, state, 2)
        self.assertEqual(self.s.store.put_record.call_args.args[-1]['state'], value['state'])
        return value['state']

    def test_temporary_end_preserves_resume_and_genuine_end_removes_it(self):
        self.assertEqual(self.heartbeat(2130.1), 'buffering')
        self.assertEqual(list_recent(self.s.config.state)[0]['position'], 2103.7)
        self.assertEqual(self.heartbeat(2131.5, 'playing'), 'playing')
        self.assertEqual(self.heartbeat(4999.95), 'ended')
        self.assertEqual(list_recent(self.s.config.state), [])

    def test_final_segment_published(self):
        self.value.update(segments={999:True},start_index=999,segment_seconds=5)
        self.assertEqual(self.heartbeat(4998), 'ended')

    def test_pause_and_other_sources_are_preserved(self):
        self.value['paused_intent'] = True
        self.assertEqual(self.heartbeat(2130.1), 'paused')
        self.assertEqual(list_recent(self.s.config.state)[0]['position'], 2130.1)
        self.value['live'] = True
        self.assertEqual(self.heartbeat(2130.1), 'ended')
        self.value.update(live=False, youtube=None)
        self.assertEqual(self.heartbeat(2130.1), 'ended')
