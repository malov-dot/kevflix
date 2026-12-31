import unittest
from unittest.mock import Mock, patch
import numpy as np

from relay import opening


class MusicalIntro(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000 * 30, 2), np.float32)
        self.events = dict(Music=.68, Speech=.025)
        self.classify = Mock(return_value=[self.events] * 5)

    def test_both_channels_and_the_isolated_voice_must_be_quiet(self):
        def test(a,b,c,d):
            peaks = iter([a,b,c,d])
            return opening.isolated_quiet(self.audio,self.audio,48000,0,25,
                lambda samples: np.full(len(samples)//512,next(peaks)))
        self.assertTrue(test(.01,.04,.15,.03))
        self.assertFalse(test(.21,.04,.04,.03))
        self.assertFalse(test(.02,.3,.04,.03))
        self.assertFalse(test(.01,.01,.2,.04))
        self.assertFalse(test(.01,.01,.01,float('nan')))
        self.assertFalse(opening.isolated_quiet(self.audio,self.audio,48000,0,30,Mock()))

    def test_check_sequential_windows_for_this_revision_only(self):
        spec = dict(revision=4,source_fingerprint='sound-d')
        value = dict(yt_range=True,dub=True,position=0,job_id='isolated-d',job_revision=4,segment_seconds=5)
        def note(start, captions=None):
            window=dict(chunk=dict(start=start,end=start+30),audio_stream=dict(kevflix_youtube_id='example'),
                        spec=spec,origin=start)
            opening.note_isolated(Mock(),'isolated-d',window,self.audio,48000,
                                  dict(raw_vocals=dict(wav='sample')),captions)
        query = lambda: opening.music_pieces(value,dict(payload=spec))
        with patch('soundfile.read',return_value=(self.audio,48000)), \
             patch('faster_whisper.vad.get_vad_model'),patch.object(opening,'isolated_quiet',return_value=True):
            with patch.object(opening,'isolated_quiet',side_effect=AssertionError('detector offline')):
                note(0)
            note(30)
            self.assertEqual(query(),0)
            note(0)
            note(30,[dict(text='Someone talks')])
            self.assertEqual(query(),0)
            note(30)
            self.assertEqual(query(),12)
            value['seek_latch'] = True
            self.assertEqual(query(),0)
            value.update(seek_latch=False,job_revision=5)
            self.assertEqual(query(),0)

    def scan(self, **changes):
        args = dict(original=self.audio, vocals=self.audio, rate=48000,
                    segments=[dict(start=27.4)], captions=[],
                    classify=self.classify, detect=lambda x: np.zeros(len(x)//512))
        args.update(changes)
        return opening.instrumental_prefix(**args)

    def test_stops_before_speech_and_cuts_at_caption(self):
        self.assertEqual(self.scan(), 25)
        self.assertEqual(self.classify.call_args.args[1][-1], [20, 25])
        self.assertEqual(self.scan(captions=[dict(start=15.4)]), 10)
        self.assertEqual(self.scan(segments=[]), 0)
        self.assertEqual(self.scan(segments=[dict(start=8)]), 0)
        self.assertEqual(self.scan(original=self.audio[:, :1]), 0)

    def test_both_isolated_channels_and_mix_veto_speech(self):
        for channel in range(4):
            def detect(x):
                scores = np.zeros(len(x)//512)
                if detect.calls == channel:
                    scores[490] = .065 if channel < 2 else .9
                detect.calls += 1
                return scores
            detect.calls = 0
            self.assertEqual(self.scan(detect=detect), 15)
        self.assertEqual(self.scan(detect=lambda x: np.array([np.nan])), 0)

    def test_unknown_or_weak_music_blocks(self):
        self.assertEqual(self.scan(classify=Mock(side_effect=TimeoutError())), 0)
        for row in [None, {}, dict(Music=.7), dict(Speech=.1, Music=.8),
                    dict(Speech=.01, Music=.2)]:
            self.assertEqual(self.scan(classify=lambda *a: [self.events, row]), 0)
        self.assertEqual(self.scan(classify=lambda *a: [self.events] * 2 + [None]), 10)

    def test_job_source_revision_and_seek_binding(self):
        value = dict(yt_range=True, dub=True, job_id='test-a', job_revision=3,
                     position=0, segment_seconds=5)
        job = dict(payload=dict(revision=3, source_fingerprint='source-a'))
        with patch.object(opening, 'monotonic', return_value=100):
            opening.record_music('test-a', 3, 'source-a', 25)
            self.assertEqual(opening.music_pieces(value, job), 5)
            for change in (dict(job_id='other'), dict(position=5), dict(job_revision=4),
                           dict(seek_latch={'epoch':2}), dict(dub=False), dict(yt_range=False)):
                self.assertEqual(opening.music_pieces(dict(value, **change), job), 0)
            other = dict(payload=dict(revision=3, source_fingerprint='source-b'))
            self.assertEqual(opening.music_pieces(value, other), 0)
        with patch.object(opening, 'monotonic', return_value=221):
            self.assertEqual(opening.music_pieces(value, job), 0)

    def test_analysis_failure_leaves_normal_playback_and_respects_cancellation(self):
        owner = Mock()
        opening.record_music('job-b', 2, 'x', 25)
        args = (owner, 'job-b', 2, dict(source_fingerprint='x'), self.audio,
                self.audio, 48000, [dict(start=26.)], [], self.classify)
        with patch.object(opening, 'instrumental_prefix', side_effect=OSError('busy scratch')):
            self.assertEqual(opening.check_music(*args), 0)
            self.assertNotIn(('job-b', 2, 'x'), opening._music)
            owner.check.assert_called_once()
            owner.check.side_effect = InterruptedError()
            with self.assertRaises(InterruptedError):
                opening.check_music(*args)

    def test_tv_tick_credits_only_the_verified_prefix(self):
        from relay import tv
        service = Mock()
        service.store.job.return_value = dict(state='working',payload=dict(revision=2, source_fingerprint='sound'))
        state = dict(snapshot=None, quiet_windows=0)
        service._ahead_state.return_value = state
        value = dict(yt_range=True, dub=True, job_id='job-c', job_revision=2,
                     position=0, start_index=0, segment_seconds=5, plex_window_seconds=30,
                     generation=1, duration=90, segments={}, audio_index=1)
        class TestConfig(dict):
            cache = '.'
        service.config = TestConfig(lookahead_segments=0)
        opening.record_music('job-c', 2, 'sound', 25)
        with patch.object(tv._producer, 'produce'), patch.object(tv._producer, 'chunk_states', return_value=({}, [])), \
                patch.object(tv._producer, 'mux_production_limit', return_value=0):
            tv.TVService._ahead_tick(service, 'id', value)
        self.assertEqual(state['quiet_windows'], 5)
