import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from relay import actor_pipeline as actor, playback_lead, recognition_review as review
from relay.process import Cancelled

SPOKEN = dict(voiced_s=.8, tone_share=.2, tone_run_s=.1, jumps=2)


def bursts(starts, seconds=1.5, total=8):
    audio = np.zeros((48000*total, 2), dtype=np.float32)
    for start in starts:
        t = np.arange(round(48000*seconds))/48000
        audio[round(48000*start):round(48000*start)+len(t)] = (.1*np.sin(2*np.pi*150*t))[:, None]
    return audio


class Recognizer:
    """Answers with two words inside every sound of the file it is given."""
    def __init__(self, *readings, probability=.9):
        self.readings, self.probability = readings or ('мы рядом',), probability
        self.calls, self.audio_events = 0, Mock()

    def speech(self, path, language, *, vad):
        samples, rate = sf.read(str(path))
        hits = np.flatnonzero(np.abs(samples) > .01)
        text = self.readings[min(self.calls, len(self.readings)-1)].split()
        self.calls += 1
        self.seconds = len(samples)/rate
        rows = []
        for group in np.split(hits, np.flatnonzero(np.diff(hits) > rate//2)+1):
            at = group[0]/rate
            words = [dict(text=' '+w, start=at+a, end=at+b, probability=self.probability)
                     for w, a, b in zip(text, (.1, .45), (.4, 1.1))]
            rows.append(dict(start=words[0]['start'], end=words[-1]['end'], text=' '.join(text), words=words))
        return rows, dict(language=language, probability=1.)


class GapRecovery(unittest.TestCase):
    def recover(self, client, audio=None, lines=(), hold=lambda: None, available=lambda: False, turns=(), tone=SPOKEN):
        audio = bursts([2]) if audio is None else audio
        run = lambda: review.recover_unheard(list(lines), audio, audio, 48000, 20., 20., 20.+len(audio)/48000,
                                             'unused.wav', Mock(side_effect=AssertionError), folder, client, available,
                                             hold=hold, turns=turns)
        with tempfile.TemporaryDirectory() as folder:
            if tone is None:
                return run()
            with patch('relay.nonverbal.audio_features', return_value=tone):
                return run()

    def refused(self, result, client=None, **options):
        rows, checks = self.recover(client or Recognizer(), **options)
        self.assertEqual(rows, list(options.get('lines', ())))
        self.assertEqual(checks[0]['result'], result)
        self.assertEqual(checks[-1]['adopted'], 0)
        return checks

    def test_cold_opening_is_read_without_lead_or_classifier(self):
        client = Recognizer()
        rows, checks = self.recover(client)
        self.assertEqual([r['text'] for r in rows], ['мы рядом'])
        self.assertAlmostEqual(rows[0]['start'], 2.1, delta=.02)
        self.assertEqual((checks[0]['result'], checks[0]['passes']), ('agreed', ['vocals', 'original']))
        self.assertEqual(client.calls, 2)
        client.audio_events.assert_not_called()
        coverage = checks[-1]
        self.assertEqual([coverage[k] for k in ('candidates', 'vocals_checked', 'original_checked', 'adopted', 'skipped')],
                         [1, 1, 1, 1, {}])

    def test_many_gaps_share_few_calls(self):
        client = Recognizer()
        starts = [1+4.5*i for i in range(8)]
        rows, checks = self.recover(client, bursts(starts, total=38))
        self.assertEqual(len(rows), 8)
        for row, start in zip(rows, starts):
            self.assertAlmostEqual(row['start'], start+.1, delta=.02)
        self.assertEqual(client.calls, 4)
        self.assertLessEqual(client.seconds, 20.1)
        self.assertEqual(checks[-1]['adopted'], 8)

    def test_time_limit_keeps_the_first_batch_and_is_recorded(self):
        with patch.object(review, '_BASIC_SECONDS', -1.):
            _, checks = self.recover(Recognizer(), bursts([1+4.5*i for i in range(8)], total=38))
        self.assertEqual(checks[-1]['vocals_checked'], 5)
        self.assertEqual(checks[-1]['skipped'], {'time_limit': 3})

    def test_original_must_agree(self):
        self.refused('no_consensus', Recognizer('мы рядом', 'мы вместе'))

    def test_seek_or_stall_stops_before_each_call(self):
        client = Recognizer()
        checks = self.refused('seek', client, hold=lambda: 'seek')
        self.assertEqual((client.calls, checks[-1]['skipped']), (0, {'seek': 1}))
        self.refused('stall', client, hold=Mock(side_effect=[None, 'stall']))
        self.assertEqual(client.calls, 1)

    def test_no_held_note_overlap_or_repeated_line(self):
        self.refused('sustained_pitch', tone=None)
        self.refused('no_voice', tone=dict(SPOKEN, voiced_s=.05))
        self.refused('overlapping_speakers', turns=[dict(speaker=s, start=21., end=25.) for s in 'AB'])
        self.refused('repeats_neighbour', lines=[dict(start=.5, end=1.5, text='Мы рядом.')])

    def test_cancellation_wins_and_a_failure_is_recorded(self):
        client = Recognizer()
        client.speech = Mock(side_effect=Cancelled('stopped'))
        with self.assertRaises(Cancelled):
            self.recover(client)
        with self.assertRaises(Cancelled):
            self.recover(Recognizer(), hold=Mock(side_effect=Cancelled('stopped')))
        client.speech = Mock(side_effect=RuntimeError('failed'))
        checks = self.refused('error', client, audio=bursts([1+4.5*i for i in range(8)], total=38))
        client.speech.assert_called_once()
        self.assertEqual(checks[-1]['skipped'], {'error': 5, 'recognizer_unavailable': 3})

    def test_only_the_resident_russian_recognizer(self):
        client = Recognizer(probability=.7)
        self.refused('recognizer_unavailable', client)
        self.assertEqual(client.calls, 1)
        line = dict(start=.2, end=.8, text='да', words=[dict(text='да', start=.2, end=.8, probability=.7)])
        self.refused('recognizer_unavailable', client, lines=[line])
        self.assertEqual(client.calls, 1)

    def test_missing_classifier_verdict_falls_back_but_music_does_not(self):
        client = Recognizer()
        client.audio_events.return_value = [None]
        self.assertEqual(len(self.recover(client, available=lambda: True)[0]), 1)
        client.audio_events.return_value = [dict(Speech=.1, Music=.9)]
        self.refused('unconfirmed_speech', client, available=lambda: True)

    def test_long_burst_is_covered_completely(self):
        audio = bursts([2], seconds=12, total=16)
        gaps = sorted(review.acoustic_gaps([], audio, 48000, 20., 20., 36.))
        self.assertLessEqual(gaps[0][0], 2.)
        self.assertGreaterEqual(gaps[-1][1], 14.)
        self.assertTrue(all(b-a < 5.01 for a, b in gaps))
        self.assertTrue(all(y[0] <= x[1]+1e-6 for x, y in zip(gaps, gaps[1:])))


class PlaybackHold(unittest.TestCase):
    def reason(self, **change):
        session = dict(dict(job_id='job', job_revision=1, dub=True, state='playing', observed=99., position=50.,
                            ready_through=60., duration=600.), **change)
        store = SimpleNamespace(playback_sessions=lambda: [dict(payload=session)])
        return playback_lead.hold_reason(store, 'job', 1, 100.)

    def test_only_a_live_seek_or_stall_holds(self):
        self.assertIsNone(playback_lead.hold_reason(SimpleNamespace(playback_sessions=list), 'job', 1, 100.))
        for expected, change in ((None, {}), (None, dict(position=0., state='loading')),
                                 (None, dict(state='paused', paused_intent=True)),
                                 (None, dict(observed=80., seek_latch=True)), (None, dict(job_id='other', seek_latch=True)),
                                 (None, dict(position=599., ready_through=600.)),
                                 ('seek', dict(seek_latch=True)), ('resource_wait', dict(resource_wait=True)),
                                 ('stall', dict(state='buffering')), ('stall', dict(ready_through=52.))):
            with self.subTest(change):
                self.assertEqual(self.reason(**change), expected)

    def test_owner_is_checked_first(self):
        owner = Mock()
        with patch('relay.playback_lead.hold_reason', return_value='seek'):
            self.assertEqual(actor.gap_hold(None, 'job', 1, owner)(), 'seek')
            owner.check.side_effect = Cancelled('stopped')
            with self.assertRaises(Cancelled):
                actor.gap_hold(None, 'job', 1, owner)()


if __name__ == '__main__':
    unittest.main()
