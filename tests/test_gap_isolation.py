import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from relay import recognition_review as review
from relay.process import Cancelled

SPOKEN = dict(voiced_s=.5, tone_share=.2, tone_run_s=.1, jumps=2)
# Each burst gives one 2 s clip that starts .2 s before it. In a batch the
# clips start at .3, 3.6, 6.9 and 10.2 s.
FIRST, SECOND = 1.8, 7.8
STRADDLING = (1.3, 5.4)         # begins in the first clip, but its middle belongs to the second


def bursts(*starts, total=12):
    """Vocal bursts of 1.5 s, strongest first."""
    audio = np.zeros((48000*total, 2), dtype=np.float32)
    t = np.arange(72000)/48000
    for i, start in enumerate(starts):
        audio[48000*start:48000*start+len(t)] = ((.12-.02*i)*np.sin(2*np.pi*150*t))[:, None]
    return audio


def said(*spans, text='рядом', probability=review.WORD_PROBABILITY):
    return [dict(start=a, end=b, text=text, words=[dict(text=' '+text, start=a, end=b, probability=probability)])
            for a, b in spans]


class Recognizer:
    """Answers each batch in turn, and `alone` for a file with a single unpadded clip."""
    def __init__(self, *batches, alone=None):
        self.batches, self.alone = list(batches), said((1.05, 1.5)) if alone is None else alone
        self.audio_events, self.batched, self.single = Mock(), 0, 0

    def speech(self, path, language, *, vad):
        if sf.info(str(path)).duration > 2.5:
            self.batched += 1
            return self.batches.pop(0), dict(language=language)
        self.single += 1
        if isinstance(self.alone, BaseException):
            raise self.alone
        return self.alone, dict(language=language)


class GapIsolation(unittest.TestCase):
    def recover(self, client, reread=None, audio=None, hold=lambda: None, available=lambda: False,
                tone=SPOKEN, seconds=60.):
        audio = bursts(2, 8) if audio is None else audio
        self.reread = reread or Mock(side_effect=lambda a, b, numbers: said((1., 1.55)) if a < 5 else [])
        with tempfile.TemporaryDirectory() as folder, patch.object(review, '_BASIC_SECONDS', seconds):
            with patch('relay.nonverbal.audio_features', return_value=tone):
                return review.recover_unheard([], audio, audio, 48000, 20., 20., 20.+len(audio)/48000, 'unused.wav',
                                              self.reread, folder, client, available, hold=hold)

    def refused(self, client, **options):
        rows, checks = self.recover(client, **options)
        self.assertEqual(rows, [])
        self.assertEqual(checks[-1]['adopted'], 0)
        return checks

    def test_word_stretched_into_the_next_clip_is_read_where_it_begins(self):
        client = Recognizer(said(STRADDLING))
        rows, checks = self.recover(client)
        self.assertEqual([r['text'] for r in rows], ['рядом'])
        self.assertAlmostEqual(rows[0]['start'], FIRST+1., delta=.02)
        self.assertAlmostEqual(rows[0]['end'], FIRST+1.55, delta=.02)
        first, second, coverage = checks
        self.assertEqual((first['result'], first['basis']), ('agreed', 'isolated'))
        self.assertEqual(first['passes'], ['vocals', 'isolated_vocals', 'isolated_original'])
        self.assertIn('recheck_seconds', first)
        for check, span in ((first, (1., 5.1)), (second, (-2.3, 1.8))):
            for got, expected in zip(check['batch_timing'][0], span):
                self.assertAlmostEqual(got, expected, delta=.02)
        self.assertEqual((second['result'], second['added']), ('nothing_heard', 0))
        self.assertAlmostEqual(self.reread.call_args_list[0].args[0], FIRST, delta=.02)
        self.assertTrue(all(c.args[2] is False for c in self.reread.call_args_list))
        self.assertEqual((client.batched, client.single, self.reread.call_count), (1, 1, 2))
        self.assertEqual((coverage['impossible_timing'], coverage['isolated'], coverage['original_checked']), (2, 2, 1))
        client.audio_events.assert_not_called()

    def test_word_outside_its_clip(self):
        heard = lambda a, b, numbers: said((1., 1.55))
        for span, start in (((2., 2.6), FIRST), ((3.5, 4.2), SECOND)):
            with self.subTest(span):
                rows, checks = self.recover(Recognizer(said(span)), Mock(side_effect=heard))
                self.assertAlmostEqual(rows[0]['start'], start+1., delta=.02)
                self.assertEqual((len(rows), self.reread.call_count, checks[-1]['impossible_timing']), (1, 1, 1))

    def test_impossible_times_in_the_original_batch(self):
        rows, checks = self.recover(Recognizer(said((1.3, 1.85)), said((1.3, 3.))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(checks[0]['passes'], ['vocals', 'original', 'isolated_vocals', 'isolated_original'])
        self.assertEqual((checks[0]['result'], checks[1]['result']), ('agreed', 'nothing_heard'))

    def test_possible_times_need_no_extra_call(self):
        rows, checks = self.recover(Recognizer(said((1.3, 1.85)), said((1.3, 1.85))))
        self.assertEqual((len(rows), checks[0]['basis'], checks[-1]['isolated']), (1, 'batched', 0))
        self.reread.assert_not_called()

    def test_few_extra_calls(self):
        client = Recognizer(said((1.3, 11.2)))
        reread = Mock(side_effect=lambda a, b, numbers: said((1., 1.55)))
        _, checks = self.recover(client, reread, bursts(2, 6, 10, 14, total=18))
        self.assertEqual((reread.call_count, client.single), (2, 2))
        self.assertEqual(checks[-1]['recheck_skipped'], {'call_limit': 2})
        self.assertEqual([c['result'] for c in checks[2:4]], ['impossible_timing']*2)

    def test_time_limit_is_recorded(self):
        checks = self.refused(Recognizer(said(STRADDLING)), seconds=-1.)
        self.assertEqual((checks[0]['result'], checks[0]['recheck']), ('impossible_timing', 'time_limit'))
        self.reread.assert_not_called()

    def test_both_isolated_readings_must_agree(self):
        for alone in (said((1., 1.55), text='вместе'), said((.5, 1.05)), []):
            with self.subTest(alone):
                checks = self.refused(Recognizer(said(STRADDLING), alone=alone))
                self.assertEqual(checks[0]['result'], 'no_consensus')
        checks = self.refused(Recognizer(said(STRADDLING)), tone=dict(SPOKEN, voiced_s=.05))
        self.assertEqual(checks[0]['result'], 'no_voice')

    def test_seek_or_stall_before_each_isolated_call(self):
        client = Recognizer(said(STRADDLING))
        checks = self.refused(client, hold=Mock(side_effect=[None, 'seek', 'seek']))
        self.assertEqual((checks[0]['recheck'], checks[-1]['recheck_skipped']), ('seek', {'seek': 2}))
        self.reread.assert_not_called()
        client = Recognizer(said(STRADDLING))
        checks = self.refused(client, hold=Mock(side_effect=[None, None, 'stall', 'stall']))
        self.assertEqual((checks[0]['recheck'], self.reread.call_count, client.single), ('stall', 1, 0))

    def test_cancellation_wins(self):
        with self.assertRaises(Cancelled):
            self.recover(Recognizer(said(STRADDLING)), Mock(side_effect=Cancelled('stopped')))
        with self.assertRaises(Cancelled):
            self.recover(Recognizer(said(STRADDLING), alone=Cancelled('stopped')))

    def test_a_failure_adopts_nothing_and_stops(self):
        for client, reread in ((Recognizer(said(STRADDLING)), Mock(side_effect=RuntimeError('failed'))),
                               (Recognizer(said(STRADDLING), alone=RuntimeError('failed')), None)):
            checks = self.refused(client, reread=reread)
            self.assertEqual((checks[0]['result'], checks[0]['error']), ('error', 'RuntimeError'))
            self.assertEqual(checks[1]['recheck'], 'recognizer_unavailable')
            self.assertEqual(self.reread.call_count, 1)

    def test_another_recognizer_is_never_adopted(self):
        other = review.WORD_PROBABILITY-.1
        checks = self.refused(Recognizer(said(STRADDLING, probability=other)))
        self.assertEqual(checks[0]['result'], 'recognizer_unavailable')
        self.reread.assert_not_called()
        for client, reread in ((Recognizer(said(STRADDLING)), Mock(return_value=said((1., 1.55), probability=other))),
                               (Recognizer(said(STRADDLING), alone=said((1., 1.55), probability=other)), None)):
            checks = self.refused(client, reread=reread)
            self.assertEqual(checks[0]['result'], 'recognizer_unavailable')
            self.assertEqual(self.reread.call_count, 1)

    def test_classifier_music_verdict_is_final(self):
        client = Recognizer(said(STRADDLING))
        client.audio_events.side_effect = lambda _, spans: [dict(Speech=.6, Music=.9) for _ in spans]
        checks = self.refused(client, available=lambda: True)
        self.assertEqual([c['result'] for c in checks[:2]], ['unconfirmed_speech']*2)
        self.assertEqual((client.batched, client.single), (0, 0))
        self.reread.assert_not_called()


if __name__ == '__main__':
    unittest.main()
