import copy
import unittest

import numpy as np

from relay.dialogue_units import recover_early_onsets
from relay.speech_activity import sharp_onset, span_activity_intervals

RATE = 16000
ORIGIN = 50.
WORD = 52.


def stem(*sounds, bed=-50.):
    """Noise bed with louder (start, end, dB) sounds; times are relative to the word."""
    level = np.full(6*RATE, float(bed))
    for a, b, db in sounds:
        i, j = (round((WORD+x-ORIGIN)*RATE) for x in (a, b))
        level[i:j] = np.linspace(*db, j-i) if isinstance(db, tuple) else db
    return np.random.default_rng(4).standard_normal(len(level)) * 10**(level/20)


def onset(signal, **options):
    return sharp_onset(signal, RATE, WORD, ORIGIN, **options)


class SharpOnset(unittest.TestCase):
    def test_syllable_over_residue_the_mask_calls_speech(self):
        signal = stem((-.13, 1.2, -20))
        spans = span_activity_intervals(signal, RATE, WORD-.6, WORD+.14, ORIGIN, pad_before=0., pad_after=0.)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], WORD-.6, delta=.011)
        for gain in (1., .1):
            self.assertAlmostEqual(onset(signal*gain), WORD-.13, delta=.011)

    def test_word_that_starts_on_time(self):
        self.assertIsNone(onset(stem((0., 1.2, -20))))
        self.assertIsNone(onset(stem((-.02, 1.2, -20))))
        self.assertIsNone(onset(stem()))

    def test_separate_sound_is_not_the_first_syllable(self):
        for sounds in ([(-.30, -.17, -20), (0., 1.2, -20)],         # a reply, then the word on time
                       [(-.18, -.05, -20), (0., 1.2, -20)],
                       [(-.13, 0., -20), (.05, 1.2, -20)],          # the word itself starts late
                       [(-.40, -.25, -20), (-.13, 1.2, -20)]):      # a reply before a real early onset
            with self.subTest(sounds=sounds):
                self.assertIsNone(onset(stem(*sounds)))

    def test_no_clear_rise(self):
        self.assertIsNone(onset(stem((-.13, 1.2, -20), bed=-30.)))
        self.assertIsNone(onset(stem((-.24, 0., (-50., -20.)), (0., 1.2, -20))))
        self.assertIsNone(onset(stem((-.13, 0., -36), (0., 1.2, -20))))

    def test_limits(self):
        self.assertIsNone(onset(stem((-.32, 1.2, -20))))
        signal = stem((-.13, 1.2, -20))
        self.assertIsNone(sharp_onset(signal[round(1.7*RATE):], RATE, WORD, ORIGIN+1.7))
        self.assertIsNone(sharp_onset(signal[:round(2.05*RATE)], RATE, WORD, ORIGIN))
        signal[round(1.9*RATE)] = np.nan
        with self.assertRaises(ValueError):
            onset(signal)

    def test_bass_channel_is_ignored(self):
        signal = stem((-.13, 1.2, -20))
        both = np.column_stack((signal, np.full(len(signal), .5)))
        self.assertIsNone(onset(both))
        self.assertAlmostEqual(onset(both, lfe_index=1), WORD-.13, delta=.011)


class LongTurn(unittest.TestCase):
    def setUp(self):
        self.signal = stem((-.13, 1.2, -20))
        self.turn = dict(start=50., end=55., speaker='SPEAKER_00')
        self.cue = dict(id='a', start=WORD, end=WORD+1.2, language='ru', basis='audio', speaker='SPEAKER_00',
                        probability=.9, text='я уже взял',
                        words=[dict(text=w, start=WORD+x, end=WORD+x+.4, probability=.9)
                               for w, x in (('я', 0.), ('уже', .4), ('взял', .8))])

    def recover(self, others=(), turns=(), signal=None, checked=True, **changes):
        cue = dict(copy.deepcopy(self.cue), **changes)
        signal = self.signal if signal is None else signal
        def voiced(a, b):
            return span_activity_intervals(signal, RATE, a, b, ORIGIN, pad_before=0., pad_after=0.)
        extra = (lambda t: sharp_onset(signal, RATE, t, ORIGIN),) if checked else ()
        recover_early_onsets([*others, cue], [self.turn, *turns], ORIGIN, 56., voiced, *extra)
        return cue

    def test_recovered_with_words_untouched(self):
        row = self.recover()
        self.assertAlmostEqual(row['start'], WORD-.13, delta=.011)
        self.assertEqual(row['speech_start'], row['start'])
        self.assertEqual(row['original_word_onset'], WORD)
        self.assertEqual((row['end'], row['words']), (self.cue['end'], self.cue['words']))

    def test_no_change_without_the_check(self):
        self.assertEqual(self.recover(checked=False), self.cue)

    def test_distinct_reply_stays(self):
        self.assertEqual(self.recover(signal=stem((-.30, -.17, -20), (0., 1.2, -20))), self.cue)

    def test_guarded_lines_stay(self):
        for changes in (dict(language='es'), dict(overlapped=True), dict(overlap_intervals=[[52.5, 52.6]]),
                        dict(overlap_relaxed=True), dict(caption_index=1), dict(unclear=True), dict(singing=True),
                        dict(split_parent='b'), dict(probability=.4), dict(speaker='SPEAKER_01')):
            with self.subTest(changes=changes):
                self.assertEqual(self.recover(**changes), dict(self.cue, **changes))

    def test_other_voices_and_lines_stay_clear(self):
        def line(a, b, **kw):
            return dict(id='b', start=WORD+a, end=WORD+b, **kw)
        other = dict(speaker='SPEAKER_01')
        self.assertEqual(self.recover(turns=[line(.8, 1.5, **other)]), self.cue)
        self.assertEqual(self.recover(turns=[line(-.6, -.3, **other)]), self.cue)
        self.assertEqual(self.recover(turns=[dict(self.turn)]), self.cue)
        self.assertEqual(self.recover(others=[line(-1., -.3)]), self.cue)
        self.assertEqual(self.recover(others=[line(.9, 2.)]), self.cue)
        self.assertEqual(self.recover(others=[line(-1.5, -.7, overlap_intervals=[[51.6, 51.8]])]), self.cue)
        self.assertLess(self.recover(others=[line(-1.5, -.6), line(1.2, 2.)])['start'], WORD)

    def test_turn_boundary_recovery_does_not_use_the_check(self):
        self.turn['start'] = WORD-.2
        cues = [copy.deepcopy(self.cue)]
        recover_early_onsets(cues, [self.turn], ORIGIN, 56., lambda a, b: [(a, b)],
                             lambda t: self.fail('only for long turns'))
        self.assertEqual(cues[0]['start'], WORD-.2)


if __name__ == '__main__':
    unittest.main()
