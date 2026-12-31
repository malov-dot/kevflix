import copy
import unittest

import numpy as np

from relay.dialogue_units import recover_early_onsets
from relay.speech_activity import sharp_onset, span_activity_intervals

RATE = 16000
ORIGIN = 50.
WORD = 52.


def stem(*sounds, bed=-52.):
    """Noise bed with louder (start, end, dB) sounds; times are relative to the word."""
    level = np.full(6*RATE, float(bed))
    for a, b, db in sounds:
        i, j = (round((WORD+x-ORIGIN)*RATE) for x in (a, b))
        level[i:j] = np.linspace(*db, j-i) if isinstance(db, tuple) else db
    return np.random.default_rng(7).standard_normal(len(level)) * 10**(level/20)


def stopped(a=-.20, b=-.09, first=-18., word=0.):
    """A syllable, a stop closure with its decay and release, then the rest of the word."""
    return [(a, b, first), (b, b+.03, (-36., -46.)), (word-.03, word, (-46., -36.)), (word, 1.2, -16.)]


def onset(*sounds, gain=1., **options):
    return sharp_onset(stem(*sounds, **options)*gain, RATE, WORD, ORIGIN)


class Closure(unittest.TestCase):
    def test_syllable_before_one_stop(self):
        for a, b in ((-.20, -.09), (-.16, -.06), (-.24, -.10)):
            for gain in (1., .1):
                with self.subTest(a=a, b=b, gain=gain):
                    found = onset(*stopped(a, b), gain=gain)
                    self.assertIsNotNone(found)
                    self.assertAlmostEqual(found, WORD+a, delta=.011)

    def test_empty_gap_is_a_separate_sound(self):
        for a, b in ((-.20, -.09), (-.18, -.05), (-.16, -.06)):
            with self.subTest(a=a, b=b):
                self.assertIsNone(onset((a, b, -18.), (0., 1.2, -16.)))

    def test_ambiguous_shapes(self):
        for name, sounds in (('long gap', stopped(-.24, -.13)),
                             ('click', stopped(-.12, -.08)),
                             ('much quieter', stopped(first=-26.)),
                             ('much louder', stopped(first=-6.)),
                             ('too early', stopped(-.29, -.09)),
                             ('word starts late', stopped(b=-.04, word=.05)),
                             ('second dip', [(-.40, -.29, -18.), *stopped()]),
                             ('swell', [(-.20, -.09, (-50., -18.)), *stopped()[1:]])):
            with self.subTest(name):
                self.assertIsNone(onset(*sounds))

    def test_loud_background(self):
        self.assertIsNone(onset(*stopped(), bed=-30.))


class SameTurn(unittest.TestCase):
    def setUp(self):
        self.signal = stem(*stopped())
        self.turn = dict(start=50., end=55., speaker='SPEAKER_00')
        self.cue = dict(id='a', start=WORD, end=WORD+1.2, language='ru', basis='audio', speaker='SPEAKER_00',
                        probability=.9, text='потом скажу',
                        words=[dict(text=w, start=WORD+x, end=WORD+x+.5, probability=.9)
                               for w, x in (('потом', 0.), ('скажу', .7))])

    def recover(self, others=(), turns=(), signal=None):
        cue = copy.deepcopy(self.cue)
        signal = self.signal if signal is None else signal
        def voiced(a, b):
            return span_activity_intervals(signal, RATE, a, b, ORIGIN, pad_before=0., pad_after=0.)
        recover_early_onsets([*others, cue], [self.turn, *turns], ORIGIN, 56., voiced,
                             lambda t: sharp_onset(signal, RATE, t, ORIGIN))
        return cue

    def test_line_moves_and_words_stay(self):
        row = self.recover()
        self.assertAlmostEqual(row['start'], WORD-.20, delta=.011)
        self.assertEqual(row['original_word_onset'], WORD)
        self.assertEqual((row['end'], row['words']), (self.cue['end'], self.cue['words']))

    def test_separate_reply_stays(self):
        self.assertEqual(self.recover(signal=stem((-.20, -.09, -18.), (0., 1.2, -16.))), self.cue)

    def test_other_turns(self):
        for turn in (dict(start=WORD-.6, end=WORD-.3, speaker='SPEAKER_01'),
                     dict(start=WORD+.8, end=WORD+1.5, speaker='SPEAKER_01'),
                     dict(start=WORD-.22, end=WORD-.08, speaker='SPEAKER_01'),
                     dict(start=WORD-.3, end=WORD+.3, speaker='SPEAKER_00'),
                     dict(start=WORD-.6, end=WORD-.3)):
            with self.subTest(turn=turn):
                self.assertEqual(self.recover(turns=[turn]), self.cue)

    def test_missing_or_other_speaker(self):
        self.cue['speaker'] = 'SPEAKER_01'
        self.assertEqual(self.recover(), self.cue)
        self.cue['speaker'] = 'SPEAKER_00'
        self.turn['speaker'] = None
        self.assertEqual(self.recover(), self.cue)
        del self.turn['speaker']
        self.assertEqual(self.recover(), self.cue)

    def test_previous_line_too_close(self):
        self.assertEqual(self.recover(others=[dict(id='b', start=WORD-1., end=WORD-.4)]), self.cue)
        self.assertLess(self.recover(others=[dict(id='b', start=WORD-1.5, end=WORD-.6)])['start'], WORD)

    def test_turn_boundary_path_in_other_languages(self):
        self.turn['start'] = WORD-.2
        cue = dict(copy.deepcopy(self.cue), language='es')
        recover_early_onsets([cue], [self.turn], ORIGIN, 56., lambda a, b: [(a, b)],
                             lambda t: self.fail('only for long turns'))
        self.assertEqual(cue['start'], WORD-.2)


if __name__ == '__main__':
    unittest.main()
