import copy
import unittest

import numpy as np

from relay.dialogue_units import recover_early_onsets
from relay.speech_activity import sharp_onset, span_activity_intervals

RATE = 16000
ORIGIN = 50.
WORD = 52.
LENGTH = 5.2


def stem(*sounds, bed=-52.):
    """Noise bed with louder (start, end, dB) sounds; times are relative to the word."""
    level = np.full(10*RATE, float(bed))
    for a, b, db in sounds:
        i, j = (round((WORD+x-ORIGIN)*RATE) for x in (a, b))
        level[i:j] = np.linspace(*db, j-i) if isinstance(db, tuple) else db
    return np.random.default_rng(7).standard_normal(len(level)) * 10**(level/20)


class WindowEnd(unittest.TestCase):
    def setUp(self):
        # A syllable 200 ms early, a stop closure, then the rest of the line.
        self.signal = stem((-.20, -.09, -18.), (-.09, -.06, (-36., -46.)), (-.03, 0., (-46., -36.)), (0., LENGTH, -16.))
        self.turn = dict(start=50., end=59., speaker='SPEAKER_00')
        self.cue = dict(id='a', start=WORD, end=WORD+LENGTH, language='ru', basis='audio', speaker='SPEAKER_00',
                        probability=.9, text='потом я всё скажу',
                        words=[dict(text=w, start=WORD+a, end=WORD+b, probability=.9)
                               for w, a, b in (('потом', 0., .5), ('я', 1.5, 1.7), ('всё', 3., 3.4), ('скажу', 4.6, LENGTH))])

    def recover(self, gap=.3, others=(), turns=(), signal=None, checked=True, claimed=(), cue=None):
        """The line after recovery in a window that ends `gap` seconds after it."""
        cue = copy.deepcopy(self.cue if cue is None else cue)
        signal = self.signal if signal is None else signal
        def voiced(a, b):
            return span_activity_intervals(signal, RATE, a, b, ORIGIN, pad_before=0., pad_after=0.)
        check = (lambda t: sharp_onset(signal, RATE, t, ORIGIN)) if checked else None
        recover_early_onsets([*others, cue], [self.turn, *turns], ORIGIN, WORD+LENGTH+gap, voiced, check, claimed=claimed)
        return cue

    def line(self, a, b, **kw):
        return dict(dict(id='b', start=WORD+a, end=WORD+b), **kw)

    def test_only_the_start_moves(self):
        for gap in (.03, .3, .49, .6):
            with self.subTest(gap=gap):
                row = self.recover(gap)
                self.assertAlmostEqual(row['start'], WORD-.20, delta=.011)
                self.assertEqual(row, dict(self.cue, start=row['start'], speech_start=row['start'],
                                           speech_end=self.cue['end'], cue_seconds=self.cue['end']-row['start'],
                                           original_word_onset=WORD))

    def test_line_at_or_across_the_seam_stays(self):
        for gap in (0., -.1, -1.):
            with self.subTest(gap=gap):
                self.assertEqual(self.recover(gap), self.cue)

    def test_no_change_without_the_check(self):
        self.assertEqual(self.recover(checked=False), self.cue)

    def test_ambiguous_onset_stays(self):
        for name, sounds in (('separate reply', [(-.20, -.09, -18.), (0., LENGTH, -16.)]),
                             ('on time', [(0., LENGTH, -16.)]),
                             ('swell', [(-.24, 0., (-52., -16.)), (0., LENGTH, -16.)])):
            with self.subTest(name):
                self.assertEqual(self.recover(signal=stem(*sounds)), self.cue)

    def test_guarded_lines_stay(self):
        for changes in (dict(speaker=None), dict(speaker=''), dict(speaker='SPEAKER_01'), dict(original_word_onset=WORD),
                        dict(split_parent='b'), dict(turn_boundary=True), dict(caption_index=0),
                        dict(caption=dict(start=WORD, end=WORD+1., text='Later.')), dict(caption_fallback='Later.'),
                        dict(overlapped=True), dict(overlap_intervals=[[53., 53.1]]), dict(overlap_relaxed=True),
                        dict(unclear=True), dict(singing=True), dict(nonverbal='sigh'), dict(probability=.4),
                        dict(language='es')):
            with self.subTest(changes=changes):
                cue = dict(self.cue, **changes)
                self.assertEqual(self.recover(cue=cue), cue)
        del self.cue['speaker']
        self.assertEqual(self.recover(), self.cue)

    def test_words_must_fill_the_line(self):
        words = self.cue['words']
        for name, changed in (('cut off', [*words[:-1], dict(words[-1], end=WORD+LENGTH+.2)]),
                              ('last word missing', words[:-1]),
                              ('earlier word', [*words, dict(text='ну', start=WORD-.5, end=WORD-.35, probability=.9)])):
            with self.subTest(name):
                cue = dict(self.cue, words=changed)
                self.assertEqual(self.recover(cue=cue), cue)

    def test_competing_speech(self):
        other = dict(speaker='SPEAKER_01')
        for turn in (self.line(-.6, -.3, **other), self.line(-.22, -.08, **other), self.line(4.9, 5.6, **other),
                     self.line(-.6, -.3, speaker=None), dict(self.turn)):
            with self.subTest(turn=turn):
                self.assertEqual(self.recover(turns=[turn]), self.cue)
        for row in (self.line(-1., -.4), self.line(4.9, 5.6), self.line(-1.5, -.7, overlap_intervals=[[51.6, 51.8]]),
                    self.line(-1.5, -.7, words=[dict(text='ну', start=WORD-.6, end=WORD-.35)])):
            with self.subTest(row=row):
                self.assertEqual(self.recover(others=[row]), self.cue)
        self.assertLess(self.recover(others=[self.line(-1.5, -.6), self.line(LENGTH, 6.)])['start'], WORD)

    def test_committed_takes(self):
        def take(a, b, ident='b'):
            return dict(id=ident, source_start=WORD+a, source_end=WORD+b)
        for item in (take(-1., -.3), take(5., 6.), take(0., LENGTH)):
            with self.subTest(item=item):
                self.assertEqual(self.recover(claimed=[item]), self.cue)
        for item in (take(-1.5, -.6), take(LENGTH, 6.), take(0., LENGTH, 'a')):
            with self.subTest(item=item):
                self.assertLess(self.recover(claimed=[item])['start'], WORD)
        # Lines clear of the window end keep the earlier rule.
        self.assertLess(self.recover(.6, claimed=[take(5., 6.)])['start'], WORD)

    def test_turn_boundary_rules_keep_their_distance(self):
        word = dict(self.cue, end=WORD+.9, words=[dict(text='потом', start=WORD, end=WORD+.9, probability=.9)])
        for cue, lead in ((self.cue, .2), (word, .12)):
            for gap, moved in ((.3, False), (.6, True)):
                with self.subTest(lead=lead, gap=gap):
                    row = copy.deepcopy(cue)
                    recover_early_onsets([row], [dict(self.turn, start=WORD-lead)], ORIGIN, cue['end']+gap,
                                         lambda a, b: [(a, b)], lambda t: self.fail('only for long turns'))
                    self.assertEqual(row['start'], WORD-lead if moved else WORD)


if __name__ == '__main__':
    unittest.main()
