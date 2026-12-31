"""A faint full repeat of a labeled line confirms its verse; weaker evidence does not."""
import unittest

from relay.chorus import recurrent_verse

# Speech, Male singing, tone share, tone run
OPENING = (.628, .005, .536, .35)
CLEAR = (.3, .13, .5, .3)
LABEL = (.2, .3, .306, .55)
FAINT = (.19, .026, .328, .35)

A = 'amber lantern drifting'
A2 = 'amber candle drifting'
B = 'silver harbor sleeping'
C = 'gently carry every weary sailor toward another morning'


class FaintRefrain(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence = [], {}
        self.time = 0.

    def add(self, text, row, *, step=.5, label=False):
        speech, song, share, run = row
        i, start, words = len(self.cues), self.time + .5, text.split()
        self.time = start + step*len(words)
        cue = dict(id=i, start=start, end=self.time, text=text, language='ru',
                   words=[dict(text=w, start=start+step*n, end=start+step*(n+1)) for n,w in enumerate(words)])
        if label:
            cue.update(nonverbal='singing_label', unclear=True)
        self.cues.append(cue)
        self.evidence[i] = dict(events={'Speech': speech, 'Male singing': song, 'Music': .139},
                                features=dict(tone_share=share, tone_run_s=run))

    def song(self, *, opening=OPENING, line=C, again=None, faint=FAINT, step=.5, label=True):
        self.add(A, opening)
        self.add(B, CLEAR)
        self.add(line, LABEL, label=label)
        self.add(f'{A} {B} no candle', OPENING)  # a spoken correction inside a sung cue
        self.add(A2, CLEAR)
        self.add(B, CLEAR)
        self.add(again or line, faint, step=step)
        self.add(A2, CLEAR)
        self.add(B, CLEAR)

    def found(self):
        return recurrent_verse(self.cues, self.evidence)

    def test_faint_repeat_recovers_the_verse(self):
        self.song()
        self.assertEqual(self.found(), [0, 1, 4, 5, 6, 7, 8])

    def test_faint_repeat_needs_every_kind_of_evidence(self):
        for row in ((.4, .026, .328, .35), (.19, .005, .328, .35),
                    (.19, .026, .25, .35), (.19, .026, .328, .2)):
            with self.subTest(row=row):
                self.setUp()
                self.song(faint=row)
                self.assertEqual(self.found(), [])

    def test_repeat_must_be_the_whole_line(self):
        self.song(again=C.replace('weary', 'happy'))
        self.assertEqual(self.found(), [])

    def test_short_line_is_not_enough(self):
        self.song(line='gently carry every weary sailor')
        self.assertEqual(self.found(), [])

    def test_fast_recitation(self):
        self.song(step=.2)
        self.assertEqual(self.found(), [])

    def test_line_must_be_labeled(self):
        self.song(label=False)
        self.assertEqual(self.found(), [])

    def test_repeat_unclear_for_another_reason(self):
        self.song()
        self.cues[6].update(unclear=True, nonverbal='noise')
        self.assertEqual(self.found(), [])

    def test_opening_line_needs_its_own_tone(self):
        for row in ((.7, .005, .536, .35), (.628, .005, .4, .35), (.628, .005, .536, .2)):
            with self.subTest(row=row):
                self.setUp()
                self.song(opening=row)
                self.assertEqual(self.found(), [1, 4, 5, 6, 7, 8])

    def test_same_words_outside_the_verse(self):
        self.song()
        self.add(A, OPENING)
        self.assertEqual(self.found(), [0, 1, 4, 5, 6, 7, 8])


if __name__ == '__main__':
    unittest.main()
