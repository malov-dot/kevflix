"""Short refrain lines may share one word, whichever is heard first; near-copies are one line."""
import unittest

from relay.chorus import recurrent_verse

# Speech, Male singing, tone share, tone run
OPENING = (.628, .005, .536, .35)
CLEAR = (.3, .13, .5, .3)
LABEL = (.2, .3, .306, .55)
FAINT = (.19, .026, .328, .35)

A = 'we follow lanterns'
A2 = 'we carry lanterns'
B = 'we remember harbors'
C = 'gently guide every weary sailor toward morning'


class SharedWordRefrain(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence = [], {}
        self.time = 0.

    def add(self, text, row, *, label=False):
        speech, song, share, run = row
        i, start, words = len(self.cues), self.time + .5, text.split()
        self.time = start + .5*len(words)
        cue = dict(id=i, start=start, end=self.time, text=text, language='ru',
                   words=[dict(text=w, start=start+.5*n, end=start+.5*(n+1)) for n,w in enumerate(words)])
        if label:
            cue.update(nonverbal='singing_label', unclear=True)
        self.cues.append(cue)
        self.evidence[i] = dict(events={'Speech': speech, 'Male singing': song, 'Music': .139},
                                features=dict(tone_share=share, tone_run_s=run))

    def song(self, first, second, line, *, opening=None):
        self.add(opening or first, OPENING)
        self.add(second, CLEAR)
        self.add(line, LABEL, label=True)
        self.add(f'{first} {second} no candle', OPENING)  # a spoken correction inside a sung cue
        self.add(first, CLEAR)
        self.add(second, CLEAR)
        self.add(line, FAINT)
        self.add(first, CLEAR)
        self.add(second, CLEAR)

    def found(self):
        return recurrent_verse(self.cues, self.evidence)

    def test_partial_first_line_does_not_use_up_a_shared_word(self):
        # The opening matches in two words only, and one of them is also in B.
        for opening in (A, A2):
            with self.subTest(opening=opening):
                self.setUp()
                self.song(A2, B, C, opening=opening)
                self.assertEqual(self.found(), [0, 1, 4, 5, 6, 7, 8])

    def test_every_line_shares_the_same_word(self):
        self.song(A2, B, 'we gently guide every weary sailor home', opening=A)
        self.assertEqual(self.found(), [0, 1, 4, 5, 6, 7, 8])

    def test_lines_sharing_two_words_are_not_independent(self):
        self.song('gently guide lanterns', 'gently guide harbors', C)
        self.assertEqual(self.found(), [])

    def test_two_word_lines_are_not_enough(self):
        self.song('silver lanterns', 'quiet harbors', C)
        self.assertEqual(self.found(), [])

    def test_small_vocabulary(self):
        for n in range(3):
            self.add(A2, CLEAR)
            self.add(B, LABEL if n == 0 else CLEAR, label=n == 0)
        self.assertEqual(self.found(), [])


if __name__ == '__main__':
    unittest.main()
