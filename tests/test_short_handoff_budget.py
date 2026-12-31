"""CPU-only checks that very short and rapid handoffs have separate comparison limits."""
from itertools import cycle
from unittest import TestCase
from unittest.mock import Mock

from relay import russian_corrections as corrections

BASE = 100.
SLOT = 8.
WINDOW = (90., 200., 210.)
SHORT = (('Осторожно', 0., .88), ('там', .88, 1.039), ('скользко', 1.039, 1.739))
RAPID = (('Окна', 0., .5), ('открыты', .5, 1.15), ('двери', 1.25, 1.8), ('закрыты', 1.8, 2.4))
SHORT_TURNS = (('A', .174, .658), ('B', .658, 1.491), ('B', 1.891, 2.758))
RAPID_TURNS = (('C', 0., 2.4),)


def line(slot, timed):
    """Synthetic wording in its own part of the window."""
    name, shift = 'cue%d' % slot, BASE+SLOT*slot
    words = [dict(text=text, start=shift+a, end=shift+b, probability=.9, source_cue_id=name) for text, a, b in timed]
    start, end = words[0]['start'], words[-1]['end']
    return dict(id=name, start=start, end=end, text=' '.join(w['text'] for w in words), words=words, language='ru',
                basis='audio', speaker=None, source_cue_ids=[name], source_intervals=[[start, end]],
                dialogue_unit=dict(basis='transcript-utterance', member_cue_ids=[name]), overlap_intervals=[])


def pitch(a, b):
    """Only the second half of a rapid line is in a higher register."""
    return 200 if (a-BASE) % SLOT >= 1.2 else 120


class SeparateLimits(TestCase):
    def split(self, kinds, short_scores):
        """Every rapid comparison finds two voices. Short ones repeat the given scores."""
        self.cues = [line(i, kind) for i, kind in enumerate(kinds)]
        turns = [dict(speaker=speaker, start=BASE+SLOT*i+a, end=BASE+SLOT*i+b) for i, kind in enumerate(kinds)
                 for speaker, a, b in (SHORT_TURNS if kind is SHORT else RAPID_TURNS)]
        scores = cycle(short_scores)
        self.heard = {SHORT: 0, RAPID: 0}

        def similarity(left, a, b, right):
            kind = kinds[int((left-BASE)//SLOT)]
            self.heard[kind] += 1
            return next(scores) if kind is SHORT else .05
        return corrections.split_exchanges(self.cues, [], (), 95., window=WINDOW, revision=1,
                                           compare=Mock(side_effect=similarity), turns=turns, pitch=pitch)

    def test_rapid_line_is_still_split_after_short_checks_run_out(self):
        rows = self.split([SHORT]*7+[RAPID], (.05, .08, .3))
        self.assertEqual(rows[:7], self.cues[:7])
        self.assertEqual([row['text'] for row in rows[7:]], ['Окна открыты', 'двери закрыты'])
        self.assertEqual([row['split_reason'] for row in rows[7:]], ['speaker_change']*2)
        self.assertEqual(self.heard, {SHORT: 16, RAPID: 2})

    def test_short_line_is_still_split_after_rapid_checks_run_out(self):
        rows = self.split([RAPID]*9+[SHORT], (.05, .08, .62))
        # Two comparisons each: the ninth rapid line runs out and stays whole.
        self.assertEqual(len(rows), 19)
        self.assertEqual(rows[16], self.cues[8])
        self.assertEqual([row['text'] for row in rows[17:]], ['Осторожно', 'там скользко'])
        self.assertEqual(self.heard, {SHORT: 3, RAPID: 16})
