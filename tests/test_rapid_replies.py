"""CPU-only checks for fast unpunctuated replies under a single raw speaker label."""
import math
from unittest import TestCase

from relay import russian_corrections as corrections


NEUTRAL = 'окно было закрыто дверь осталась открыта'
PERSONS = 'я закрыл окно ты оставил дверь'


def line(text, start=10., word=.35, gap=.03, every=False):
    """Evenly timed words with a gap in the middle, or after every word."""
    texts = text.split()
    words, at = [], start
    for i, item in enumerate(texts):
        if i and (every or i == len(texts)//2):
            at += gap
        words.append(dict(text=item, start=at, end=at+word, probability=.9))
        at += word
    return dict(id='line-%g' % start, start=start, end=words[-1]['end'], text=text, language='ru',
                basis='audio', speaker='A', words=words)


class Voices:
    """Two synthetic voices. A span holding both sounds like a mixture."""
    def __init__(self, cue, likeness=.1, hz=(110, 200)):
        half = len(cue['words'])//2
        self.change = (cue['words'][half-1]['end'] + cue['words'][half]['start'])/2
        self.likeness, self.hz, self.calls = likeness, hz, 0

    def share(self, a, b):
        return min(1., max(0., self.change-a)/(b-a))

    def compare(self, a, b, c, d):
        self.calls += 1
        def voice(x, y):
            s = self.share(x, y)
            return s+(1-s)*self.likeness, (1-s)*math.sqrt(1-self.likeness**2)
        left, right = voice(a, b), voice(c, d)
        return sum(x*y for x, y in zip(left, right))/math.hypot(*left)/math.hypot(*right)

    def pitch(self, a, b):
        return self.hz[0] if self.share(a, b) > .5 else self.hz[1]


class RapidReplies(TestCase):
    turns = [dict(start=0., end=100., speaker='S')]

    def split(self, cues, compare, pitch, turns=None):
        return corrections.split_exchanges(cues, [], render_start=0., window=(0., 100., 105.),
                                           compare=compare, turns=turns or self.turns, pitch=pitch)

    def run_line(self, cue, voices, turns=None):
        return self.split([cue], voices.compare, voices.pitch, turns)

    def test_register_change_across_30ms(self):
        cue = line(NEUTRAL)
        voices = Voices(cue)
        rows = self.run_line(cue, voices)
        self.assertEqual([r['text'] for r in rows], ['окно было закрыто', 'дверь осталась открыта'])
        self.assertEqual([w for r in rows for w in r['words']], cue['words'])
        for row in rows:
            self.assertGreaterEqual(row['end']-row['start'], 1)
            self.assertEqual(row['split_reason'], 'speaker_change')
            self.assertIsNone(row['speaker'])
        self.assertEqual(voices.calls, 2)

    def test_change_of_person_with_same_pitch_is_refused(self):
        cue = line(PERSONS)
        for hz in ((120, 120), (120, 124), (120, 150), (None, 120)):
            voices = Voices(cue, 0., hz)
            self.assertEqual(self.run_line(cue, voices), [cue])
            self.assertEqual(voices.calls, 0)
        voices = Voices(cue, 0.)
        self.assertEqual(self.split([cue], voices.compare, None), [cue])
        self.assertEqual(voices.calls, 0)

    def test_change_of_person_with_distant_pitch(self):
        """Short spans have no usable pitch, so no register step is measured."""
        cue = line(PERSONS)
        for likeness, hz, count in ((.1, (120, 152), 2), (.1, (152, 120), 2), (.25, (110, 200), 1)):
            voices = Voices(cue, likeness, hz)
            pitch = lambda a, b: voices.pitch(a, b) if b-a >= .9 else None
            self.assertEqual(len(self.split([cue], voices.compare, pitch)), count)

    def test_words_never_allow_a_closer_voice_match(self):
        for text in (PERSONS, NEUTRAL):
            cue = line(text)
            for likeness, count in ((.25, 2), (.3, 1)):
                self.assertEqual(len(self.run_line(cue, Voices(cue, likeness))), count)

    def test_correct_word_boundary_in_a_longer_line(self):
        cue = line('окно было закрыто ещё утром дверь осталась открыта до вечера', every=True)
        rows = self.run_line(cue, Voices(cue))
        self.assertEqual([len(r['words']) for r in rows], [5, 5])

    def test_expressive_single_actor_stays_intact(self):
        for text in (NEUTRAL, PERSONS):
            cue = line(text)
            self.assertEqual(self.run_line(cue, Voices(cue, .6)), [cue])

    def test_pitch_glide_is_not_a_second_voice(self):
        cue = line(NEUTRAL)
        voices = Voices(cue)
        glide = lambda a, b: 110*2**(((a+b)/2-10)*6/12)
        self.assertEqual(self.split([cue], voices.compare, glide), [cue])
        self.assertEqual(voices.calls, 0)

    def test_embedding_alone_is_never_consulted(self):
        cue = line(NEUTRAL)
        for pitch in (lambda a, b: 120, lambda a, b: None, None):
            voices = Voices(cue, 0.)
            self.assertEqual(self.split([cue], voices.compare, pitch), [cue])
            self.assertEqual(voices.calls, 0)

    def test_interior_must_agree(self):
        cue = line(NEUTRAL)
        for interior in (.5, None, float('nan')):
            scores = iter((.1, interior))
            self.assertEqual(self.split([cue], lambda *spans: next(scores), Voices(cue).pitch), [cue])

    def test_ineligible_lines_cost_no_embeddings(self):
        two = [dict(start=0., end=11.06, speaker='S'), dict(start=11.06, end=100., speaker='T')]
        partial = [dict(start=0., end=11.3, speaker='S')]
        for cue, turns in ((line(NEUTRAL, word=.33), None),       # under a second per side
                           (line(NEUTRAL, gap=0.), None),
                           (line(NEUTRAL.replace('закрыто', 'закрыто,')), None),
                           (line(NEUTRAL), two), (line(NEUTRAL), partial)):
            voices = Voices(cue)
            self.assertEqual(self.run_line(cue, voices, turns), [cue])
            self.assertEqual(voices.calls, 0)

    def test_window_budget(self):
        cues = [line(NEUTRAL, start=10.+3*i) for i in range(20)]
        calls = []
        def compare(*spans):
            calls.append(spans)
            return .9
        pitch = lambda a, b: 110 if ((a+b)/2-10) % 3 < 1.065 else 200
        self.assertEqual(self.split(cues, compare, pitch), cues)
        self.assertEqual(len(calls), 16)
