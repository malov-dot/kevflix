"""CPU-only checks that one excited actor saying "я … ты" is not split on grammar."""
from unittest import TestCase

from relay import russian_corrections as corrections


TEXT = 'я же просил ты опять опоздал'


def line(start=10., word=.35, gap=.03):
    words, at = [], start
    for i, item in enumerate(TEXT.split()):
        if i == 3:
            at += gap
        words.append(dict(text=item, start=at, end=at+word, probability=.9))
        at += word
    return dict(id='line', start=start, end=words[-1]['end'], text=TEXT, language='ru',
                basis='audio', speaker='A', words=words)


class PersonSplitSafety(TestCase):
    def check(self, hz, scores, steady, parts, calls):
        """Without steady short spans, only the two whole sides have a pitch."""
        cue = line()
        change = (cue['words'][2]['end']+cue['words'][3]['start'])/2
        remaining, heard = iter(scores), []

        def compare(*spans):
            heard.append(spans)
            return next(remaining)

        def pitch(a, b):
            if not steady and b-a < .9:
                return None
            return hz[0] if (a+b)/2 < change else hz[1]

        rows = corrections.split_exchanges(
            [cue], [], render_start=0., window=(0., 100., 105.), compare=compare, pitch=pitch,
            turns=[dict(start=0., end=100., speaker='S')])
        self.assertEqual(len(rows), parts)
        self.assertEqual(len(heard), calls)
        if parts == 1:
            self.assertEqual(rows, [cue])

    def test_close_or_missing_pitch_costs_no_embeddings(self):
        for hz in ((200, 200), (200, 250), (250, 200), (None, 200), (200, float('nan'))):
            for steady in (True, False):
                with self.subTest(hz=hz, steady=steady):
                    self.check(hz, (0., 0.), steady, 1, 0)

    def test_ambiguous_voice_match_stays_intact(self):
        for steady, limit in ((True, .27), (False, .22)):
            with self.subTest(steady=steady):
                self.check((200, 300), (limit,), steady, 1, 1)
                self.check((200, 300), (.1, limit), steady, 1, 2)

    def test_clear_acoustic_change_still_splits(self):
        for steady, score in ((True, .26), (False, .21)):
            with self.subTest(steady=steady):
                self.check((200, 300), (score, score), steady, 2, 2)
