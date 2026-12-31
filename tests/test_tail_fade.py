"""The third reading of a number starts on a recognizer frame, and its fading words are compared with the noise near them."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review


ORIGIN = 40.
KNOWN = [('Новый', 8., 8.5), ('театр', 8.6, 9.1), ('вмещает', 9.2, 9.7)]
NUMBER = [('тысячу', 9.75, 10.05), ('двести', 10.1, 10.4), ('мест', 10.45, 10.75)]
NOISE = .000831


def line(words, offset=0.):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=review.WORD_PROBABILITY) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class TailFade(unittest.TestCase):
    def setUp(self):
        self.known, self.broken = KNOWN, ('ты...', 9.75, 9.95)
        self.turns = [dict(start=47.9, end=51.5, speaker='A')]
        self.fade()

    def fade(self, first=.00159, quiet=.0004):
        """Steady noise, loud known words, three soft new ones and a quieter stretch after them."""
        self.audio = np.full((48000*16, 2), NOISE, dtype='float32')
        for a, b, level in ((8., 9.7, .04), (9.75, 10.05, first), (10.1, 10.4, .00321), (10.45, 10.75, .00255),
                            (11., 11.8, quiet)):
            self.audio[round(48000*a):round(48000*b)] = level

    def check(self, new, mix=None):
        def rows(words, a, b):
            return [line([w for w in self.known+words if a <= w[1] and w[2] <= b], a)]
        self.segments = [line(self.known+[self.broken])]
        self.reread = Mock(side_effect=lambda a, b, numbers: rows(new, a, b))
        original = Mock(side_effect=lambda audio, rate, a, b, *args, **options: rows(new if mix is None else mix, a, b))
        seconds = len(self.audio)/48000
        with patch.object(review, '_original', original), patch.object(review, '_refusal', return_value=None):
            return review.recover_tail(self.segments, self.turns, ORIGIN, ORIGIN, ORIGIN+seconds, seconds, self.reread,
                                       self.audio, self.audio, 48000, None, None, Mock(return_value=True))

    def unchanged(self, result, *readings):
        rows, (record,) = self.check(*readings)
        self.assertIs(rows, self.segments)
        self.assertEqual((record['result'], record['adopted']), (result, False))

    def test_edges_go_to_the_nearest_frame_within_bounds(self):
        for edges, expected in (((16.606, 20.605, 10.9, 20.975), (16.6, 20.6)), ((16.625, 20.595, 0., 30.), (16.64, 20.6)),
                                ((.01, 5.99, .03, 5.97), (.04, 5.96)), ((-.3, 7., 0., 6.), (0., 6.))):
            with self.subTest(edges):
                for value, wanted in zip(review._on_frames(*edges), expected):
                    self.assertAlmostEqual(value, wanted)

    def test_the_third_reading_of_a_scale_number_is_cut_on_frames(self):
        self.audio = np.zeros((48000*22, 2), dtype='float32')
        self.audio[48000*16:round(48000*20.1)] = .04
        self.known, self.broken = [('театр', 17.026, 17.5), ('вмещает', 17.626, 17.84)], ('ты...', 17.866, 18.05)
        self.turns = [dict(start=56.9, end=60.125, speaker='A')]
        rows, (record,) = self.check([('тысячу', 17.866, 18.3), ('двести', 18.35, 18.8), ('мест', 18.9, 19.5)])
        self.assertEqual(rows[0]['text'], 'театр вмещает тысячу двести мест...')
        self.assertEqual(record['closer'], [16.6, 20.6])
        a, b, numbers = self.reread.call_args.args
        self.assertAlmostEqual(a, 16.6)
        self.assertAlmostEqual(b, 20.6)
        self.assertTrue(numbers)

    def test_a_fading_number_is_compared_with_the_noise_near_it(self):
        rows, (record,) = self.check(NUMBER)
        self.assertEqual(rows[0]['text'], 'Новый театр вмещает тысячу двести мест...')
        self.assertEqual((record['adopted'], record['added']), (True, 2))

    def test_silence_or_the_same_noise_nearby_is_no_word(self):
        for first, quiet in ((0., .0004), (NOISE, .0004), (.0012, 0.), (.00159, NOISE)):
            with self.subTest(first=first, quiet=quiet):
                self.fade(first, quiet)
                self.unchanged('inaudible_words', NUMBER)

    def test_words_without_a_third_reading_keep_the_common_level(self):
        self.broken = ('бол...', 9.75, 9.95)
        self.unchanged('inaudible_words', [('большие', 9.75, 10.05), ('белые', 10.1, 10.4), ('кресла', 10.45, 10.75)])
        self.assertEqual(self.reread.call_count, 1)

    def test_a_scale_number_needs_the_same_strict_evidence(self):
        self.unchanged('protected_word', [('тысячу,', 9.75, 10.05)]+NUMBER[1:])
        self.unchanged('no_consensus', NUMBER, [(w, a+.16, b+.16) for w, a, b in NUMBER])
        rows, _ = self.check(NUMBER+[('сразу', 10.8, 10.95)])
        self.assertEqual(rows[0]['text'], 'Новый театр вмещает тысячу двести мест...')


if __name__ == '__main__':
    unittest.main()
