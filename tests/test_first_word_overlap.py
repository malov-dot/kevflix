"""A comma can push the end of a first word a frame or two into the second word."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review


BASE = [('Отбросили', 4.639, 5.238), ('тетрадь', 5.238, 5.658)]
NEAR = [('Выбросили,', 4.668, 5.308), ('тетрадь', 5.268, 5.688)]
WIDE = [('Выбросили', 4.665, 5.269), ('тетрадь', 5.269, 5.69)]


def line(words, offset=0., probability=review.WORD_PROBABILITY):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=probability) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class FirstWordOverlap(unittest.TestCase):
    def check(self, base=BASE, near=NEAR, wide=WIDE):
        audio = np.zeros((48000*8, 2), dtype='float32')
        audio[round(48000*4.44):round(48000*5.7)] = .04
        self.segments = [line([('здесь', .5, 1.)]), line(base), line([('теперь', 6.5, 7.)])]
        self.read = Mock(side_effect=lambda a, b, numbers: [line(near if a > 4.2 else wide, a)])
        self.mix = Mock(side_effect=lambda audio, rate, a, b, folder, client: [line(wide, a)])
        with patch.object(review, '_original', self.mix), patch.object(review, '_refusal', return_value=None):
            return review.recover_first_word(self.segments, [dict(start=24.44, end=25.7, speaker='A')],
                                             20., 20., 28., 8., self.read, audio, audio, 48000, None, None,
                                             Mock(return_value=True))

    def heard(self, words, known=BASE):
        return review._first_heard([line(words, 4.)], 4., line(known)['words'], .2)

    def test_corroborated_word_is_adopted_with_the_base_times(self):
        rows, checks = self.check()
        self.assertEqual((checks[0]['result'], checks[0]['passes']),
                         ('agreed', ['vocals', 'wider_vocals', 'original']))
        self.assertEqual(rows[1]['text'], 'Выбросили тетрадь')
        self.assertEqual(rows[::2], self.segments[::2])
        self.assertEqual([(w['start'], w['end']) for w in rows[1]['words']], [(a, b) for _, a, b in BASE])

    def test_other_readings_must_still_agree(self):
        rows, checks = self.check(wide=[('Добросили', 4.665, 5.269), WIDE[1]])
        self.assertEqual(rows, self.segments)
        self.assertEqual(checks[0]['result'], 'no_consensus')

    def test_overlap_in_the_base_is_never_read(self):
        rows, checks = self.check(base=[('Отбросили,', 4.639, 5.278), BASE[1]])
        self.assertIs(rows, self.segments)
        self.assertEqual(checks, [])
        self.read.assert_not_called()
        self.mix.assert_not_called()

    def test_up_to_two_frames_after_punctuation(self):
        for text, end in (('Выбросили,', 5.308), ('Выбросили.', 5.308), ('Выбросили,', 5.348)):
            with self.subTest(text, end=end):
                word, reason = self.heard([(text, 4.668, end), NEAR[1]])
                self.assertIsNone(reason)
                self.assertEqual(word['text'].strip(), text)

    def test_any_other_overlap_is_refused(self):
        third = ('вчера', 5.658, 6.)
        for name, words, known in (
                ('three frames', [('Выбросили,', 4.668, 5.388), NEAR[1]], BASE),
                ('no punctuation', [('Выбросили', 4.668, 5.308), NEAR[1]], BASE),
                ('second word ends inside the first', [NEAR[0], ('тетрадь', 5.248, 5.304)],
                 [BASE[0], ('тетрадь', 5.238, 5.5)]),
                ('both words start together', [('Выбросили,', 5.1, 5.17), ('тетрадь', 5.1, 5.5)],
                 [('Отбросили', 5., 5.06), ('тетрадь', 5.06, 5.5)]),
                ('later words', [WIDE[0], ('тетрадь,', 5.269, 5.708), ('вчера', 5.688, 6.)], BASE+[third])):
            with self.subTest(name):
                self.assertEqual(self.heard(words, known), (None, 'timing'))

    def test_gap_readings_stay_strict(self):
        self.assertIsNotNone(review._gap_reading([line(WIDE, 4., .9)], 2.))
        self.assertIsNone(review._gap_reading([line(NEAR, 4., .9)], 2.))


if __name__ == '__main__':
    unittest.main()
