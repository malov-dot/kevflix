"""A word broken off at the start of a number over 999 is completed only when that number begins with its scale."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review


ORIGIN = 40.
KNOWN = [('Новый', 8., 8.5), ('театр', 8.6, 9.1), ('вмещает', 9.2, 9.7)]


def line(words, offset=0.):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=review.WORD_PROBABILITY) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


def spoken(text, shift=0.):
    return [(w, 9.75+.35*i+shift, 10.05+.35*i+shift) for i, w in enumerate(text.split())]


class TailScale(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*16, 2), dtype='float32')
        self.audio[48000*8:round(48000*11.45)] = .04
        self.turns = [dict(start=47.9, end=51.5, speaker='A')]
        self.lead = Mock(return_value=True)

    def check(self, broken, vocals, mix=None, closer=None, known=KNOWN):
        """Each reading is the text heard from the broken word on, or its timed words."""
        def rows(heard, a, b):
            words = known+(spoken(heard) if isinstance(heard, str) else heard)
            return [line([w for w in words if a <= w[1] and w[2] <= b], a)]
        self.segments = [line(known+[(broken, 9.75, 9.95)])]
        cuts = iter((vocals, vocals if closer is None else closer))
        self.reread = Mock(side_effect=lambda a, b, numbers: rows(next(cuts), a, b))
        self.original = Mock(side_effect=lambda audio, rate, a, b, *args, **options:
                             rows(vocals if mix is None else mix, a, b))
        with patch.object(review, '_original', self.original), \
                patch.object(review, '_refusal', return_value=None):
            return review.recover_tail(self.segments, self.turns, ORIGIN, ORIGIN, ORIGIN+16, 16., self.reread,
                                       self.audio, self.audio, 48000, None, None, self.lead)

    def unchanged(self, result, *readings, **options):
        rows, (record,) = self.check(*readings, **options)
        self.assertIs(rows, self.segments)
        self.assertEqual((record['result'], record['adopted']), (result, False))

    def test_three_readings_complete_a_number_over_999(self):
        text = 'тысячу двести мест'
        rows, (record,) = self.check('ты...', text, spoken(text, .04), spoken(text, -.04))
        self.assertEqual(rows[0]['text'], 'Новый театр вмещает тысячу двести мест...')
        self.assertEqual(rows[0]['words'][:3], self.segments[0]['words'][:3])
        self.assertAlmostEqual(rows[0]['end'], 10.75)
        self.assertEqual((record['adopted'], record['added']), (True, 2))
        self.assertEqual(record['passes'], ['vocals', 'original', 'closer_vocals'])

    def test_each_scale_in_both_cases(self):
        for broken, text in (('ты...', 'тысяча двести сорок пять мест'), ('ты...', 'тысячу одну ночь'),
                             ('ты...', 'тысяча пятьдесят мест'), ('ты...', 'тысячи двухсот сорока мест'),
                             ('мил...', 'миллион двести мест'), ('мил...', 'миллиона трёхсот мест'),
                             ('мил...', 'миллиард пятнадцать мест'), ('мил...', 'миллиарда ста мест')):
            with self.subTest(text):
                rows, _ = self.check(broken, text)
                self.assertEqual(rows[0]['text'], f'Новый театр вмещает {text}...')

    def test_only_a_whole_number_in_one_case_with_its_noun(self):
        for broken, text in (('ты...', 'тысячу мест'), ('ты...', 'тысячу двести'), ('ты...', 'тысячу двести и'),
                             ('ты...', 'тысячи двести мест'), ('ты...', 'тысячу двухсот мест'),
                             ('ты...', 'тысяча одну ночь'), ('ты...', 'тысяч двести мест'),
                             ('ты...', 'тысячу пять двести мест'), ('ты...', 'тысячу двести тысяч мест'),
                             ('ты...', 'тысячу. двести мест'), ('ты...', 'тысячу 200 мест'),
                             ('ты...', 'тысячу двести ме...'), ('мил...', 'миллиона двести мест'),
                             ('мил...', 'миллионов двухсот мест')):
            with self.subTest(text):
                self.unchanged('protected_word', broken, text)
                self.original.assert_not_called()

    def test_a_number_before_the_scale_is_not_used(self):
        self.unchanged('protected_word', 'дв...', 'двадцать тысяч мест')
        self.unchanged('protected_word', 'дв...', 'двадцать одну тысячу двести мест')
        for before, broken, text in (('одну', 'ты...', 'тысячу двести мест'), ('две', 'ты...', 'тысячи двухсот мест'),
                                     ('полтора', 'мил...', 'миллиона двухсот мест')):
            with self.subTest(before):
                self.unchanged('protected_word', broken, text, known=KNOWN[:2]+[(before, 9.2, 9.7)])
                self.original.assert_not_called()

    def test_every_reading_must_repeat_all_of_it(self):
        text = 'тысячу двести мест'
        for other in ('тысячу триста мест', 'тысяча двести мест', 'тысячу двести места',
                      spoken(text)[:2]+[('мест', 10.75, 11.05)]):
            with self.subTest(other):
                self.unchanged('no_consensus', 'ты...', text, other)
                self.assertEqual(self.reread.call_count, 1)
        self.unchanged('not_corroborated', 'ты...', text, text, 'тысячу триста мест')
        self.unchanged('protected_word', 'ты...', text, text, 'тысячу двести')
        self.lead.side_effect = [True, True, False]
        self.unchanged('low_lead', 'ты...', text)


if __name__ == '__main__':
    unittest.main()
