"""A word broken off at the start of a number is completed only by three readings of the whole number and its noun."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review
from relay.process import Cancelled


ORIGIN = 40.
KNOWN = [('Вечером', 8., 8.5), ('соседка', 8.6, 9.1), ('купила', 9.2, 9.7)]
BROKEN = ('дв...', 9.75, 9.95)
TWENTY = ('двадцать', 9.75, 10.2)
FIVE = ('пять', 10.25, 10.5)
NOUN = ('коробок', 10.6, 11.1)
NUMBER = [TWENTY, FIVE, NOUN]


def line(words, offset=0.):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=review.WORD_PROBABILITY) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class TailNumber(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*16, 2), dtype='float32')
        self.audio[48000*8:round(48000*11.45)] = .04
        self.segments = [line(KNOWN+[BROKEN])]
        self.turns = [dict(start=47.9, end=51.5, speaker='A')]
        self.lead = Mock(return_value=True)

    def check(self, vocals=(), mix=None, closer=None):
        def rows(words, a, b):
            if isinstance(words, Exception):
                raise words
            words = [w for w in words if a <= w[1] and w[2] <= b]
            return [line(words, a)] if words else []
        cuts = iter((vocals, vocals if closer is None else closer))
        self.reread = Mock(side_effect=lambda a, b, numbers: rows(next(cuts), a, b))
        self.original = Mock(side_effect=lambda audio, rate, a, b, *args, **options:
                             rows(vocals if mix is None else mix, a, b))
        seconds = len(self.audio)/48000
        with patch.object(review, '_original', self.original), \
                patch.object(review, '_refusal', return_value=None):
            return review.recover_tail(self.segments, self.turns, ORIGIN, ORIGIN, ORIGIN+seconds, seconds, self.reread,
                                       self.audio, self.audio, 48000, None, None, self.lead)

    def unchanged(self, result, *readings):
        rows, (record,) = self.check(*readings)
        self.assertIs(rows, self.segments)
        self.assertEqual((record['result'], record['adopted']), (result, False))

    def test_three_readings_complete_the_number(self):
        rows, (record,) = self.check(KNOWN+NUMBER)
        self.assertEqual(rows[0]['text'], 'Вечером соседка купила двадцать пять коробок...')
        self.assertEqual(rows[0]['words'][:3], self.segments[0]['words'][:3])
        self.assertEqual((record['adopted'], record['added']), (True, 2))
        self.assertEqual(record['passes'], ['vocals', 'original', 'closer_vocals'])
        self.assertTrue(all(call.args[2] is True for call in self.reread.call_args_list))
        self.assertEqual(self.original.call_args.kwargs, dict(spoken_numbers=True))
        self.assertEqual(self.lead.call_count, 3)

    def test_the_third_cut_is_closer_and_keeps_both_known_words(self):
        self.audio = np.zeros((48000*22, 2), dtype='float32')
        self.audio[48000*16:round(48000*20.1)] = .04
        known = [('соседка', 17.026, 17.5), ('купила', 17.626, 17.84)]
        self.segments = [line(known+[('дв...', 17.866, 18.05)])]
        self.turns = [dict(start=56.9, end=60.125, speaker='A')]
        rows, (record,) = self.check(known+[('двадцать', 17.866, 18.4), ('пять', 18.45, 18.8), ('коробок', 18.9, 19.5)])
        self.assertEqual(rows[0]['text'], 'соседка купила двадцать пять коробок...')
        self.assertEqual(record['closer'], [16.6, 20.6])
        for edge in record['closer']:
            self.assertAlmostEqual(edge/.04, round(edge/.04))
        wide, close = (call.args for call in self.reread.call_args_list)
        self.assertLess(wide[0], close[0])
        self.assertGreater(wide[1], close[1])

    def test_first_two_readings_must_agree_on_all_of_it(self):
        for mix in ([TWENTY, ('шесть', 10.25, 10.5), NOUN], [TWENTY, FIVE, ('коробки', 10.6, 11.1)],
                    [TWENTY, FIVE, ('коробок', 10.76, 11.26)], [TWENTY, ('коробок', 10.25, 10.5)],
                    [('дважды', 9.75, 10.2), NOUN]):
            with self.subTest(mix):
                self.unchanged('no_consensus', KNOWN+NUMBER, KNOWN+mix)
                self.assertEqual(self.reread.call_count, 1)
        self.unchanged('protected_word', KNOWN+NUMBER, KNOWN+[TWENTY, FIVE])

    def test_third_reading_must_repeat_all_of_it(self):
        full = KNOWN+NUMBER
        for closer, result in ((KNOWN+[TWENTY, ('шесть', 10.25, 10.5), NOUN], 'not_corroborated'),
                               (KNOWN+[TWENTY, FIVE, ('коробки', 10.6, 11.1)], 'not_corroborated'),
                               (KNOWN+[TWENTY, FIVE, ('коробок', 10.76, 11.26)], 'not_corroborated'),
                               (KNOWN+[TWENTY, FIVE], 'protected_word'),
                               (KNOWN+[('25', 9.75, 10.5), NOUN], 'not_completed'),
                               ([('сосед', 8.6, 9.1), KNOWN[2]]+NUMBER, 'anchors_changed'),
                               (KNOWN[2:]+NUMBER, 'anchors_changed'), ([], 'nothing_heard'),
                               (RuntimeError(), 'error')):
            with self.subTest(closer):
                self.unchanged(result, full, full, closer)
        self.assertRaises(Cancelled, self.check, full, full, Cancelled())

    def test_one_recognizer_frame_of_difference_is_agreement(self):
        moved = [(w, a+.04, b+.04) for w, a, b in KNOWN+NUMBER]
        rows, _ = self.check(KNOWN+NUMBER, moved, moved)
        self.assertEqual(rows[0]['text'], 'Вечером соседка купила двадцать пять коробок...')
        self.assertAlmostEqual(rows[0]['end'], NOUN[2])

    def test_nothing_after_the_noun_is_added(self):
        rows, _ = self.check(KNOWN+NUMBER+[('не', 11.15, 11.25), ('яблок', 11.3, 11.45)])
        self.assertEqual(rows[0]['text'], 'Вечером соседка купила двадцать пять коробок...')

    def test_only_one_whole_number_with_its_noun(self):
        for tail in ([TWENTY], [TWENTY, FIVE], [TWENTY, ('и', 10.25, 10.35), NOUN],
                     [TWENTY, ('пятого', 10.25, 10.5), NOUN], [TWENTY, ('тысяч', 10.25, 10.5), NOUN],
                     [TWENTY, ('пятнадцать', 10.25, 10.5), NOUN], [TWENTY, ('25', 10.25, 10.5), NOUN],
                     [('двадцать,', 9.75, 10.2), FIVE, NOUN],[TWENTY, FIVE, ('коро...', 10.6, 11.1)],
                     [TWENTY, FIVE, ('нет', 10.6, 11.1)]):
            with self.subTest(tail):
                self.unchanged('protected_word', KNOWN+tail)
                self.original.assert_not_called()
        rows, _ = self.check(KNOWN+[TWENTY, FIVE, ('недель', 10.6, 11.1)])
        self.assertEqual(rows[0]['words'][-1]['text'], ' недель...')

    def test_known_numbers_and_negations_stay(self):
        for broken in ('два...', 'один...', 'не...'):
            with self.subTest(broken):
                self.segments = [line(KNOWN+[(broken, 9.75, 9.95)])]
                rows, records = self.check(KNOWN+NUMBER)
                self.assertIs(rows, self.segments)
                self.assertEqual(records, [])
                self.reread.assert_not_called()
        self.segments = [line(KNOWN+[('бе...', 9.75, 9.95)])]
        self.unchanged('protected_word', KNOWN+[('без', 9.75, 10.2), FIVE, NOUN])

    def test_third_reading_needs_its_own_lead(self):
        self.lead.side_effect = [True, True, False]
        self.unchanged('low_lead', KNOWN+NUMBER)
        self.assertEqual(self.reread.call_count, 1)


if __name__ == '__main__':
    unittest.main()
