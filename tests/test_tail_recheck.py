"""A line that breaks off inside its last word is completed only by two agreeing readings of the same voice."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review
from relay.process import Cancelled


ORIGIN = 40.
KNOWN = [('Вечером', 8., 8.5), ('соседка', 8.6, 9.1), ('купила', 9.2, 9.7)]
BROKEN = ('бол...', 9.75, 10.05)
FULL = ('большие', 9.75, 10.3)
NEW = [('две', 10.4, 10.6), ('коробки', 10.7, 11.3)]
AND = ('и', 11.35, 11.45)


def line(words, offset=0., probability=review.WORD_PROBABILITY):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=probability) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class TailRecheck(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*16, 2), dtype='float32')
        self.audio[48000*8:round(48000*11.45)] = .04
        self.segments = [line([('Привет.', 5., 5.6)]), line(KNOWN+[BROKEN]), line([('Спасибо.', 14., 14.6)])]
        self.turns = [dict(start=44.9, end=45.7, speaker='B'), dict(start=47.9, end=51.5, speaker='A'),
                      dict(start=53.9, end=54.7, speaker='B')]
        self.lead = Mock(return_value=True)
        self.probability = review.WORD_PROBABILITY

    def check(self, vocals=(), mix=()):
        def rows(words, a, b):
            words = [w for w in words if a <= w[1] and w[2] <= b]
            return [line(words, a, self.probability)] if words else []
        self.reread = Mock(side_effect=lambda a, b, numbers: rows(vocals, a, b))
        self.original = Mock(side_effect=lambda audio, rate, a, b, *args, **options: rows(mix, a, b))
        with patch.object(review, '_original', self.original), \
                patch.object(review, '_refusal', return_value=None):
            return review.recover_tail(self.segments, self.turns, ORIGIN, ORIGIN, ORIGIN+16, 16., self.reread,
                                       self.audio, self.audio, 48000, None, None, self.lead)

    def unchanged(self, result, vocals, mix=None):
        rows, (record,) = self.check(vocals, vocals if mix is None else mix)
        self.assertIs(rows, self.segments)
        self.assertEqual((record['result'], record['adopted']), (result, False))

    def no_candidate(self):
        rows, records = self.check()
        self.assertIs(rows, self.segments)
        self.assertEqual(records, [])
        self.reread.assert_not_called()

    def test_both_readings_complete_the_line(self):
        rows, (record,) = self.check(KNOWN+[FULL]+NEW+[AND], KNOWN+[FULL]+NEW+[('она', 11.35, 11.45)])
        self.assertEqual(rows[1]['text'], 'Вечером соседка купила большие две коробки...')
        self.assertEqual(rows[1]['words'][:3], self.segments[1]['words'][:3])
        for word, (_, start, end) in zip(rows[1]['words'][3:], [FULL]+NEW):
            self.assertAlmostEqual(word['start'], start)
            self.assertAlmostEqual(word['end'], end)
        self.assertEqual(rows[1]['end'], rows[1]['words'][-1]['end'])
        self.assertEqual((rows[0], rows[2]), (self.segments[0], self.segments[2]))
        self.assertEqual((record['adopted'], record['added']), (True, 2))
        (a, b, numbers), _ = self.reread.call_args
        self.assertAlmostEqual(a, 2.75)
        self.assertAlmostEqual(b, 12.35)
        self.assertTrue(numbers)
        self.assertEqual(self.original.call_args.kwargs, dict(spoken_numbers=True))

    def test_an_agreed_conjunction_is_not_left_dangling(self):
        rows, _ = self.check(KNOWN+[FULL]+NEW+[AND], KNOWN+[FULL]+NEW+[AND])
        self.assertEqual(rows[1]['words'][-1]['text'], ' коробки...')

    def test_disagreement_is_left_out(self):
        late = [NEW[0], ('коробки', 11., 11.6)]
        for mix, text in (([NEW[0], ('корзины', 10.7, 11.3)], 'большие две...'), (late, 'большие две...'),
                          ([('три', 10.4, 10.6), NEW[1]], 'большие...')):
            with self.subTest(mix):
                rows, _ = self.check(KNOWN+[FULL]+NEW, KNOWN+[FULL]+mix)
                self.assertEqual(rows[1]['text'], 'Вечером соседка купила '+text)

    def test_part_of_a_number_is_not_kept(self):
        forty = ('сорок', 10.4, 10.7)
        rows, _ = self.check(KNOWN+[FULL, forty, ('два', 10.8, 11.1)], KNOWN+[FULL, forty, ('три', 10.8, 11.1)])
        self.assertEqual(rows[1]['text'], 'Вечером соседка купила большие...')

    def test_doubt_keeps_the_line(self):
        full = KNOWN+[FULL]+NEW
        other = KNOWN[:2]+[('купит', 9.2, 9.7), FULL]+NEW
        moved = KNOWN[:2]+[('купила', 8.8, 9.3), FULL]+NEW
        self.unchanged('anchors_changed', other)
        self.unchanged('anchors_changed', full, moved)
        self.unchanged('not_completed', KNOWN+[('малые', 9.75, 10.3)]+NEW)
        self.unchanged('not_completed', KNOWN+[('бол', 9.75, 10.05)]+NEW)
        self.unchanged('no_consensus', full, KNOWN+[('больные', 9.75, 10.3)]+NEW)
        self.unchanged('nothing_heard', full, [])
        self.unchanged('repetition', KNOWN+[FULL, ('соседка', 10.4, 10.8), ('купила', 10.9, 11.3)])
        self.probability -= .01
        self.unchanged('recognizer_unavailable', full)

    def test_existing_words_never_become_a_number_or_negation(self):
        for broken, whole in (('пят...', 'пять'), ('бе...', 'безопасные')):
            with self.subTest(whole):
                self.segments[1] = line(KNOWN+[(broken, 9.75, 10.05)])
                self.unchanged('protected_word', KNOWN+[(whole, 9.75, 10.3)]+NEW)
        for broken in ('не...', 'сто...'):
            with self.subTest(broken):
                self.segments[1] = line(KNOWN+[(broken, 9.75, 10.05)])
                self.no_candidate()

    def test_ordinary_ends_and_other_speakers_are_not_checked(self):
        turns, segments = self.turns, self.segments
        for case in (turns[:1]+[dict(turns[1], end=50.3)]+turns[2:],
                     turns+[dict(start=51., end=52., speaker='B')],
                     [dict(turns[1], start=49.5)], []):
            with self.subTest(case):
                self.turns = case
                self.no_candidate()
        self.turns = turns
        for case in ([line(KNOWN+[('бол.', 9.75, 10.05)])], [line(KNOWN[2:]+[BROKEN])],
                     [segments[1], line([('Да.', 10.3, 10.6)])], [dict(segments[1], unclear=True)]):
            with self.subTest(case):
                self.segments = case
                self.no_candidate()

    def test_silence_and_missing_lead_need_no_reading(self):
        self.lead.return_value = False
        self.unchanged('low_lead', KNOWN+[FULL]+NEW)
        self.reread.assert_not_called()
        self.lead.return_value = True
        self.audio[round(48000*10.05):] = 0
        self.unchanged('no_voice', KNOWN+[FULL]+NEW)
        self.reread.assert_not_called()

    def test_failed_reading_keeps_the_line_but_cancellation_wins(self):
        for error in (RuntimeError(), Cancelled()):
            reread = Mock(side_effect=error)
            def run():
                return review.recover_tail(self.segments, self.turns, ORIGIN, ORIGIN, ORIGIN+16, 16., reread,
                                           self.audio, self.audio, 48000, None, None, self.lead)
            if isinstance(error, Cancelled):
                self.assertRaises(Cancelled, run)
            else:
                rows, (record,) = run()
                self.assertIs(rows, self.segments)
                self.assertEqual(record['result'], 'error')


if __name__ == '__main__':
    unittest.main()
