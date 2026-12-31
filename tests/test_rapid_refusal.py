"""CPU-only checks that the rapid pass never reopens a line already judged by voice."""
from unittest import TestCase
from unittest.mock import Mock

from relay import russian_corrections as corrections


def turn(start, end):
    return dict(speaker='A', start=start, end=end)


def line(text, *spans):
    words = [dict(text=' '+w, start=a, end=b, probability=.9) for w, (a, b) in zip(text.split(), spans)]
    return dict(id='cue', start=spans[0][0], end=spans[-1][1], text=text, words=words,
                language='ru', basis='audio')


class RapidRefusal(TestCase):
    def setUp(self):
        # An imperative and its reply: compared by the unmarked pass.
        self.answer = line('верни свои вещи не вернём ничего',
                           (1, 1.6), (1.6, 2.1), (2.1, 2.5), (2.7, 2.9), (2.9, 3.5), (3.5, 4.3))
        # Nothing here interests the unmarked pass unless a turn starts at a pause.
        self.plain = line('все ждут тебя дома очень долго',
                          (1, 1.6), (1.6, 2.4), (2.6, 3.2), (3.2, 3.6), (3.8, 4.4), (4.4, 5.2))
        self.whole = [turn(.8, 5.3)]

    def split(self, cue, turns, compare, pitch=None):
        self.compare = compare
        # A clear register change at the first pause of either line.
        self.pitch = pitch or Mock(side_effect=lambda start, end: 120. if end <= 2.55 else 220.)
        return corrections.split_exchanges([cue], [], (), 0., window=(0., 10., 11.),
                                           compare=self.compare, turns=turns, pitch=self.pitch)

    def test_refused_line_is_not_compared_again(self):
        for scores in ((.22, .45), (.5,), (None,)):
            with self.subTest(scores=scores):
                # The spare low scores would let the rapid pass split the line.
                rows = self.split(self.answer, self.whole, Mock(side_effect=[*scores, .1, .1]))
                self.assertEqual(rows, [self.answer])
                self.assertEqual(self.compare.call_count, len(scores))
                self.pitch.assert_not_called()
        self.assertEqual(corrections._rapid_break(self.answer, self.answer['words'], Mock(return_value=.1),
                                                  self.whole, self.pitch), 3)

    def test_ambiguous_line_is_not_compared_again(self):
        turns = [turn(.8, 2.45), turn(2.6, 3.65), turn(3.8, 5.3)]
        self.assertEqual(self.split(self.plain, turns, Mock(return_value=.1)), [self.plain])
        self.assertEqual(self.compare.call_count, 4)
        self.pitch.assert_not_called()

    def test_line_not_yet_compared_still_reaches_the_rapid_pass(self):
        rows = self.split(self.plain, self.whole, Mock(return_value=.1))
        self.assertEqual([r['text'] for r in rows], ['все ждут', 'тебя дома очень долго'])
        self.assertEqual(self.compare.call_count, 2)

    def test_unusable_pitch_is_no_evidence(self):
        short = line('сегодня почему вы так решили', (1, 1.7), (1.96, 2.3), (2.3, 2.7), (2.7, 3), (3, 3.7))
        for value in (None, float('nan'), float('inf'), True, '150', [150.], object(), Mock(), 10**400):
            for cue in (self.plain, short):
                with self.subTest(value=type(value).__name__, cue=cue['text']):
                    rows = self.split(cue, self.whole, Mock(return_value=.1), Mock(return_value=value))
                    self.assertEqual(rows, [cue])
                    self.pitch.assert_called()
                    self.compare.assert_not_called()

    def test_unusable_score_leaves_the_line_whole(self):
        for value in (None, float('nan'), False, '0.1', [.1], object(), Mock()):
            for cue in (self.answer, self.plain):
                with self.subTest(value=type(value).__name__, cue=cue['text']):
                    self.assertEqual(self.split(cue, self.whole, Mock(return_value=value)), [cue])
                    self.assertEqual(self.compare.call_count, 1)
