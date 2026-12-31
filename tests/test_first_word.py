"""A long first word whose beginning was clipped."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review
from relay.process import Cancelled


HEARD = [('Отбросила', 3., 3.6), ('тетрадь', 3.7, 4.3)]
SPOKEN = [('Выбросила', 2.9, 3.6), ('тетрадь', 3.7, 4.3)]
TURN = dict(start=22.82, end=24.05, speaker='A')


def line(words, offset=0., probability=review.WORD_PROBABILITY, **extra):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=probability) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words),
                words=tokens, **extra)


class FirstWord(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*8, 2), dtype='float32')
        self.audio[round(48000*2.82):round(48000*4.05)] = .04
        self.segments = [line([('здесь', .5, 1.)]), line(HEARD), line([('теперь', 6.5, 7.)])]
        self.turns = [TURN]
        self.lead = Mock(return_value=True)
        self.refusal = None
        self.read = Mock(side_effect=lambda a, b, numbers: [line(SPOKEN, a)])
        self.mix = Mock(side_effect=lambda audio, rate, a, b, folder, client: [line(SPOKEN, a)])

    def check(self):
        with patch.object(review, '_original', self.mix), \
                patch.object(review, '_refusal', return_value=self.refusal):
            return review.recover_first_word(self.segments, self.turns, 20., 20., 28., 8., self.read,
                                             self.audio, self.audio, 48000, None, None, self.lead)

    def kept(self, result, calls):
        rows, checks = self.check()
        self.assertEqual(rows, self.segments)
        self.assertEqual(checks[0]['result'], result)
        self.assertFalse(checks[0]['adopted'])
        self.assertEqual(self.read.call_count + self.mix.call_count, calls)

    def test_unanimous_readings_correct_only_the_first_word(self):
        rows, checks = self.check()
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Выбросила тетрадь', 'теперь'])
        self.assertEqual(rows[::2], self.segments[::2])
        for key in ('start', 'end'):
            self.assertEqual(rows[1][key], self.segments[1][key])
            self.assertEqual([w[key] for w in rows[1]['words']], [w[key] for w in self.segments[1]['words']])
        self.assertEqual(self.segments[1]['text'], 'Отбросила тетрадь')
        self.assertEqual((checks[0]['result'], checks[0]['before'], checks[0]['after']),
                         ('agreed', 'отбросила', 'выбросила'))
        self.assertEqual(checks[0]['passes'], ['vocals', 'wider_vocals', 'original'])
        self.assertEqual(self.lead.call_count, 3)
        narrow, wide = [c.args[:2] for c in self.read.call_args_list]
        np.testing.assert_allclose(narrow, (2.75, 4.55))
        np.testing.assert_allclose(wide, (2.3, 5.))

    def test_punctuation_of_the_first_reading_stays(self):
        spoken = [('Выбросили.', 2.9, 3.6), SPOKEN[1]]
        self.segments[1] = line([('Отбросили,', 3., 3.6), HEARD[1]])
        self.read.side_effect = lambda a, b, numbers: [line(spoken[:1], a), line(spoken[1:], a)]
        self.mix.side_effect = lambda audio, rate, a, b, folder, client: [line(spoken, a)]
        self.assertEqual(self.check()[0][1]['text'], 'Выбросили, тетрадь')

    def test_first_reading_can_refuse_alone(self):
        for result, words, options in (
                ('unchanged', HEARD, {}),
                ('nothing_heard', None, {}),
                ('word_count', SPOKEN+[('вчера', 4.35, 4.6)], {}),
                ('other_words_changed', [SPOKEN[0], ('тетради', 3.7, 4.3)], {}),
                ('timing', [SPOKEN[0], ('тетрадь', 3.9, 4.5)], {}),
                ('timing', [('Выбросила', 3.3, 3.6), SPOKEN[1]], {}),
                ('protected_word', [('Небросила', 2.9, 3.6), SPOKEN[1]], {}),
                ('unclear_reading', SPOKEN, dict(singing=True)),
                ('recognizer_unavailable', SPOKEN, dict(probability=.8))):
            with self.subTest(result, words=words):
                self.read.reset_mock()
                self.read.side_effect = lambda a, b, numbers: [line(words, a, **options)] if words else []
                self.kept(result, 1)

    def test_every_reading_must_agree(self):
        other = [('Добросила', 2.9, 3.6), SPOKEN[1]]
        self.mix.side_effect = lambda audio, rate, a, b, folder, client: [line(other, a)]
        self.kept('no_consensus', 3)
        self.read.reset_mock()
        self.mix.reset_mock()
        self.read.side_effect = lambda a, b, numbers: [line(SPOKEN if a > 2.5 else other, a)]
        self.kept('no_consensus', 2)
        self.mix.assert_not_called()

    def test_which_words_may_change(self):
        for before, after, names, result in (
                ('Отбросила', 'Выбросила', (), None),
                ('Отбросила', 'Разогнала', (), 'not_similar'),
                ('Выбросила', 'Бросила', (), 'not_similar'),        # only lost its beginning
                ('Известно', 'Неизвестно', (), 'protected_word'),
                ('Пятнадцать', 'Двенадцать', (), 'protected_word'),
                ('Наталия,', 'Виталия,', (), 'possible_name'),
                ('Наталия', 'Виталия', {'виталия'}, 'possible_name')):
            with self.subTest(before, after=after):
                self.assertEqual(review._first_refusal(dict(text=before), dict(text=after), set(names)), result)

    def test_a_name_beside_the_word_costs_nothing(self):
        self.segments[1] = line([HEARD[0], ('Тетрадь', 3.7, 4.3)])
        self.kept('possible_name', 0)

    def test_songs_are_refused_before_any_call(self):
        self.refusal = 'sustained_pitch'
        self.kept('sustained_pitch', 0)

    def test_only_spare_lead_pays(self):
        self.lead.return_value = False
        self.kept('low_lead', 0)
        self.lead.side_effect = [True, True, False]
        self.kept('low_lead', 2)

    def test_other_replies_are_never_read(self):
        near = line([('раньше', 2.1, 2.5)])
        for name, segment, turns, before in (
                ('voice starts with the word', None, [dict(TURN, start=22.98)], None),
                ('voice starts long before', None, [dict(TURN, start=22.5)], None),
                ('voice goes on', None, [dict(TURN, end=24.8)], None),
                ('last word outside the voice', None, [dict(TURN, end=23.65)], None),
                ('two speakers', None, [TURN, dict(start=23.5, end=24., speaker='B')], None),
                ('no quiet before', None, None, near),
                ('one word', line(HEARD[:1]), None, None),
                ('five words', line(HEARD[:1]+[('а', 3.6+.1*n, 3.7+.1*n) for n in range(4)]), None, None),
                ('short first word', line([('Бросил', 3., 3.6), HEARD[1]]), None, None),
                ('negation', line([('Небросила', 3., 3.6), HEARD[1]]), None, None),
                ('singing', line(HEARD, singing=True), None, None),
                ('already corrected', line(HEARD, recognition_pass='source-crosscheck'), None, None)):
            with self.subTest(name):
                self.segments = [before or line([('здесь', .5, 1.)]), segment or line(HEARD)]
                self.turns = turns or [TURN]
                rows, checks = self.check()
                self.assertIs(rows, self.segments)
                self.assertEqual(checks, [])
        self.read.assert_not_called()
        self.mix.assert_not_called()

    def test_one_reply_per_window(self):
        later = [(w, a+2.6, b+2.6) for w, a, b in HEARD]
        self.segments[2] = line(later)
        self.turns = [TURN, dict(start=25.48, end=26.7, speaker='A')]
        rows, checks = self.check()
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Выбросила тетрадь', 'Отбросила тетрадь'])
        self.assertEqual((len(checks), checks[0]['candidates']), (1, 2))

    def test_cancel_wins_but_a_failed_reading_is_optional(self):
        self.read.side_effect = RuntimeError('example')
        self.kept('error', 1)
        self.read.side_effect = Cancelled('stop')
        with self.assertRaises(Cancelled):
            self.check()


if __name__ == '__main__':
    unittest.main()
