"""The first-word check before playback starts, when no spare lead can pay for it."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review
from relay.process import Cancelled


HEARD = [('Отбросила', 3., 3.6), ('тетрадь', 3.7, 4.3)]
SPOKEN = [('Выбросила', 2.9, 3.6), ('тетрадь', 3.7, 4.3)]
TURN = dict(start=22.82, end=24.05, speaker='A')


def line(words, offset=0., probability=review.WORD_PROBABILITY):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=probability) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class BasicFirstWord(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*8, 2), dtype='float32')
        self.audio[round(48000*2.82):round(48000*4.05)] = .04
        self.segments = [line([('здесь', .5, 1.)]), line(HEARD), line([('теперь', 6.5, 7.)])]
        self.turns = [TURN]
        self.lead = Mock(return_value=False)
        self.options = dict(hold=Mock(return_value=None))
        self.now, self.cost = 100., .2      # a clock that only a reading moves
        self.spoken = SPOKEN
        self.calls = 0

    def heard(self, start):
        self.calls += 1
        self.now += self.cost
        return [line(self.spoken, start)]

    def check(self):
        self.calls = 0
        with patch.object(review, '_original', side_effect=lambda audio, rate, a, b, folder, client: self.heard(a)), \
                patch.object(review, '_refusal', return_value=None), \
                patch.object(review, 'time', SimpleNamespace(monotonic=lambda: self.now)):
            return review.recover_first_word(self.segments, self.turns, 20., 20., 28., 8.,
                                             lambda a, b, numbers: self.heard(a), self.audio, self.audio, 48000,
                                             None, None, self.lead, **self.options)

    def kept(self, result, calls):
        rows, checks = self.check()
        self.assertEqual(rows, self.segments)
        self.assertEqual((checks[0]['result'], checks[0]['adopted'], self.calls), (result, False, calls))
        return checks[0]

    def test_cold_start_corrects_the_word_and_records_the_time(self):
        rows, checks = self.check()
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Выбросила тетрадь', 'теперь'])
        self.assertEqual([(w['start'], w['end']) for w in rows[1]['words']], [(a, b) for _, a, b in HEARD])
        self.assertEqual((checks[0]['result'], checks[0]['basis'], checks[0]['adopted']), ('agreed', 'basic', True))
        self.assertEqual(checks[0]['passes'], ['vocals', 'wider_vocals', 'original'])
        self.assertAlmostEqual(checks[0]['seconds'], .6)
        self.assertEqual(self.options['hold'].call_count, 3)

    def test_the_real_guards_before_any_session_exists(self):
        from relay.actor_pipeline import gap_hold, review_budget
        store, owner = SimpleNamespace(playback_sessions=lambda: []), Mock()
        spare = review_budget(store, 'job', 1, 20., 28., True)
        self.assertFalse(spare())
        self.lead = lambda: spare(.5)
        self.options['hold'] = gap_hold(store, 'job', 1, owner)
        self.assertEqual(self.check()[1][0]['result'], 'agreed')
        self.assertEqual(owner.check.call_count, 3)
        owner.check.side_effect = Cancelled('stop')
        with self.assertRaises(Cancelled):
            self.check()
        self.assertEqual(self.calls, 0)

    def test_seek_or_stall_stops_before_the_next_reading(self):
        for reasons, calls in ((['seek'], 0), ([None, 'stall'], 1), ([None, None, 'resource_wait'], 2)):
            with self.subTest(reasons):
                self.options['hold'] = Mock(side_effect=reasons)
                self.kept(reasons[-1], calls)

    def test_cancel_between_readings_wins(self):
        self.options['hold'] = Mock(side_effect=[None, Cancelled('stop')])
        with self.assertRaises(Cancelled):
            self.check()
        self.assertEqual(self.calls, 1)

    def test_only_the_unspent_part_of_the_basic_check_is_used(self):
        for spent in (review._BASIC_SECONDS-.1, review._BASIC_SECONDS, 60.):
            with self.subTest(spent=spent):
                self.options['spent'] = spent
                check = self.kept('time_limit', 0)
                self.assertLessEqual(check['budget'], .1)
        self.options['spent'] = 0.
        self.cost = review._FIRST_SECONDS/2     # no room for the other two
        self.assertEqual(self.kept('time_limit', 1)['budget'], review._FIRST_SECONDS)

    def test_spare_lead_still_pays_first(self):
        self.lead.return_value = True
        self.options['spent'] = 60.
        checks = self.check()[1]
        self.assertEqual((checks[0]['result'], self.lead.call_count), ('agreed', 3))
        self.assertNotIn('basis', checks[0])

    def test_without_the_basic_check_nothing_is_read(self):
        self.options = {}
        self.kept('low_lead', 0)
        self.segments = self.segments[::2]
        self.assertEqual(self.check(), (self.segments, []))

    def test_only_the_resident_recognizer_is_used(self):
        self.options['checks'] = [dict(kind='acoustic_gap', result='recognizer_unavailable')]
        self.kept('recognizer_unavailable', 0)
        self.options['checks'] = [dict(kind='acoustic_gap', result='agreed')]
        self.segments = [line(HEARD, probability=.8)]
        self.kept('recognizer_unavailable', 0)

    def test_one_reply_per_window(self):
        self.segments[2] = line([(w, a+2.6, b+2.6) for w, a, b in HEARD])
        self.turns = [TURN, dict(start=25.48, end=26.7, speaker='A')]
        rows, checks = self.check()
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Выбросила тетрадь', 'Отбросила тетрадь'])
        self.assertEqual((len(checks), checks[0]['candidates'], self.calls), (1, 2, 3))

    def test_a_window_without_a_candidate_is_recorded(self):
        self.segments = self.segments[::2]
        self.kept('no_candidate', 0)
        self.options['hold'].assert_not_called()

    def test_a_refused_word_ends_the_check(self):
        self.spoken = [('Небросила', 2.9, 3.6), SPOKEN[1]]
        self.kept('protected_word', 1)

    def test_which_words_may_change(self):
        for before, after, names, result in (
                ('Отбросила', 'Выбросила', (), None),
                ('Полезно', 'Бесполезно', (), 'protected_word'),
                ('Бесполезно', 'Неполезно', (), 'protected_word'),
                ('Приятного', 'Неприятного', (), 'protected_word'),
                ('Пятерыми', 'Семерыми', (), 'protected_word'),
                ('Наталией', 'Виталией', {'виталий'}, 'possible_name'),
                ('Отбросила', 'Вы-бросила', (), 'malformed_text'),
                ('Отбросила', '\x42ыбросила', (), 'malformed_text'),    # Latin B
                ('Отбросила', 'Выыыбросила', (), 'malformed_text'),
                ('Отбросила', '2бросила', (), 'malformed_text')):
            with self.subTest(before, after=after):
                self.assertEqual(review._first_refusal(dict(text=before), dict(text=after), set(names)), result)


if __name__ == '__main__':
    unittest.main()
