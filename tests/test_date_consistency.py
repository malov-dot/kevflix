import unittest
from unittest.mock import patch

from relay import actor_pipeline, dialogue_review as review

MONTHS = list(zip('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split(),
                  'January February March April May June July August September October November December'.split()))


class DateRepairTests(unittest.TestCase):
    def test_every_wrong_month_in_every_date_form(self):
        for name, right in MONTHS:
            source = f'Мы встретимся 21 {name}.'
            for _, wrong in MONTHS:
                for form in ('{} 21', '{} 21st', '{} the 21st', '{} twenty-first', '21 {}', '21st {}',
                             'the 21st of {}', 'the twenty-first of {}'):
                    with self.subTest(right=right, wrong=wrong, form=form):
                        line = "We'll meet on " + form + ', 2025.'
                        self.assertEqual(review.repair_months(source, line.format(wrong)), line.format(right))

    def test_russian_numerals(self):
        for day, numeral in ((5, '5'), (5, '5-го'), (5, 'пятого'), (3, 'третье'), (4, 'четвёртого'), (15, 'пятнадцатого'),
                             (20, 'двадцатое'), (25, 'двадцать пятого'), (30, 'тридцатого'), (31, 'тридцать первого')):
            with self.subTest(numeral=numeral):
                self.assertEqual(review.repair_months(f'Это было {numeral} мая.', f'It was March {day}.'), f'It was May {day}.')

    def test_article_agrees_with_the_restored_month(self):
        self.assertEqual(review.repair_months('Рейс 5 апреля.', 'A March 5 flight.'), 'An April 5 flight.')
        self.assertEqual(review.repair_months('Билет на 5 мая.', 'I have an August 5 ticket.'), 'I have a May 5 ticket.')
        self.assertEqual(review.repair_months('Рейс 8 апреля.', 'An 8 March flight.'), 'An 8 April flight.')

    def test_only_the_date_changes(self):
        self.assertEqual(review.repair_months('Можно прийти 5 июня?', 'May I march in on March 5?'), 'May I march in on June 5?')
        self.assertEqual(review.repair_months('С 5 мая по 10 июня.', 'From March 5 to June 10.'), 'From May 5 to June 10.')
        self.assertEqual(review.repair_months('5 мая? Да, 5 мая.', 'March 5? Yes, March 5.'), 'May 5? Yes, May 5.')

    def test_ambiguous_or_invalid_dates_are_left_alone(self):
        for source, english in (
                ('Мы уедем 5 мая.', "We'll leave on March 6."),              # another day
                ('Мы уедем в мае.', "We'll leave in March."),                # no day
                ('Не 5 марта, а 5 мая.', 'Not March 5, but March 5.'),       # one day, two months
                ('5 апреля или мая.', 'April or May 5.'),                    # a month without its own day
                ('31 апреля.', 'March 31.'),                                 # no such date
                ('5-10 мая.', 'March 10.'),                                  # a range
                ('Сорок пятого мая.', 'March 5.'),                           # not a day of the month
                ('Мы уедем 5 мая.', 'March 5 or April 5.'),                  # two answers for one day
                ('Мы уедем 5 мая.', 'At 5 March 7.'),                        # a day on both sides
                ('Мы уедем 5 мая.', 'March 5:30.'),
                ('Мы уедем 5 мая.', 'March 5-10.'),
                ('Там было 5 человек.', 'March 5.')):
            with self.subTest(source=source, english=english):
                self.assertEqual(review.repair_months(source, english), english)

    def test_rows_are_repaired_in_place_for_russian_only(self):
        sources = {1: dict(text='Уезжаем 5 мая.', language='ru'), 2: dict(text='Уезжаем 5 мая.', language='bg'),
                   3: dict(text='Уезжаем 5 мая.', language='rus')}
        rows = [dict(id=i, english=english, translation='first')
                for i, english in ((1, 'We leave March 5.'), (2, 'We leave March 5.'), (3, 'We leave May 5.'))]
        self.assertEqual(review.repair_dates(sources, rows), {1: 'We leave March 5.'})
        self.assertEqual([row['english'] for row in rows], ['We leave May 5.', 'We leave March 5.', 'We leave May 5.'])
        self.assertEqual(review.repair_dates(sources, rows), {})


class DatePathTests(unittest.TestCase):
    def setUp(self):
        # Only the date handling is under test here.
        checks = patch.multiple(actor_pipeline.russian, problem=lambda *a: None, says_more=lambda *a: False,
                                lost_detail=lambda *a: False, short_question=lambda source, english, shorter: shorter)
        checks.start()
        self.addCleanup(checks.stop)

    def test_shorter_wording_cannot_change_the_month(self):
        # Used by both the preparation and the render-time shortening.
        source, full = 'Уезжаем с детьми 5 мая.', 'May 5th we are leaving with the children.'
        self.assertEqual(actor_pipeline.shorter_russian(source, full, 'March 5th we leave with the children.'),
                         'May 5th we leave with the children.')

    def test_shorter_wording_is_refused_when_the_date_cannot_be_restored(self):
        source, full = 'Уезжаем с детьми 5 мая.', 'May 5th we are leaving with the children.'
        self.assertIsNone(actor_pipeline.shorter_russian(source, full, 'Mar 5th we leave with the children.'))
        self.assertTrue(review.drops_setup(source, full, 'March 5th we leave.'))
        self.assertFalse(review.drops_setup(source, full, 'We leave on the fifth of May.'))

    def test_timed_lengthening_never_rewords_russian(self):
        rows = [dict(id=1, english='May 5.', translation='first')]
        self.assertEqual(actor_pipeline.ActorPipeline._timed_translations(
            None, None, {1: dict(text='5 мая.', language='ru')}, rows, {1: 10.}), {})
        self.assertEqual(rows[0]['english'], 'May 5.')

    def test_display_only_translation(self):
        report = {}
        actor_pipeline.translate_original_dialogue([], [dict(id=1, text='Уезжаем 5 мая.', language='ru')], [], None, report,
                                                   batched={1: ('We leave on March 5.', 'first')})
        self.assertEqual(report, {'original_dialogue_english': {1: 'We leave on May 5.'}})


if __name__ == '__main__':
    unittest.main()
