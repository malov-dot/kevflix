import unittest

from relay import spoken_clock
from relay.language import word_error
from relay.verified_speech import critical_readback_changes


def spoken(source, english):
    found = spoken_clock.convert(source, english)
    return found and found[0]


class Respelling(unittest.TestCase):
    def test_times_the_line_settles(self):
        for source, english, expected in (
                ('Ровно в 17:00.', 'Exactly at 17:00.', 'Exactly at five p.m.'),
                ('Начинаем ровно в 17:00!', 'We start at exactly 17:00!', 'We start at exactly five p.m.!'),
                ('В 17:00 минута молчания.', 'At 17:00, a minute of silence.', 'At five p.m., a minute of silence.'),
                ('Сейчас 17:45.', "It's 17:45.", "It's five forty-five p.m."),
                ('Поезд в 21:05.', 'The train is at 21:05.', 'The train is at nine oh five p.m.'),
                ('Открываемся в 09:00.', 'We open at 09:00.', 'We open at nine a.m.'),
                ('Работаем с 10:00 до 18:30.', 'We work from 10:00 to 18:30.',
                 'We work from ten a.m. to six thirty p.m.')):
            with self.subTest(source=source):
                self.assertEqual(spoken(source, english), expected)

    def test_noon_and_midnight(self):
        for source, english, expected in (
                ('Встреча в 12:00 дня.', 'The meeting is at 12:00.', 'The meeting is at noon.'),
                ('Приходи в 12:30 дня.', 'Come at 12:30.', 'Come at twelve thirty p.m.'),
                ('Ровно в 00:00.', 'Exactly at 00:00.', 'Exactly at midnight.'),
                ('Он позвонил в 00:30.', 'He called at 00:30.', 'He called at twelve thirty a.m.'),
                ('Встреча в 12:00.', 'The meeting is at 12:00.', None),
                ('Встреча в 12:00 ночи.', 'The meeting is at 12:00.', None),
                ('Ночью, в 12:00.', 'At night, at 12:00.', None)):
            with self.subTest(source=source):
                self.assertEqual(spoken(source, english), expected)

    def test_doubtful_numbers_keep_their_digits(self):
        for source, english in (
                ('Встреча в 5:00.', 'The meeting is at 5:00.'),                        # either half of the day
                ('Встреча в 11:00.', 'The meeting is at 11:00.'),
                ('Вечером в 09:00.', 'In the evening at 09:00.'),
                ('Мы победили 21:15.', 'We won 21:15.'),                               # score
                ('Довели счёт до 21:15.', 'They took the score to 21:15.'),
                ('Он пробежал за 17:30.', 'He ran it in 17:30.'),                      # duration
                ('Таймер стоит, осталось до 17:30.', 'The timer runs to 17:30.'),
                ('Евангелие от Иоанна 17:20.', 'The Gospel of John 17:20.'),           # citation
                ('Код 17:20.', 'Code 17:20.'),
                ('Рейс в 17:00-А.', 'The flight is at 17:00-A.'),
                ('Время 17:00:30.', 'The time is 17:00:30.'),
                ('В 25:00.', 'At 25:00.'),
                ('Работаем 17:00-19:00.', 'We work 17:00-19:00.'),
                ('В 17:00.', 'At 18:00.'),                                             # not the same time
                ('В пять вечера.', 'At 17:00.'),
                ('В 17:00.', 'At 5 p.m.'),
                ('В 17:00 или в 5:00.', 'At 17:00 or at 5:00.'),                       # one doubt keeps the line
                ('В 17:00.', 'At 17:00 hours.'),
                ('', ''), (None, None)):
            with self.subTest(source=source):
                self.assertIsNone(spoken_clock.convert(source, english))

    def test_only_russian_rows_change_and_keep_the_translation(self):
        rows = [{'id': 'a', 'english': 'Exactly at 17:00.', 'translation': 'model'},
                {'id': 'b', 'english': 'Exactly at 17:00.', 'translation': 'model'},
                {'id': 'c', 'english': 'Hello.', 'translation': 'model'}]
        sources = {'a': {'text': 'Ровно в 17:00.', 'language': 'ru'}, 'b': {'text': 'Ровно в 17:00.', 'language': 'uk'},
                   'c': {'text': 'Привет.', 'language': 'ru'}}
        before = [dict(row) for row in rows]
        records = spoken_clock.speak(sources, rows)
        self.assertEqual(rows[1:], before[1:])
        self.assertEqual(rows[0]['english'], 'Exactly at five p.m.')
        self.assertEqual(records, {'a': rows[0]['spoken_clock']})
        self.assertEqual(rows[0]['spoken_clock']['translated'], 'Exactly at 17:00.')
        self.assertEqual(rows[0]['spoken_clock']['times'], [{'source': '17:00', 'spoken': 'five p.m.'}])
        self.assertEqual(sources['a']['text'], 'Ровно в 17:00.')

    def test_shorter_translation_is_spelled_the_same_way(self):
        cue = {'text': 'Мы начинаем ровно в 17:00.', 'english': 'We are starting at exactly five p.m.',
               'spoken_clock': {'translated': 'We are starting at exactly 17:00.', 'times': []}}
        self.assertEqual(spoken_clock.translated(cue), 'We are starting at exactly 17:00.')
        self.assertEqual(spoken_clock.shorter(cue, 'We start at 17:00.'), 'We start at five p.m.')
        self.assertIsNone(spoken_clock.shorter(cue, 'Start: 17:00 hours.'))
        self.assertIsNone(spoken_clock.shorter(cue, None))
        plain = {'text': 'Пойдём.', 'english': "Let's go."}
        self.assertEqual(spoken_clock.translated(plain), "Let's go.")
        self.assertEqual(spoken_clock.shorter(plain, 'Go.'), 'Go.')


class Readback(unittest.TestCase):
    def judge(self, source, english, heard):
        """The comparison of ActorPipeline's readback: (word error, critical issues)."""
        line, times = spoken_clock.convert(source, english)
        record = {'times': times}
        said = spoken_clock.as_spoken(heard, record)
        return word_error(line, said), critical_readback_changes(line, said) + spoken_clock.changes(line, said, record)

    def test_every_spelling_of_the_right_time_passes(self):
        for heard in ('Exactly at five p.m.', 'exactly at five PM', 'Exactly at 5 p.m.', 'Exactly at 5pm.',
                      'Exactly at 5:00 p.m.', 'Exactly at 5:00 PM'):
            with self.subTest(heard=heard):
                self.assertEqual(self.judge('Ровно в 17:00.', 'Exactly at 17:00.', heard), (0, []))
        for heard in ('The train is at 9:05 p.m.', 'The train is at nine oh five PM.'):
            with self.subTest(heard=heard):
                self.assertEqual(self.judge('Поезд в 21:05.', 'The train is at 21:05.', heard), (0, []))
        self.assertEqual(self.judge('Сейчас 17:45.', 'It is 17:45.', 'It is 5:45 p.m.'), (0, []))

    def test_wrong_or_missing_half_of_the_day_is_critical(self):
        for heard in ('Exactly at five.', 'Exactly at 5.', 'Exactly at five a.m.', 'Exactly at 5 AM.', 'Exactly at'):
            with self.subTest(heard=heard):
                self.assertIn('clock_changed', self.judge('Ровно в 17:00.', 'Exactly at 17:00.', heard)[1])

    def test_wrong_number_is_critical(self):
        for heard in ("Exactly seventeen o'clock.", 'Exactly at 17:00.', 'Exactly at 6 p.m.', 'Exactly at 5:30 p.m.',
                      'Exactly at 25 p.m.', 'Exactly at twenty-five p.m.'):
            with self.subTest(heard=heard):
                self.assertIn('number_changed', self.judge('Ровно в 17:00.', 'Exactly at 17:00.', heard)[1])

    def test_noon_and_midnight_have_to_be_heard(self):
        self.assertEqual(self.judge('Ровно в 00:00.', 'Exactly at 00:00.', 'Exactly at midnight.'), (0, []))
        for heard in ('Exactly at noon.', 'Exactly at night.'):
            with self.subTest(heard=heard):
                self.assertEqual(self.judge('Ровно в 00:00.', 'Exactly at 00:00.', heard)[1], ['clock_changed'])

    def test_lines_without_a_respelled_time_are_compared_as_before(self):
        for heard in ('Come at 5pm.', 'I am five.', ''):
            self.assertEqual(spoken_clock.as_spoken(heard, None), heard)
            self.assertEqual(spoken_clock.changes('Come at five p.m.', heard, None), [])


if __name__ == '__main__':
    unittest.main()
