import unittest
from relay import actor_pipeline, russian


class SpokenPunctuationTest(unittest.TestCase):
    def test_detached_name_is_dropped(self):
        source = 'Мы приехали в большой город.'
        for english, wanted in (
                ('We came to a big city, comma.', 'We came to a big city.'),
                ('We came to a big city, comma, comma.', 'We came to a big city.'),
                ('We came, comma, to a big city.', 'We came, to a big city.'),
                ('We came to a big city. Comma. It was late.', 'We came to a big city. It was late.'),
                ('We came to a big city — comma.', 'We came to a big city.'),
                ('We came to a big city, exclamation point.', 'We came to a big city!'),
                ('Did we come to a big city, question mark.', 'Did we come to a big city?'),
                ('Did we come to a big city, comma?', 'Did we come to a big city?')):
            repaired = russian.spoken_marks(source, english)
            self.assertEqual(repaired, wanted)
            self.assertEqual(russian.spoken_marks(source, repaired), wanted)
            self.assertIsNone(russian.problem(source, repaired))

    def test_real_references_stay(self):
        for source, english in (
                ('Здесь нужна запятая.', 'Here you need, well, a comma.'),
                ('Точка, запятая.', 'Period, comma.'),
                ('Поставь в конце вопросительный знак.', 'At the end, question mark.')):
            self.assertEqual(russian.spoken_marks(source, english), english)
            self.assertIsNone(russian.stray_mark(source, english))

    def test_ordinary_words_and_clean_lines_stay(self):
        source = 'Я туда не пойду, и всё.'
        for english in ("I'm not going, period.", "I'm not going, full stop.", "I'm not going, and that's that.",
                        "I'm not going. The rest is a question mark."):
            self.assertEqual(russian.spoken_marks(source, english), english)
            self.assertIsNone(russian.stray_mark(source, english))

    def test_unsafe_remainder_is_rejected(self):
        for english in ('Comma.', ', comma.', 'Question mark.', 'We came to a big city comma.', 'Comma, we came.'):
            self.assertEqual(russian.spoken_marks('Мы приехали в город.', english), english)
            self.assertEqual(russian.problem('Мы приехали в город.', english), 'spoken_punctuation')

    def test_other_languages(self):
        for source, language in (('Wir sind in der Stadt.', 'de'), ('Stadt, Komma.', 'de'), ('We are in the city.', 'en'),
                                 ('unknown', None), ('unknown', 'xx')):
            for english in ("We're in the city, comma.", 'City, comma.'):
                self.assertEqual(russian.spoken_marks(source, english, language), english)
                self.assertIsNone(russian.stray_mark(source, english, language))

    def test_display_text_is_repaired(self):
        rows = [dict(id='a', text='Мы приехали в большой город.', language='ru')]
        report = {}
        actor_pipeline.translate_original_dialogue([], rows, [], None, report,
            batched={'a': ('We came to a big city, comma.', 'test')})
        self.assertEqual(report['original_dialogue_english'], {'a': 'We came to a big city.'})

    def test_shorter_wording_is_repaired(self):
        self.assertEqual(actor_pipeline.shorter_russian('Мы наконец приехали в большой город.',
            'We have finally arrived in the big city.', 'We finally reached the big city, comma.'),
            'We finally reached the big city.')


class AddressTest(unittest.TestCase):
    def test_dash_hint_leaves_both_readings_open(self):
        for text in ('Марина — это ты сделала?', 'Марина - это моя сестра.', 'Терпение — это труд.'):
            message = russian.prompt(text)
            self.assertIn('may be a real dash or only a pause', message)
            self.assertIn('address someone', message)
            self.assertIn('being described', message)
        self.assertNotIn('only a pause. Judge', russian.prompt('Марина, это ты сделала?'))

    def test_pause_is_not_joined_into_a_compound(self):
        self.assertEqual(russian.normalize('Марина - это ты сделала?'), 'Марина - это ты сделала?')
        self.assertEqual(russian.normalize('Он кое - что принёс.'), 'Он кое-что принёс.')

    def test_general_guidance(self):
        message = russian.prompt('Добрый день.')
        self.assertIn('spoken to stays spoken to', message)
        self.assertIn('plain standard English', message)
        self.assertIn('unless the speaker says it', message)


if __name__ == '__main__':
    unittest.main()
