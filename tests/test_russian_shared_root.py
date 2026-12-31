import unittest

from relay import dialogue_review, hymt

ROOT = 'Two neighbouring words share a root.'


def run(text, english, answer):
    """Review one line that was first translated with context. Returns (row, audit, batches sent)."""
    rows, batches = [dict(id=0, english=english, translation='first')], []

    def translate(requests):
        batches.append(requests)
        return [(answer, 'second') for _ in requests]
    audit = dialogue_review.review({0: dict(text=text, language='ru', before='Мы давно знакомы.')}, rows, translate)
    return rows[0], audit, batches


class SharedRootTest(unittest.TestCase):
    def test_verb_and_its_noun_across_short_words(self):
        for text in ('Болтать можно с болтуном, пока чайник кипит.', 'Копает же без копателя.', 'Летели бы к лётчику.',
                     'Точить надо на точилке.', 'Обмануть хочешь обманщика?', 'Строить не надо со строителем спорить.'):
            self.assertTrue(hymt.shared_root(text), text)
            self.assertEqual(hymt.message(text, 'ru').count(ROOT), 1, text)

    def test_pronouns_and_adverbs_are_not_related(self):
        for text in ('Никто никогда не узнает.', 'Никак никто не придёт.', 'Никого никому не отдам.', 'Всем всего хватит.',
                     'Потом потому и ушёл.'):
            self.assertFalse(hymt.shared_root(text), text)

    def test_ordinary_relatives_and_chance_across_short_words(self):
        for text in ('В лесу не лесник живёт.', 'Школа для школьников.', 'Работать надо на работе.', 'Задать можно задачу.',
                     'Писатель не может писать.', 'Писать, а писателя нет.', 'Строить будем со Строителем.',
                     'Болтать он весь вечер любил с болтуном.'):
            self.assertFalse(hymt.shared_root(text), text)


class ReviewTest(unittest.TestCase):
    def test_invented_noun_across_short_words_is_replaced(self):
        row, audit, batches = run('Копать надо с копателем начинать.', 'Start it once you dig the digger.',
                                  'Begin by digging properly.')
        self.assertEqual(row['english'], 'Begin by digging properly.')
        self.assertEqual((audit[0]['reason'], audit[0]['adopted'], len(batches)), ('literal_same_root', True, 1))

    def test_noun_that_comes_back_stays(self):
        row, audit, _ = run('Копать надо с копателем начинать.', 'Start it once you dig the digger.',
                            'Start digging with the digger.')
        self.assertEqual(row['english'], 'Start it once you dig the digger.')
        self.assertFalse(audit[0]['adopted'])

    def test_unrelated_source_is_not_reviewed(self):
        _, audit, batches = run('Никто никогда не узнает.', 'Nobody will teach the teacher.', 'Unused.')
        self.assertEqual((audit, batches), ([], []))


if __name__ == '__main__':
    unittest.main()
