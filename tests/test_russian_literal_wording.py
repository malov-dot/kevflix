import unittest

from relay import dialogue_review, hymt

ADDRESS = 'the familiar and the polite Russian "you"'
ROOT = 'Two neighbouring words share a root.'


def run(lines, *answers):
    """Review (Russian, English) lines that were first translated with context. Returns (rows, audit, batches sent)."""
    sources = {i: dict(text=text, language='ru', before='Мы давно знакомы.') for i, (text, _) in enumerate(lines)}
    rows = [dict(id=i, english=english, translation='first') for i, (_, english) in enumerate(lines)]
    batches = []

    def translate(requests):
        batches.append(requests)
        return [(answers[i % len(answers)], 'second') for i in range(len(requests))]
    return rows, dialogue_review.review(sources, rows, translate), batches


class HintTest(unittest.TestCase):
    def test_talk_about_forms_of_address(self):
        for text in ('Давай перейдём на ты.', 'Мы с ним на «вы».', 'На ты или на вы?', 'Не надо мне тыкать!',
                     'Не тыкайте мне, молодой человек.', 'Хватит мне выкать.', 'Можно на ты перейти?'):
            self.assertEqual(hymt.message(text, 'ru').count(ADDRESS), 1, text)

    def test_ordinary_you_and_poking_get_no_address_hint(self):
        for text in ('Ты дома?', 'Вы не правы.', 'На, ты возьми.', 'На ты возьми.', 'Иду на вы!', 'Не тыкай в меня пальцем.',
                     'Не тыкай мне в лицо.', 'Не тыкай мне бумажку.', 'Пора привыкать.'):
            self.assertNotIn(ADDRESS, hymt.message(text, 'ru'), text)

    def test_neighbours_of_one_root(self):
        for text in ('Он дурак дураком.', 'Шутки шутками, а пора домой.', 'Не надо тыкать тыкалкой.', 'Вот чудо чудное!'):
            self.assertEqual(hymt.message(text, 'ru').count(ROOT), 1, text)

    def test_emphasis_names_and_chance_get_no_root_hint(self):
        for text in ('Быстро, быстро!', 'Очень-очень хочу.', 'Давай давай!', 'Это было давным-давно.', 'Они любят друг друга.',
                     'Иван Иванович дома.', 'Посмотрел посмеялся.', 'После последнего урока.', 'Пять пятьдесят.',
                     'Расскажи про проблему.'):
            self.assertNotIn(ROOT, hymt.message(text, 'ru'), text)

    def test_other_languages_get_no_hint(self):
        for text in ('Давай перейдём на ты.', 'Он дурак дураком.'):
            message = hymt.message(text, 'uk')
            self.assertNotIn(ADDRESS, message)
            self.assertNotIn(ROOT, message)

    def test_reordered_prompt_keeps_the_hint_and_the_budget(self):
        rules, source = hymt.rules_first(hymt.message('Давай перейдём на ты.', 'ru', words=6)).split('[Source Text]\n', 1)
        self.assertIn(ADDRESS, rules)
        self.assertIn('use at most 6 words', source)


class ReviewTest(unittest.TestCase):
    def test_literal_you_is_replaced_by_its_meaning(self):
        for english in ("Let's switch to you.", 'Let\'s say "you" to each other.', "Let's be on you."):
            rows, audit, batches = run([('Давай перейдём на ты.', english)], "Let's drop the formalities.")
            self.assertEqual(rows[0]['english'], "Let's drop the formalities.")
            self.assertEqual((audit[0]['reason'], audit[0]['adopted'], len(batches)), ('literal_address', True, 1))

    def test_answer_without_the_meaning_is_not_taken(self):
        for answer in ("Let's move to you.", "Let's go home now."):
            rows, audit, _ = run([('Давай перейдём на ты.', "Let's switch to you.")], answer)
            self.assertEqual(rows[0]['english'], "Let's switch to you.")
            self.assertFalse(audit[0]['adopted'])

    def test_invented_noun_is_replaced(self):
        rows, audit, _ = run([('Не надо тыкать тыкалкой.', "Don't poke the poker.")], "Don't be so rude.")
        self.assertEqual(rows[0]['english'], "Don't be so rude.")
        self.assertEqual(audit[0]['reason'], 'literal_same_root')

    def test_lost_negative_or_lost_remainder_is_not_taken(self):
        for text, english, answer in (
                ('Не надо тыкать тыкалкой.', "Don't poke the poker.", 'Be rude to everyone.'),
                ('Не надо тыкать тыкалкой, поезд уходит утром.', "Don't poke the poker, the train leaves in the morning.",
                 "Don't be so rude to people, my friend.")):
            rows, audit, _ = run([(text, english)], answer)
            self.assertEqual(rows[0]['english'], english)
            self.assertFalse(audit[0]['adopted'])

    def test_literal_noun_stays(self):
        rows, audit, _ = run([('Надо учить учителей.', 'We need to teach the teachers.')], 'The teachers need training.')
        self.assertEqual(rows[0]['english'], 'We need to teach the teachers.')
        self.assertFalse(audit[0]['adopted'])

    def test_ordinary_lines_are_not_reviewed(self):
        rows, audit, batches = run([
            ('Я иду к тебе.', "I'm going to you."), ('Давай перейдём на ты.', "Let's not be so formal."),
            ('Быстро, быстро!', 'Quick, quick!'), ('Учитель учит детей.', 'The teacher teaches children.'),
            ('Он дурак дураком.', "He's a complete fool."), ('Он печёт хлеб.', 'He bakes the baker.')], 'Unused.')
        self.assertEqual((audit, batches), ([], []))

    def test_existing_batch_limit_holds(self):
        lines = [(text, "Let's switch to you.") for text in
                 ('Давай перейдём на ты.', 'Давайте на ты.', 'Мы уже на ты.', 'Лучше на ты.')]
        _, _, batches = run(lines, "Let's drop the formalities.")
        self.assertEqual([len(batch) for batch in batches], [dialogue_review.MAX_RECHECKS])

    def test_timing_retry_cannot_bring_the_literal_wording_back(self):
        source, english = 'Давай перейдём на ты.', "Let's drop the formalities."
        self.assertTrue(dialogue_review.drops_setup(source, english, "Let's switch to you."))
        self.assertFalse(dialogue_review.drops_setup(source, english, "Let's be casual."))


if __name__ == '__main__':
    unittest.main()
