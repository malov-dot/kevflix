import unittest
from unittest.mock import Mock

from relay import dialogue_review as review

SOURCE = 'Бери, у меня дома ещё есть.'
FULL = "Take it, I've got more at home."
CLAUSE = "I've got more at home."


class MissingPossessionTests(unittest.TestCase):
    def run_review(self, source, english, *answers):
        rows = [dict(id=1, english=english, translation='first')]
        model = Mock(return_value=[(a, 'second') for a in answers])
        audit = review.review({1: dict(id=1, text=source, language='ru')}, rows, model)
        return rows[0], audit, model

    def test_lost_possession_is_restored_in_one_batch(self):
        row, audit, model = self.run_review(SOURCE, 'Take it.', FULL, CLAUSE)
        model.assert_called_once_with([dict(text=SOURCE, language='ru', min_words=5),
                                       dict(text='у меня дома ещё есть.', language='ru')])
        self.assertEqual(row, dict(id=1, english=FULL, translation='second'))
        self.assertEqual([(a['reason'], a['adopted']) for a in audit], [('missing_clause', True)])

    def test_every_owner_after_an_order(self):
        for source, english, lost in (
                ('Подожди, у меня ключ есть.', 'Wait.', 'у меня ключ есть.'),
                ('Не бойся, у тебя друзья есть.', "Don't be afraid.", 'у тебя друзья есть.'),
                ('Забирай, у него на складе ещё есть.', 'Take it.', 'у него на складе ещё есть.'),      # "it" is not "he"
                ('Позвони ей, у неё телефон есть.', 'Call her.', 'у неё телефон есть.'),               # "her" is the order's
                ('Ешьте, у нас ещё много есть.', 'Eat up.', 'у нас ещё много есть.'),
                ('Не покупайте хлеб, у вас дома есть.', "Don't buy bread.", 'у вас дома есть.'),
                ('Спроси их, у них лестница есть.', 'Ask them.', 'у них лестница есть.'),
                ('Возьми мой зонт, у меня в машине другой есть!', 'Take my umbrella.', 'у меня в машине другой есть.'),
                ('Бросай — у меня запасной есть.', 'Throw it.', 'у меня запасной есть.'),
                ('Поверни налево, у нас карта есть.', 'Turn left.', 'у нас карта есть.')):              # a direction
            with self.subTest(source=source):
                self.assertEqual(review._missing_clause(source, english), lost)

    def test_idiomatic_possession_is_left_alone(self):
        for source, english in (
                (SOURCE, FULL),
                (SOURCE, 'Take it, plenty left.'),
                ('Бери, не стесняйся, у меня ещё есть.', 'Help yourself, plenty left.'),
                ('Бери, не стесняйся, у меня ещё есть.', "Go on, there's more."),
                ('Бери, не стесняйся, у меня ещё есть.', 'Help yourself, a couple left.'),
                ('Бери, не стесняйся, у меня дома ещё есть.', 'Go ahead, lots more at home.'),
                ('Не торопись, у тебя ещё время есть.', 'Take your time.'),
                ('Поехали, у меня машина есть.', "Let's take my car."),
                ('Не стесняйся, спрашивай, у тебя ещё вопросы есть?', 'Go ahead, any more questions?')):
            with self.subTest(source=source, english=english):
                row, audit, model = self.run_review(source, english)
                model.assert_not_called()
                self.assertEqual((row['english'], audit), (english, []))

    def test_other_constructions_are_not_possession_after_an_order(self):
        for source, english in (
                ('Подожди, у меня дети хотят есть.', 'Wait.'),                # to eat
                ('Садись, у нас нечего есть.', 'Sit down.'),                  # nothing to eat
                ('Покажи, что у тебя там есть.', 'Show me.'),                 # a subordinate clause
                ('Он ушёл, у меня время есть.', 'He left.'),                  # no order
                ('Я помогу, у меня время есть.', "I'll help.")):              # must not make "I'll help" look lost
            with self.subTest(source=source):
                self.assertIsNone(review._missing_clause(source, english))

    def test_original_stays_without_a_safe_improvement(self):
        for candidate, witness in (
                ('Take it.', CLAUSE),                                         # still missing
                ("Take it, he's got more at home.", CLAUSE),                  # another owner
                ("Take it, I haven't got more at home.", CLAUSE),             # reversed
                (CLAUSE, CLAUSE),                                             # lost the order instead
                (FULL, "I'm tired."),                                         # not corroborated
                (FULL, "There's more at home.")):                             # owner not corroborated
            with self.subTest(candidate=candidate, witness=witness):
                row, audit, model = self.run_review(SOURCE, 'Take it.', candidate, witness)
                model.assert_called_once()
                self.assertEqual(row, dict(id=1, english='Take it.', translation='first'))
                self.assertFalse(audit[0]['adopted'])

    def test_shorter_wording_keeps_or_implies_possession(self):
        self.assertTrue(review.drops_setup(SOURCE, FULL, 'Take it.'))
        self.assertFalse(review.drops_setup(SOURCE, FULL, 'Take it, plenty left.'))


if __name__ == '__main__':
    unittest.main()
