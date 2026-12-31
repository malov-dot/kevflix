import unittest
from unittest.mock import Mock

from relay import actor_pipeline, dialogue_review as review
from relay.movie_faults import MovieContentFallback

SOURCE = 'Садись, садись, я тебе помогу.'
FULL = "Sit down, sit down, I'll help you."


class MissingClauseTests(unittest.TestCase):
    def run_review(self, source, english, *answers):
        rows = [dict(id=1, english=english, translation='first')]
        model = Mock(return_value=[a if isinstance(a, Exception) else (a, 'second') for a in answers])
        audit = review.review({1: dict(id=1, text=source, language='ru', before='Я устал.')}, rows, model)
        return rows[0], audit, model

    def test_lost_statement_is_restored_in_one_batch(self):
        row, audit, model = self.run_review(SOURCE, 'Sit down.', FULL, "I'll help you.")
        model.assert_called_once_with([dict(text=SOURCE, language='ru', min_words=4),
                                       dict(text='я тебе помогу.', language='ru')])
        self.assertEqual(row, dict(id=1, english=FULL, translation='second'))
        self.assertEqual([(a['reason'], a['original'], a['adopted']) for a in audit],
                         [('missing_clause', 'Sit down.', True)])

    def test_negative_order_keeps_its_own_polarity(self):
        full = "Don't be afraid, I'll help."
        row, _, _ = self.run_review('Не бойся, я помогу.', "Don't be afraid.", full, "I'll help.")
        self.assertEqual(row['english'], full)

    def test_change_of_person_or_tense(self):
        for source, english, lost in (
                ('Стой здесь, мы скоро вернёмся.', 'Stay here.', 'мы скоро вернёмся.'),
                ('Не бойся, они уже ушли.', "Don't be afraid.", 'они уже ушли.'),
                ('Подожди, она звонит.', 'Wait.', 'она звонит.'),
                ('Помоги мне, я упал.', 'Help me.', 'я упал.'),
                ('Я всё сделал, завтра поеду домой.', 'I did everything.', 'завтра поеду домой.')):
            with self.subTest(source=source):
                self.assertEqual(review._missing_clause(source, english), lost)

    def test_complete_translations_are_not_requested_again(self):
        for source, english in (
                (SOURCE, FULL),
                (SOURCE, 'Sit down and let me help you.'),
                ('Подожди, я иду.', 'Wait, coming!'),                       # no pronoun, but both parts are there
                ('Садись, я тебя прошу.', 'Please, sit down.'),             # one request
                ('Садись, садись.', 'Sit down.'),                           # only a repeat
                ('Думаю, он придёт завтра.', "He'll come tomorrow."),       # one statement
                ('Возьми хлеб, воду, кружку.', 'Take the bread.')):         # objects, not clauses
            with self.subTest(source=source, english=english):
                row, audit, model = self.run_review(source, english)
                model.assert_not_called()
                self.assertEqual((row['english'], audit), (english, []))

    def test_original_stays_without_a_safe_improvement(self):
        fault = MovieContentFallback('unclear', 'optional')
        for candidate, witness in (
                ('Sit down.', "I'll help you."),                            # still missing
                ("Sit down, he'll help you.", "I'll help you."),            # another person
                ("Sit down, I won't help you.", "I'll help you."),          # reversed
                ("I'll help you.", "I'll help you."),                       # lost the order instead
                (FULL, "I'm tired."),                                       # not corroborated
                ("Sit down, I'll help you with everything you need today, my friend.", "I'll help you."),
                (fault, "I'll help you."),
                (FULL, fault)):
            with self.subTest(candidate=candidate, witness=witness):
                row, audit, model = self.run_review(SOURCE, 'Sit down.', candidate, witness)
                model.assert_called_once()
                self.assertEqual(row, dict(id=1, english='Sit down.', translation='first'))
                self.assertFalse(audit[0]['adopted'])

    def test_several_losses_stay_within_the_batch_limit(self):
        texts = [SOURCE, 'Подожди, она звонит.', 'Стой здесь, мы скоро вернёмся.']
        rows = [dict(id=i, english=english, translation='first')
                for i, english in enumerate(('Sit down.', 'Wait.', 'Stay here.'))]
        model = Mock(return_value=[(FULL, 'second'), ("I'll help you.", 'second')])
        review.review({i: dict(id=i, text=text, language='ru') for i, text in enumerate(texts)}, rows, model)
        model.assert_called_once()
        self.assertLessEqual(len(model.call_args.args[0]), review.MAX_RECHECKS)
        self.assertEqual([row['english'] for row in rows], [FULL, 'Wait.', 'Stay here.'])

    def test_shorter_wording_keeps_the_clause(self):
        self.assertTrue(review.drops_setup(SOURCE, FULL, 'Sit down.'))
        self.assertIsNone(actor_pipeline.shorter_russian(SOURCE, FULL, 'Sit down.'))
        self.assertFalse(review.drops_setup(SOURCE, FULL, "Sit, I'll help."))
        # Nothing to protect when the longer wording never had it.
        self.assertFalse(review.drops_setup(SOURCE, 'Sit down, sit down.', 'Sit down.'))


if __name__ == '__main__':
    unittest.main()
