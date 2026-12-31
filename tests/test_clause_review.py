import unittest
from unittest.mock import Mock

from relay import dialogue_review as review, hymt
from relay.movie_faults import MovieContentFallback


def run_review(source, original, answers):
    sources = {1: dict(text=source, language='ru', after='Да, конечно.')}
    rows = [dict(id=1, english=original, translation='first')]
    translate = Mock(return_value=answers)
    audit = review.review(sources, rows, translate)
    return rows[0]['english'], audit, translate


class ClauseReviewTests(unittest.TestCase):
    def test_shortening_does_not_merge_recipient_and_item(self):
        source = 'Хотела отправить брату подарок.'
        full = 'I was planning on sending my brother a gift.'
        self.assertTrue(review.drops_setup(source, full, 'Planned to send brother gift.'))
        self.assertFalse(review.drops_setup(source, full, 'A gift for my brother.'))
        self.assertFalse(review.drops_setup(source, full, 'Send my brother a gift.'))
        self.assertFalse(review.drops_setup(source, full, 'Send him a gift.'))
        self.assertIn('articles and possessives', hymt.rules_first(hymt.message(source, 'ru', words=5)))

    def test_retain_first_person_promise_when_shortening(self):
        for source, full, order in [('Я сделаю это.', "Okay, I'll do it right away.", "Do it now."),
                                    ('Мы отправим письмо.', 'We will send the letter.', 'Send the letter.')]:
            self.assertTrue(review.drops_setup(source, full, order))
            self.assertIn('first-person subject', hymt.rules_first(hymt.message(source, 'ru', words=4)))
        self.assertFalse(review.drops_setup('Я сделаю это.', "Okay, I'll do it.", "I'll do it."))
        self.assertFalse(review.drops_setup('Я тебя увижу завтра.', "I'll see you tomorrow.", 'See you tomorrow.'))
        self.assertFalse(review.drops_setup('Сделай это.', "I'll do it.", 'Do it.'))

    def test_recover_short_statement_only_when_independently_confirmed(self):
        source = 'Думаю, они справятся.'
        full = 'I think they can manage.'
        line, audit, translate = run_review(source, 'I think so.', [(full, 'retry'), ("They'll manage.", 'check')])
        translate.assert_called_once_with([dict(text=source, language='ru', min_words=5),
                                           dict(text='они справятся', language='ru')])
        self.assertEqual(line, full)
        self.assertEqual(audit[0]['reason'], 'missing_complement')
        self.assertTrue(review.drops_setup(source, full, 'I think so.'))
        self.assertFalse(review.drops_setup(source, full, "I think they'll manage."))

    def test_no_repair_if_subject_verb_or_polarity_disagrees(self):
        source = 'Надеемся, что вы придёте.'
        for retry in ('We hope they will come.', 'We hope you will stay.', "We hope you won't come.",
                      'We think you will come.', 'We hope you come. Of course!'):
            with self.subTest(retry=retry):
                line, audit, _ = run_review(source, 'We hope so.', [(retry, 'retry'), ('You will come.', 'check')])
                self.assertFalse(audit[0]['adopted'])
                self.assertEqual(line, 'We hope so.')
        line, _, _ = run_review(source, 'We hope so.', [('We hope you come.', 'retry'),
                                                       MovieContentFallback('translation_empty', 'empty')])
        self.assertEqual(line, 'We hope so.')
        line, _, _ = run_review('Думаю, они помогут мне.', 'I think so.',
                                [('I think they will help us.', 'retry'), ("They'll help me.", 'check')])
        self.assertEqual(line, 'I think so.')

    def test_elliptical_answer_stays_short_and_retains_context(self):
        for source in ('Надеюсь.', 'Думаю, что да.', 'Полагаю, да.', 'Я тоже так думаю.'):
            _, audit, translate = run_review(source, 'I think so.', [])
            self.assertFalse(audit)
            translate.assert_not_called()
            self.assertIn('Just after:', hymt.message(source, 'ru', after='Спасибо!'))

    def test_preserve_pending_status_in_isolated_result_only(self):
        source = 'Мой брат уже жених.'
        original = "My brother's already married."
        candidate = "My brother's already a groom."
        line, audit, _ = run_review(source, original, [(candidate, 'retry')])
        self.assertEqual(line, candidate)
        self.assertEqual(audit[0]['reason'], 'changed_relationship')
        self.assertTrue(review.drops_setup(source, candidate, original))
        for wrong in ("My father's already a groom.", "My brother's already a bride.", "My brother's engaged."):
            line, audit, _ = run_review(source, original, [(wrong, 'retry')])
            self.assertEqual(line, original)
        line, _, _ = run_review('Они помолвлены.', "They're married.", [("They're engaged.", 'retry')])
        self.assertEqual(line, "They're engaged.")

    def test_no_intervention_if_marriage_explicit_or_negated(self):
        for source in ('Она замужем.', 'Его невеста была замужем.', 'Она не невеста.', 'Свадьба прошла, невеста замужем.'):
            _, audit, translate = run_review(source, "She's married.", [])
            self.assertFalse(audit)
            translate.assert_not_called()

    def test_preserve_context_and_target_only_the_fuller_request(self):
        source = 'Полагаю, мы успеем.'
        plain = hymt.message(source, 'ru', after='Да, конечно.')
        self.assertIn('Да, конечно.', plain)
        self.assertNotIn('subject and action', plain)
        prompt = hymt.rules_first(hymt.message(source, 'ru', fuller=5))
        self.assertIn('subject and action', prompt)
        self.assertIn('at least 5 words', prompt)
        self.assertIn('engagement', hymt.message('У него есть невеста.', 'ru'))
        self.assertNotIn('engagement', hymt.message('Она моя невестка.', 'ru'))

    def test_general_guidance_keeps_non_russian_prompts_unchanged(self):
        for source in ('Чей сейчас ход?', 'Это был отличный спектакль.', 'Продолжим завтра.'):
            prompt = hymt.rules_first(hymt.message(source, 'ru', words=5))
            for instruction in ('game names', 'spoken letters', 'titles', 'grammatical', 'at most 5 words'):
                self.assertIn(instruction, prompt)
        self.assertNotIn('game names', hymt.message('Le titre du livre.', 'fr'))
