import unittest
from unittest.mock import Mock

from relay import dialogue_review as review, hymt
from relay.movie_faults import MovieCancelled, MovieContentFallback


HEAD = 'Третий раз проверяю адрес и не могу понять'
SOURCE = HEAD + ', мы на правильной улице?'
SHORT = 'Is this the right street?'
FULL = "I've checked the address three times and can't tell. Are we on the right street?"
WITNESS = "I'm checking the address for the third time and can't figure it out."


class OmissionReviewTests(unittest.TestCase):
    def setUp(self):
        self.sources = {1: dict(text=SOURCE, language='ru', after='Нет, за углом.')}
        self.rows = [dict(id=1, english=SHORT, translation='original')]

    def test_independently_verified_setup_even_for_already_isolated_question(self):
        translate = Mock(return_value=[(FULL, 'full'), (WITNESS, 'prefix')])
        audit = review.review(self.sources, self.rows, translate)
        translate.assert_called_once_with([dict(text=SOURCE, language='ru', min_words=10),
                                           dict(text=HEAD, language='ru')])
        self.assertEqual(self.rows, [dict(id=1, english=FULL, translation='full')])
        self.assertEqual(audit[0]['reason'], 'missing_setup')
        self.assertTrue(audit[0]['adopted'])

    def test_length_alone_cannot_confirm_missing_content(self):
        for result in [FULL.replace('three', 'four'), FULL.replace("can't", 'can'),
                       FULL.replace('we', 'they'), FULL.replace('?', '.'),
                       "I can't call the police three times. Are we on the right street?",
                       "Are we on the right street? No, around the corner.", SHORT]:
            with self.subTest(result=result):
                audit = review.review(self.sources, self.rows, lambda batch: [(result, 'full'), (WITNESS, 'prefix')])
                self.assertFalse(audit[0]['adopted'])
                self.assertEqual(self.rows[0]['english'], SHORT)

    def test_failed_or_conflicting_witness_keeps_original(self):
        for witness in [MovieContentFallback('translation_empty', 'no words'), (WITNESS, 'already-English'),
                        ('I need to leave.', 'prefix'), ('', 'prefix')]:
            with self.subTest(witness=witness):
                audit = review.review(self.sources, self.rows, lambda batch: [(FULL, 'full'), witness])
                self.assertFalse(audit[0]['adopted'])
        with self.assertRaises(MovieCancelled):
            review.review(self.sources, self.rows, lambda batch: [(FULL, 'full'), MovieCancelled('stop', 'stop')])
        self.assertEqual(self.rows[0]['english'], SHORT)

    def test_no_retry_for_adequate_or_single_clause_or_other_language(self):
        for source, english, lang in [(SOURCE, FULL, 'ru'), (SOURCE.replace(',', ''), SHORT, 'ru'),
                                      (SOURCE, SHORT, 'uk'), ('А где мы?', 'Where?', 'ru')]:
            self.sources[1].update(text=source, language=lang)
            self.rows[0]['english'] = english
            self.assertEqual(review.review(self.sources, self.rows, None), [])

    def test_exact_repairs_take_priority_over_partial_pair(self):
        for i in (2, 3):
            self.sources[i] = dict(text=f'Номер {i}0.', language='ru', before='Какой?')
            self.rows.append(dict(id=i, english=f'Number {i}1.', translation='original'))
        translate = Mock(return_value=[('Number 20.', 'isolated'), ('Number 30.', 'isolated')])
        review.review(self.sources, self.rows, translate)
        self.assertEqual(len(translate.call_args.args[0]), 2)
        self.assertEqual([row['english'] for row in self.rows], [SHORT, 'Number 20.', 'Number 30.'])

    def test_timing_cannot_delete_setup_count_or_question_subject(self):
        self.assertTrue(review.drops_setup(SOURCE, FULL, SHORT))
        self.assertTrue(review.drops_setup(SOURCE, FULL, FULL.replace('three times', '')))
        self.assertTrue(review.drops_setup(SOURCE, FULL, FULL.replace('we', 'they')))
        self.assertFalse(review.drops_setup(SOURCE, FULL, "Third address check, still can't tell. Are we on the right street?"))

    def test_processor_prompt_keeps_every_task_and_length(self):
        source = 'Я передал ему книгу вчера вечером, почему он ничего не сказал?'
        prompt = hymt.message(source, 'ru', fuller=9, after='Потому что спал.')
        for message in (prompt, hymt.rules_first(prompt)):
            for phrase in ('recipient', 'opening statement', 'Never answer', 'at least 9 words', source):
                self.assertEqual(message.count(phrase), 1)
            self.assertNotIn('Потому что спал.', message)
