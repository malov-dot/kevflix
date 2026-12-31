import unittest
from unittest.mock import Mock

from relay.dialogue_review import MAX_RECHECKS, review
from relay.movie_faults import MovieCancelled, MovieConfigurationError, MovieContentFallback, MovieResourceWait


def dialogue(*pairs):
    sources = {i: dict(id=i, text=source, language='ru', before='Куда идти?')
               for i, (source, _) in enumerate(pairs)}
    rows = [dict(id=i, english=english, translation='first') for i, (_, english) in enumerate(pairs)]
    return sources, rows


class DialogueReviewTests(unittest.TestCase):
    def test_one_isolated_batch_and_exact_fixes_only(self):
        sources, rows = dialogue(('Мы приехали в 1991 году.', 'We arrived in 1997.'),
                                 ('Я не могу ждать.', 'I can wait.'),
                                 ('Мы не будем звонить.', 'We will call.'))
        translate = Mock(return_value=[('We arrived in 1991.', 'year'), ("I can’t wait.", 'negative'),
                                       ('We will not go home.', 'changed verb')])
        audit = review(sources, rows, translate)
        translate.assert_called_once_with([dict(text=r['text'], language='ru') for r in sources.values()])
        self.assertEqual([a['adopted'] for a in audit], [True, True, False])
        self.assertEqual([r['translation'] for r in rows], ['year', 'negative', 'first'])
        self.assertEqual(audit[0]['original'], 'We arrived in 1997.')
        self.assertEqual(rows[1]['english'], 'I can’t wait.')
        self.assertEqual(rows[2]['english'], 'We will call.')

    def test_whole_echo_must_come_from_actual_neighbour_and_match_remainder(self):
        sources, rows = dialogue(('Открой дверь.', 'Open the door.'),
                                 ('Она ушла.', 'Open the door. She left.'))
        self.assertEqual(review(sources, rows, None), [])
        sources[1]['before'] = '— Открой дверь.'
        audit = review(sources, rows, lambda batch: [('She fled.', 'review')])
        self.assertFalse(audit[0]['adopted'])
        audit = review(sources, rows, lambda batch: [('She left.', 'review')])
        self.assertEqual(audit[0]['reason'], 'neighbour_echo')
        self.assertEqual([r['english'] for r in rows], ['Open the door.', 'She left.'])

    def test_question_answer_echo_already_excluded_from_prompt(self):
        sources, rows = dialogue(('Куда ты идёшь?', 'Where are you going? To the park.'),
                                 ('В парк.', 'To the park.'))
        sources[0]['after'] = sources[1]['text']
        self.assertEqual(review(sources, rows, None), [])

    def test_deduplicates_and_skips_already_isolated_requests(self):
        pair = ('Мой номер 432.', 'My number is 431.')
        sources, rows = dialogue(pair, pair)
        translate = Mock(return_value=[('My number is 432.', 'review')])
        review(sources, rows, translate)
        translate.assert_called_once_with([dict(text=pair[0], language='ru')])
        self.assertEqual([r['english'] for r in rows], ['My number is 432.'] * 2)
        del sources[0]['before']
        rows[1]['english'] = 'My number 431.'
        self.assertEqual(review(sources, rows, None), [])

    def test_no_speculation_on_clean_or_ambiguous_lines(self):
        sources, rows = dialogue(('Я не могу не смеяться.', 'I can laugh.'),
                                 ('Мы не будем ждать?', 'We will wait?'),
                                 ('Мы не будем ждать.', "We won't wait."),
                                 ('Я не могу идти.', 'I can barely walk.'),
                                 ('В 1950 году мне было 30 лет.', 'In 1952 I was 30.'),
                                 ('Я не могу идти.', 'I can walk.'))
        sources[5]['language'] = 'uk'
        self.assertEqual(review(sources, rows, None), [])

    def test_bounds_batch_and_keeps_content_fallback(self):
        sources, rows = dialogue(*[(f'Номер {i}.', f'Number {i+1}.') for i in range(20, 30)])
        failure = MovieContentFallback('translation_empty', 'no words')
        translate = Mock(return_value=[failure] * MAX_RECHECKS)
        audit = review(sources, rows, translate)
        self.assertEqual(len(translate.call_args.args[0]), MAX_RECHECKS)
        self.assertEqual(len(audit), MAX_RECHECKS)
        self.assertTrue(all(a['outcome'] == 'translation_empty' for a in audit))
        self.assertTrue(all(r['translation'] == 'first' for r in rows))

    def test_late_fault_never_partially_applies(self):
        for failure in (MovieCancelled('stop', 'cancel'), MovieResourceWait('hold', 'wait'), MemoryError(),
                        RuntimeError('fatal'), None):
            sources, rows = dialogue(('Мы не будем ждать.', 'We will wait.'), ('Я не могу идти.', 'I can walk.'))
            with self.subTest(failure=failure), self.assertRaises(type(failure) if failure else MovieConfigurationError):
                review(sources, rows, lambda batch: [('We will not wait.', 'new'), failure])
            self.assertTrue(all(r['translation'] == 'first' for r in rows))
        with self.assertRaises(MovieConfigurationError):
            review(sources, rows, lambda batch: [])
        with self.assertRaises(MovieCancelled):
            review(sources, rows, lambda batch: [MovieCancelled('stop', 'cancel')])
