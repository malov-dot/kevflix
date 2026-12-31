import unittest
from unittest.mock import Mock

from relay import actor_pipeline, dialogue_review as review
from relay.movie_faults import MovieContentFallback

SOURCE = 'Я ему не сказал адрес, куда он меня везёт.'
PLAIN = "I didn't tell him the address—he's driving me there."
CLIPPED = "I didn't give him my address."
FULL = "I didn't tell him the address he's taking me to."
WITNESS = "Where's he taking me?"


class KeepTalkTests(unittest.TestCase):
    def run_review(self, source, english, *answers):
        rows = [dict(id=1, english=english, translation='first')]
        model = Mock(return_value=[a if isinstance(a, Exception) else (a, 'second') for a in answers])
        audit = review.review({1: dict(id=1, text=source, language='ru', before='Я устал.')}, rows, model)
        return rows[0], audit, model

    def test_worse_wording_never_replaces_an_overlong_line(self):
        self.assertIsNotNone(actor_pipeline.overlong_translation(PLAIN, 2.))
        for source, plain, shorter in (
                (SOURCE, PLAIN, CLIPPED),
                ('Я не участвую.', "I ain't taking part.", "I don't."),
                ('Успокойся, он приедет.', "Calm down, he's gonna show up.", "Calm,'ll arrive."),
                ('Успокойся, он приедет.', "Calm down, he's gonna show up.", "Calm down, he's.")):
            with self.subTest(shorter=shorter):
                self.assertIsNone(actor_pipeline.shorter_russian(source, plain, shorter))

    def test_fluent_shorter_wording_is_still_used(self):
        for source, plain, shorter in (
                (SOURCE, PLAIN, "I never said where he's driving me."),
                ('Я не участвую.', "I ain't taking part.", "I'm not in."),
                ('Успокойся, он приедет.', "Calm down, he's gonna show up.", "Relax, he'll come.")):
            with self.subTest(shorter=shorter):
                self.assertEqual(actor_pipeline.shorter_russian(source, plain, shorter), shorter)

    def test_only_unsupported_stubs_and_loose_contractions_are_broken(self):
        for english, wording in (
                ("I ain't taking part.", 'I don’t.'),
                ("I don't agree with any of it, and I never will.", "I don't."),
                ("They aren't ready yet.", "They're."),
                ('Are you going home now?', 'Do you?')):
            with self.subTest(wording=wording):
                self.assertTrue(review.broken_wording(english, wording))
                self.assertTrue(actor_pipeline.loses_spoken_meaning(english, wording))
        for english, wording in (
                ("I won't do it.", "I won't."),
                ("I'm not going to do that.", "I won't."),
                ("I ain't taking part.", "I'm not."),
                ("We ain't got any left.", "We don't."),
                ('She left already.', 'She did.'),
                ('Do you want to come along?', 'Do you?'),
                ('Do it now, right away.', 'Do it.'),
                ("He's gone home already.", "He's gone."),
                ("I'm... I'm really not sure.", "I'm... not sure.")):
            with self.subTest(wording=wording):
                self.assertFalse(review.broken_wording(english, wording))

    def test_lost_question_is_found(self):
        for source, english, lost in (
                (SOURCE, CLIPPED, 'куда он меня везёт?'),
                ('Никто не знает, куда он ушёл.', 'Nobody knows.', 'куда он ушёл?'),
                ('Я не знаю, зачем я пришёл.', "I don't know.", 'зачем я пришёл?'),
                ('Я тебе не скажу, где ты был.', "I won't tell you.", 'где ты был?')):
            with self.subTest(source=source):
                self.assertEqual(review._missing_clause(source, english), lost)

    def test_complete_translations_are_not_requested_again(self):
        for source, english in (
                (SOURCE, PLAIN),
                (SOURCE, "I didn't tell him where he's taking me."),
                ('Никто не знает, почему он ушёл.', 'No idea why he left.'),
                ('Я пойду туда, куда он пойдёт.', "I'll follow him."),
                ('Дом, где он живёт, сгорел.', 'His house burned down.')):
            with self.subTest(english=english):
                row, audit, model = self.run_review(source, english)
                model.assert_not_called()
                self.assertEqual((row['english'], audit), (english, []))

    def test_lost_question_is_restored_with_evidence(self):
        for full in (FULL, "I didn't tell him the address where he's taking me."):
            with self.subTest(full=full):
                row, audit, model = self.run_review(SOURCE, CLIPPED, full, WITNESS)
                model.assert_called_once_with([dict(text=SOURCE, language='ru', min_words=8),
                                               dict(text='куда он меня везёт?', language='ru')])
                self.assertEqual(row, dict(id=1, english=full, translation='second'))
                self.assertEqual([(a['reason'], a['adopted']) for a in audit], [('missing_clause', True)])

    def test_question_is_not_invented(self):
        fault = MovieContentFallback('unclear', 'optional')
        for candidate, witness in (
                (CLIPPED, WITNESS),                                                 # still missing
                (FULL, "I'm tired."),                                               # not corroborated
                (FULL, 'Where is he hiding?'),                                      # another action
                ("I didn't tell him the address she's taking me to.", WITNESS),     # another person
                ("I didn't tell him the address where he's taking her.", WITNESS),
                ("I didn't tell him the address he isn't taking me to.", WITNESS),  # reversed
                ("Where's he taking me?", WITNESS),                                 # lost the statement instead
                (FULL, fault)):
            with self.subTest(candidate=candidate, witness=witness):
                row, audit, _ = self.run_review(SOURCE, CLIPPED, candidate, witness)
                self.assertEqual(row, dict(id=1, english=CLIPPED, translation='first'))
                self.assertFalse(audit[0]['adopted'])


if __name__ == '__main__':
    unittest.main()
