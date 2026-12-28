"""CPU checks for the meaning of Russian dialogue after a timing retry."""
import unittest

from relay import actor_pipeline as actors, russian


class ShorterDialogueTests(unittest.TestCase):
    def test_clipped_location_or_target(self):
        for source, full, short in (
            ('Встретимся у станции.', 'Meet me at the station.', 'Meet me.'),
            ('Мяч попал мне в плечо!', 'It hit me in the shoulder!', 'It hit me!'),
            ('Мы живём там за рекой. Заходи.', 'We live there across the river—come by!',
             'We live there—come by!'),
        ):
            with self.subTest(short=short):
                self.assertTrue(russian.lost_detail(full, short))
                self.assertFalse(actors.keeps_the_line(source, full, short))

    def test_keep_rephrased_targets_and_idioms(self):
        for full, short in (
            ('It hit me in the shoulder.', 'It hit my shoulder.'),
            ('He works in the city.', 'He works downtown.'),
            ('Come to me at the station.', 'Meet me there.'),
            ('We won in the end.', 'We won.'),
            ('The meeting is in the hall.', "It's in the hall."),
        ):
            self.assertFalse(russian.lost_detail(full, short))

    def test_no_stranded_verb(self):
        for full, short in (('Everyone needs it.', 'Everyone needs.'),
                            ('She wanted one!', 'She wanted!')):
            self.assertTrue(russian.lost_detail(full, short))
        self.assertFalse(russian.lost_detail('Everyone needs it.', 'All do.'))
        self.assertFalse(russian.lost_detail('You have something I want.', 'You have it.'))

    def test_echo_uses_the_original_auxiliary_and_passes_guards(self):
        for source, full, expected in (
            ('Как же не знаете?', "How come you don't know?", "You don't?"),
            ('Как не можете?', 'How come you can’t come?', "You can't?"),
            ('Как не нужно?', "How come you don't need that?", "You don't?"),
        ):
            with self.subTest(source=source):
                short = russian.short_question(source, full, 'How not?')
                self.assertEqual(short, expected)
                self.assertTrue(actors.keeps_the_line(source, full, short))

    def test_question_of_purpose_requires_matching_person(self):
        for source, full, retry in (
            ('Зачем же нам?', 'What would we want this for?', 'What for us?'),
            ('На что мне?', 'What do I need that for?', 'What for me?'),
        ):
            short = russian.short_question(source, full, retry)
            self.assertEqual(short, 'What for?')
            self.assertTrue(actors.keeps_the_line(source, full, short))

    def test_do_not_guess_the_missing_information(self):
        for source, full, retry in (
            ('Как не упасть?', "How come you don't fall?", 'How not?'),
            ('Как не знаете?', "How come you don't know Tom?", 'How not?'),
            ('Как не хотите?', "How come you don't want it? Why?", 'How not?'),
            ('Как не знаешь?', "How come he doesn't know?", 'How not?'),
            ('Как не знаешь?', "How come you don't know?", 'Really?'),
            ('Зачем нам?', 'What do I need it for?', 'What for me?'),
            ('Зачем мне?', 'What do I need it for?', 'What for us?'),
            ('Зачем мне чай?', 'What do I need it for?', 'What for me?'),
            ('Зачем мне?', 'What do I need two for?', 'What for me?'),
            ('На что ему?', 'What does he need it for?', 'What for him?'),
        ):
            with self.subTest(source=source, retry=retry):
                self.assertEqual(russian.short_question(source, full, retry), retry)
