"""Offline translation and timing retry guards."""
import unittest

from relay import actor_pipeline as actors, russian


class RussianWording(unittest.TestCase):
    def test_asr_comma_before_a_qualified_object(self):
        for source, normalized, bad in (
            ('Я смерть люблю, такие романы про такую любовь, чтоб как смола кипела.',
             'Я очень люблю такие романы про такую любовь, чтоб как смола кипела.',
             'I love death—romances about that kind of love.'),
            ('Она смерть как любит, такую музыку, чтобы ноги сами танцевали.',
             'Она очень любит такую музыку, чтобы ноги сами танцевали.',
             'She loves death, that kind of music.'),
        ):
            self.assertEqual(russian.normalize(source), normalized)
            self.assertIn(normalized, russian.prompt(source))
            self.assertEqual(russian.problem(source, bad), 'literal_intensifier')
            self.assertIsNone(russian.problem(source, 'She really loves that music.'))

    def test_no_rewrite_for_literal_death_or_unrelated_clause(self):
        for source in ('Я люблю смерть.', 'Я смерть люблю, жизнь ненавижу.',
                       'Я смерть люблю. Такие романы я не читаю.',
                       'Я смерть люблю, такие романы про любовь не читаю.',
                       'Она смерть любит, такие вот дела.', 'Я «смерть» люблю, такую музыку, чтобы танцевать.'):
            with self.subTest(source=source):
                self.assertEqual(russian.normalize(source), source)
                self.assertIsNone(russian.problem(source, 'I love death.'))

    def test_infinitive_in_short_reply(self):
        for source, full, retry, expected in (
            ('А захочет ли вона?', 'Will she want to, though?', 'Will she want?', 'Will she want to?'),
            ('Хотят ли они?', 'Do they want to, though?', 'Do they want?', 'Do they want to?'),
        ):
            result = russian.short_question(source, full, retry)
            self.assertEqual(result, expected)
            self.assertTrue(actors.keeps_the_line(source, full, result))

    def test_do_not_guess_a_verb_or_subject(self):
        for source, full, retry in (
            ('А захочет ли она?', 'Will she want it, though?', 'Will she want?'),
            ('А захочет ли она?', 'Will she want to, though?', 'Will he want?'),
            ('Захочет ли она чай?', 'Will she want to, though?', 'Will she want?'),
            ('Хочет ли он?', 'Does he want to go?', 'Does he want?'),
        ):
            self.assertEqual(russian.short_question(source, full, retry), retry)

    def test_whole_command_missing_after_address(self):
        for full, short in (
            ('Dad, leave my daughter alone, no need, go home.', 'Dad, no need, home.'),
            ('Sam, close the door, then come inside.', 'Sam, then come inside.'),
        ):
            self.assertTrue(russian.lost_detail(full, short))
            self.assertFalse(actors.keeps_the_line('Папа, иди домой.', full, short))

    def test_commands_can_be_rephrased_or_moved(self):
        full = 'Sam, close the door, then come inside.'
        for brief in ('Sam, shut it and come in.', 'Close the door and come in, Sam.',
                      'Sam, then come inside and close it.', 'Sam, then shut it and come inside.'):
            self.assertFalse(russian.lost_detail(full, brief))
