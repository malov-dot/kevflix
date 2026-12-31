import unittest

from relay.dialogue_review import repair_need, repair_needs


class NeedRepairTest(unittest.TestCase):
    def test_reversed_condition_is_swapped(self):
        for source, english, expected in (
                ('Если вы нам понадобитесь, мы вам позвоним.', "If you need us, we'll call you.",
                 "If we need you, we'll call you."),
                ('Мы вам позвоним, если вы нам понадобитесь.', "We'll call you if you need us.",
                 "We'll call you if we need you."),
                ('Если я вам понадоблюсь, я буду дома.', "If I need you, I'll be at home.",
                 "If you need me, I'll be at home."),
                ('Если ты мне ещё понадобишься, то я позвоню.', "If you ever need me, I'll call.",
                 "If I ever need you, I'll call."),
                ('Если вы нам понадобитесь...', 'If you need us...', 'If we need you...')):
            with self.subTest(source=source):
                self.assertEqual(repair_need(source, english), expected)
                self.assertEqual(repair_need(source, expected), expected)

    def test_doubtful_lines_stay(self):
        call = 'Если вы нам понадобитесь, мы вам позвоним.'
        for source, english in (
                # The conclusion was translated to match the reversed roles.
                (call, 'If you need us, call us.'),
                (call, "If you need us, we'll be there."),
                # Another number, a longer request, two conditions.
                (call, "If you need me, we'll call you."),
                (call, "If you need us to help, we'll call you."),
                (call, "If you need us, we'll call you if you need us."),
                # Negated, third person, no condition, a real object.
                ('Если вы нам не нужны, мы уйдём.', "If you don't need us, we'll leave."),
                ('Если он нам понадобится, мы позвоним.', "If he needs us, we'll call."),
                ('Вы нам нужны.', 'You need us.'),
                ('Если вам нужна помощь, мы придём.', "If you need us, we'll come."),
                # The need is not in the condition, or it is reported speech.
                ('Если он придёт, вы нам понадобитесь.', 'If he comes, you need us.'),
                ('Ты сказал, если я тебе понадоблюсь.', 'You said if I need you.')):
            with self.subTest(source=source, english=english):
                self.assertEqual(repair_need(source, english), english)

    def test_only_russian_rows_change(self):
        text, english = 'Если вы нам понадобитесь, мы вам позвоним.', "If you need us, we'll call you."
        sources = {'a': dict(text=text, language='ru'), 'b': dict(text=text, language='uk')}
        rows = [dict(id=key, english=english) for key in ('a', 'b', 'c')]
        self.assertEqual(repair_needs(sources, rows), {'a': english})
        self.assertEqual([row['english'] for row in rows], ["If we need you, we'll call you.", english, english])
        self.assertEqual(repair_needs(sources, rows), {})


if __name__ == '__main__':
    unittest.main()
