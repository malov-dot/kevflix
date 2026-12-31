import unittest

from relay import hymt


class TurnPromptTests(unittest.TestCase):
    def test_first_person_replies_are_not_preceding_commands(self):
        for source in ('Я отправлю письмо.', 'Мы уже выезжаем!'):
            for budget in (None, 4):
                prompt = hymt.message(source, 'ru', words=budget, before='Где письмо? — Торопись!')
                for rendered in (prompt, hymt.rules_first(prompt)):
                    self.assertIn('first-person subject', rendered)
                    self.assertIn('Где письмо?', rendered)
                    self.assertNotIn('Торопись!', rendered)
                    self.assertIn(source, rendered)
                    if budget:
                        self.assertIn('at most 4 words', rendered)

    def test_preserve_questions_objects_and_unrelated_context(self):
        for source, previous in [('Я?','Решай!'), ('Петя уже здесь.', 'Решай!'),
                                 ('Я помогу.', 'Кому?'), ('Мы закончили.', 'Сделай задание!'),
                                 ('Я обещаю.', 'Ответ — да!')]:
            self.assertIn(previous, hymt.message(source, 'ru', before=previous))
        self.assertNotIn('Just before:', hymt.message('Мы согласны.', 'ru', before='Слушайте!'))
        self.assertIn('Слушайте!', hymt.message('Мы согласны.', 'uk', before='Слушайте!'))

    def test_opening_name_is_ambiguous_without_previous_topic(self):
        source = 'Николай — это совсем другое дело.'
        prompt = hymt.message(source, 'ru', before='Договор.', after='Да, согласен.')
        for rendered in (prompt, hymt.rules_first(prompt)):
            self.assertIn('subject or the listener', rendered)
            self.assertIn('Договор.', rendered)
            self.assertIn(source, rendered)
        self.assertNotIn('opening name', hymt.message(source, 'ru'))
        for other in ('Да, это хорошая идея.', 'Нет, вы ошиблись.', 'Ну, что дальше?',
                      'Успеешь — звони.', 'Артём и Мария пришли.'):
            self.assertNotIn('opening name', hymt.message(other, 'ru', before='Договор.'))
