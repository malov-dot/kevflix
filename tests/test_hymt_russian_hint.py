import unittest
from types import SimpleNamespace

from relay import hymt, russian
from relay.language import Qwen3Translator

DASH = 'may be a real dash or only a pause'
OPENING = 'whether the opening name is the subject or the listener'
MARK = 'Never write out the name of a punctuation mark unless the speaker says it.'


def prompt(text, code='ru', words=None, fuller=None, topic='', before='', after=''):
    """What the installed Hy-MT translator sends to its model for one row. No model is loaded."""
    translator = Qwen3Translator('no-model-folder')
    translator.hymt = True
    translator.tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **options: messages[0]['content'])
    return translator._chat_prompt((text, code, words, fuller, topic, before, after))


class HymtRussianHintTest(unittest.TestCase):
    def test_dash_before_eto_leaves_both_readings_open(self):
        for text in ('Марина — это ты сделала?', 'Марина - это ты сделала?', 'Терпение — это труд.'):
            message = prompt(text)
            self.assertEqual(message.count(DASH), 1)
            self.assertIn('stay an address', message)
            self.assertIn('stay the subject', message)
            self.assertIn('[Source Text]\n' + text + '\n', message)

    def test_lines_without_that_dash_get_no_dash_hint(self):
        for text in ('Марина, это ты сделала?', 'Это моя сестра.', 'Он кое-что принёс.'):
            self.assertNotIn(DASH, prompt(text))

    def test_opening_name_hint_is_not_doubled(self):
        message = prompt('Марина — это моя сестра.', before='Кто там?')
        self.assertIn(OPENING, message)
        self.assertNotIn(DASH, message)
        message = prompt('Марина - это моя сестра.', before='Кто там?')
        self.assertIn(DASH, message)
        self.assertNotIn(OPENING, message)

    def test_punctuation_names(self):
        self.assertEqual(prompt('Добрый день.').count(MARK), 1)

    def test_other_languages_get_no_russian_hint(self):
        for text, code in (('Марина — это ты сделала?', 'uk'), ('Wir sind in der Stadt.', 'de'), ('Estamos en casa.', 'es')):
            message = prompt(text, code)
            self.assertNotIn(DASH, message)
            self.assertNotIn(MARK, message)

    def test_reordered_prompt_keeps_the_hint_and_the_budget(self):
        for budget, wanted in ((dict(words=6), 'use at most 6 words'), (dict(fuller=4), 'Use at least 4 words'),
                               (dict(words=6, fuller=4), 'Use between 4 and 6 words')):
            rules, source = hymt.rules_first(prompt('Марина - это моя сестра.', **budget)).split('[Source Text]\nМарина', 1)
            self.assertIn(DASH, rules)
            self.assertIn(MARK, rules)
            self.assertIn('[Length]', source)
            self.assertIn(wanted, source)


class RussianOnlyRepairTest(unittest.TestCase):
    def test_russian_codes_are_repaired(self):
        for code in ('ru', 'rus'):
            self.assertEqual(russian.spoken_marks('Мы дома.', "We're home, comma.", code), "We're home.")

    def test_other_languages_stay_untouched(self):
        for source, code in (('Wir sind zu Hause.', 'de'), ('Estamos en casa.', 'es'), ('Ми вдома.', 'uk'),
                             ("We're home.", 'en'), ('unknown', None)):
            for english in ("We're home, comma.", 'Comma.'):
                self.assertEqual(russian.spoken_marks(source, english, code), english)
                self.assertIsNone(russian.stray_mark(source, english, code))


if __name__ == '__main__':
    unittest.main()
