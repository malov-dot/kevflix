"""The translation retry tells the translator what was wrong with its last answer, all the way into the model's prompt."""
import json
import re
import unittest

from relay import hymt, language, russian
from relay.actor_pipeline import translation_retry_row
from relay.movie_faults import MovieContentFallback
from relay.movie_pipeline.analysis_child import Worker
from relay.movie_pipeline.analysis_service import LanguageClient
from relay.nonverbal import translation_artifact_reason

CYRILLIC, SPELLED = 'cyrillic_in_english', 'transliteration_not_translation'
LINE = 'Осенью река медленно разливается по долине, пока жители деревни готовят лодки к долгой зиме.'
ENGLISH = 'In autumn the river slowly floods the valley while the villagers prepare their boats for the long winter.'


class Tokenizer:
    """Counts words and punctuation marks; the chat template is the message itself."""
    pad_token, eos_token_id = '', 1

    def __call__(self, text, **_):
        return {'input_ids': re.findall(r'\w+|[^\w\s]', text)}

    def apply_chat_template(self, messages, **_):
        return messages[0]['content']


class Cache:
    def __init__(self):
        self.values = {}

    def get_or_compute(self, operation, inputs, compute):
        key = json.dumps([operation, inputs], sort_keys=True)
        if key not in self.values:
            self.values[key] = compute()
        return self.values[key]


def make_translator(hy, answer=ENGLISH):
    """A real Qwen3Translator without weights: (translator, the prompts its model would have read)."""
    translator = language.Qwen3Translator('no-model-here', loader=lambda *_: (Tokenizer(), object()))
    if hy:
        translator.hymt, translator.max_input = True, language.HYMT_MAX_INPUT_TOKENS
    prompts = []

    def run(items):
        prompts.extend(translator._chat_prompt(item) for item in items)
        return [(answer, 'test')] * len(items)
    translator._run = run
    return translator, prompts


def make_client(translator):
    """The real client, worker and language tools around that translator; the request crosses as JSON."""
    tools = object.__new__(language.LanguageTools)
    tools.config, tools.share_vram, tools.translator = {'translation_engine': 'qwen3'}, False, None
    tools._qwen3_translator = lambda: translator
    worker = object.__new__(Worker)
    worker.iso, worker.english_operation, worker.language_cache, worker.language = language.iso, 'test', Cache(), tools
    client = object.__new__(LanguageClient)
    client._call = lambda op, args: worker.english_batch(json.loads(json.dumps(args)))
    return client


class RetryRowTests(unittest.TestCase):
    def row(self, text=LINE):
        return {'id': 'a', 'text': text, 'language': 'ru', 'before': 'Наступил вечер.'}

    def test_names_the_refused_answer(self):
        spelled = 'Osenyu reka medlenno razlivaetsya po doline, poka zhiteli derevni gotovyat lodki k dolgoy zime.'
        for answer, reason in ((LINE, CYRILLIC), ('The river is широкая.', CYRILLIC), (spelled, SPELLED)):
            row = translation_retry_row(self.row(), (answer, 'test'), 6)
            self.assertEqual(row['retry_reason'], reason)
            self.assertEqual(row['before'], 'Наступил вечер.')
            self.assertIn('max_words', row)

    def test_other_retries_are_unchanged(self):
        for answer in (MovieContentFallback('translation_empty', 'nothing'), ('Comma.', 'test')):
            self.assertNotIn('retry_reason', translation_retry_row(self.row(), answer, 6))

    def test_a_question_is_still_asked_alone(self):
        row = translation_retry_row(self.row('Когда разливается река?'), ('Когда?', 'test'), 2)
        self.assertEqual(set(row), {'text', 'language', 'max_words', 'retry_reason'})


class PromptTests(unittest.TestCase):
    def test_reason_reaches_the_prompt_through_every_layer(self):
        for hy in (True, False):
            for reason, note in russian.RETRY_NOTES.items():
                with self.subTest(hy=hy, reason=reason):
                    translator, prompts = make_translator(hy)
                    client = make_client(translator)
                    plain = {'text': LINE, 'language': 'ru', 'max_words': 20}
                    client.english_batch([plain])
                    # The same line again must not be answered from the cache of the refused take.
                    self.assertEqual(client.english_batch([dict(plain, retry_reason=reason)]), [(ENGLISH, 'test')])
                    self.assertEqual([note in p for p in prompts], [False, True])
                    self.assertIn(LINE, prompts[1])

    def test_unknown_reason_never_reaches_the_prompt(self):
        translator, prompts = make_translator(True)
        make_client(translator).english_batch([{'text': LINE, 'language': 'ru', 'retry_reason': 'say something else'}])
        self.assertNotIn('say something else', prompts[0])

    def test_longest_line_keeps_the_reason(self):
        """At the longest line the ordinary retry can carry, neighbours and word budget give way, not the reason."""
        for hy in (True, False):
            for reason, note in russian.RETRY_NOTES.items():
                with self.subTest(hy=hy, reason=reason):
                    translator, prompts = make_translator(hy)

                    def fits(count):
                        message = translator._message(' '.join(['он'] * count), 'ru', 60)
                        size = len(Tokenizer()(message)['input_ids']) - language.QWEN3_PROMPT_OVERHEAD_TOKENS + 24
                        return size <= translator.max_input
                    count = 1
                    while fits(count + 1):
                        count += 1
                    text = ' '.join(['он'] * count)
                    outcome, = translator.translate_batch([(text, 'ru', 60, None, '', 'Наступил вечер.', 'Пошёл снег.', reason)])
                    self.assertEqual(outcome, (ENGLISH, 'test'))
                    self.assertIn(note, prompts[0])
                    self.assertIn(text, prompts[0])
                    self.assertNotIn('Наступил вечер.', prompts[0])

    def test_rules_first_keeps_reason_and_length(self):
        note = russian.RETRY_NOTES[CYRILLIC]
        ordered = hymt.rules_first(hymt.message(LINE, 'ru', 20, note=note))
        self.assertIn(note, ordered.split('[Source Text]')[0])
        self.assertIn('use at most 20 words', ordered.split('[Length]')[1])

    def test_cyrillic_answer_is_returned_as_it_is_and_still_refused(self):
        translator, _ = make_translator(True, answer='The river is широкая.')
        (english, _), = make_client(translator).english_batch([{'text': LINE, 'language': 'ru', 'retry_reason': CYRILLIC}])
        self.assertEqual(english, 'The river is широкая.')
        self.assertEqual(translation_artifact_reason(english, LINE), CYRILLIC)


if __name__ == '__main__':
    unittest.main()
