"""One bounded extra take when every approved take has an unsafe voice."""
import unittest
from unittest.mock import MagicMock, Mock, patch

from relay.actor_pipeline import _tail_tokens, choose_take, take_verdict, voice_rescue_text
from relay.voice_integrity import VoiceCheck

WORDS = 'We found the keys.'
VARIED = 'We found the keys...'
FAULT = dict(critical=True, voice_issue='register_shift', readback_skipped=True)
CLEAN = dict(readback='We found the keys', error=0.)


class Unavailable(Exception):
    pass


class VoiceRescue(unittest.TestCase):
    def choose(self, verdicts, *, budget=True, seconds=1.8, fail=False):
        """verdicts: path -> check result. Paths are first, seed-7 and rescue."""
        self.rendered = []
        self.budget = Mock(return_value=budget)

        def render(seed, text=None):
            self.rendered.append((seed, text))
            if text and fail:
                raise Unavailable()
            return ('rescue' if text else 'seed-%d' % seed), dict(
                requested_text=text or WORDS, text=text or WORDS, seconds=seconds, requested_seed=seed)
        return choose_take('first', dict(requested_text=WORDS, seconds=seconds, requested_seed=42), 2.,
                           render=render, fit=lambda *args: args, seeds=(7,), repair_failed_voice=True,
                           check=lambda path, _: verdicts.get(path, FAULT), rescue_budget=self.budget,
                           recoverable=lambda error: isinstance(error, Unavailable))

    def assert_original(self, result, attempts):
        path, receipt = result
        self.assertEqual(path, 'first')
        self.assertTrue(receipt['voice_retry_unsafe'])
        self.assertEqual(len(receipt['seed_retry']['attempts']), attempts)

    def test_same_words_on_an_approved_seed_after_two_faults(self):
        path, receipt = self.choose({'rescue': CLEAN})
        self.assertEqual(path, 'rescue')
        self.assertEqual(self.rendered, [(7, None), (42, VARIED)])
        self.budget.assert_called_once_with(.8)
        self.assertNotIn('voice_retry_unsafe', receipt)
        self.assertTrue(receipt['seed_retry']['accepted'])
        # The line's own text is unchanged, so no new wording is adopted.
        self.assertEqual((receipt['requested_text'], receipt['text']), (WORDS, WORDS))
        self.assertNotIn('concise', receipt)
        self.assertEqual(receipt['voice_rescue'], {'text': VARIED})

    def test_original_stays_when_the_extra_take_is_unsafe(self):
        for verdict in (FAULT, dict(CLEAN, voice_unmeasured=True), dict(CLEAN, critical=True),
                        dict(readback='We found the', error=.25), dict(readback='They lost it', error=1.),
                        dict(error=0.)):
            with self.subTest(verdict=verdict):
                self.assert_original(self.choose({'rescue': verdict}), 3)
                self.assertEqual(len(self.rendered), 2)

    def test_unavailable_extra_take_keeps_the_original(self):
        self.assert_original(self.choose({'rescue': CLEAN}, fail=True), 3)

    def test_no_extra_take_without_need_lead_or_room(self):
        self.assertEqual(self.choose({'seed-7': CLEAN})[0], 'seed-7')
        self.budget.assert_not_called()
        self.assertEqual(self.choose({'first': CLEAN})[0], 'first')
        self.budget.assert_not_called()
        self.assert_original(self.choose({'rescue': CLEAN}, budget=False), 2)
        self.assertEqual(self.rendered, [(7, None)])
        self.assert_original(self.choose({'rescue': CLEAN}, seconds=2.6), 2)
        self.budget.assert_not_called()

    def test_only_closing_punctuation_changes(self):
        for text, expected in ((WORDS, VARIED), ('Stop!', 'Stop.'), ('Wait...', 'Wait.'), ('Wait…', 'Wait.'),
                               ('Who are you?', 'Who are you...?'), ('What?!', 'What?'), ('Go on', 'Go on.')):
            self.assertEqual(voice_rescue_text(text), expected)
            self.assertEqual(_tail_tokens(expected), _tail_tokens(text))
        for text in (None, '', '...', '?!'):
            self.assertIsNone(voice_rescue_text(text))


class CheckOnce(unittest.TestCase):
    def setUp(self):
        self.read = Mock(return_value=dict(critical_readback_issues=[], readback_word_error=0., readback=WORDS))
        self.voice = Mock()
        self.voice.issue.return_value = 'register_shift'
        self.voice.measured.return_value = True
        self.voice.review.return_value = False

    def verdict(self, **options):
        return take_verdict(dict(id='a', english=WORDS), 'take', {}, read=self.read, voice_check=self.voice, **options)

    def test_faulty_voice_is_not_read_back(self):
        result = self.verdict(voice_first=True)
        self.assertEqual((result['critical'], result['voice_issue']), (True, 'register_shift'))
        self.read.assert_not_called()

    def test_clean_voice_and_other_callers_still_read_back(self):
        self.assertEqual(self.verdict()['readback'], WORDS)
        self.voice.issue.return_value = None
        result = self.verdict(voice_first=True)
        self.assertEqual((result['critical'], result['readback'], result['intended']), (False, WORDS, WORDS))
        self.assertEqual(self.read.call_count, 2)

    def test_unsupported_audio_is_opened_once(self):
        audio = MagicMock()
        audio.__enter__.return_value = Mock(samplerate=8000, channels=1)
        audio.__exit__.return_value = False
        check = VoiceCheck('ru')
        with patch('soundfile.SoundFile', return_value=audio) as opened:
            self.assertIsNone(check.read('take.wav', 'digest'))
            self.assertIsNone(check.read('take.wav', 'digest'))
        opened.assert_called_once()


if __name__ == '__main__':
    unittest.main()
