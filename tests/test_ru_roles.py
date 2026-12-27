"""CPU-only regression examples for timing, short speech and Russian meaning."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from relay import actor_pipeline as actors, language, russian
from relay.movie_pipeline import analysis_warmup


class DialogueTests(unittest.TestCase):
    def test_dative_and_negation(self):
        source = 'А кому же я не понравлюсь?'
        self.assertEqual(russian.spoken_clause(source), ('', "Who wouldn't like me?"))
        self.assertEqual(russian.spoken_clause('Кому мы нравимся?'), ('', 'Who likes us?'))
        self.assertIsNone(russian.spoken_clause('Кому я нравишься?'))
        self.assertIsNone(russian.spoken_clause('Кому ты нравишься больше?'))
        self.assertEqual(russian.problem(source, "Who wouldn't I like?"), 'reversed_liking')
        self.assertEqual(russian.problem(source, 'Who likes me?'), 'changed_polarity')
        self.assertIsNone(russian.problem(source, "Who wouldn't like me?"))

    def test_proposal_survives_shortening(self):
        source = 'Решайте судьбу мою несчастную, прошу вас руку и сердце.'
        self.assertTrue(russian.problem(source, 'Take me as your wife.'))
        self.assertIsNone(russian.spoken_clause('Я не прошу руки и сердца.'))
        self.assertIsNone(russian.spoken_clause('Он сказал, я прошу руки и сердца.'))
        backend = Mock()
        backend.translation_engine.return_value = 'qwen3'
        backend._qwen3_translate.return_value = [('Decide my fate', 'stub')]
        for budget in (None, 7):
            rows = [('Кому же я не понравлюсь?', 'ru'), dict(text=source, language='ru', max_words=budget),
                    ('Wait.', 'en')]
            answers = language.LanguageTools.english_batch(backend, rows)
            self.assertEqual([row[0] for row in answers],
                             ["Who wouldn't like me?", 'Decide my fate. Will you marry me?', 'Wait.'])
            self.assertIsNone(russian.problem(source, answers[1][0]))
        backend._qwen3_translate.assert_called_with([('Решайте судьбу мою несчастную', 'ru', 3)])

    def test_performance_or_spoken_line(self):
        self.assertTrue(russian.performed_french('Мадемуазель, бонжур, мерси!'))
        self.assertFalse(russian.performed_french('Мадам, я сказал бонжур и мерси.'))
        self.assertFalse(russian.performed_french('Мадам, пардон!'))

    def test_probe_must_be_uncontested(self):
        line = dict(id='a', start=1.20, end=1.88)
        turns = [dict(start=1.02, end=1.68, speaker='A')]
        self.assertEqual(actors.short_turn_probe(line, turns, [line], 'A'), (1.02, 1.88))
        other = dict(id='b', start=1, end=1.14, speaker='B')
        self.assertEqual(actors.short_turn_probe(line, turns, [line, other], 'A'), (1.20, 1.88))
        self.assertEqual(actors.short_turn_probe(line, turns+[other], [line], 'A'), (1.20, 1.88))

    def test_only_bridge_sung_audio(self):
        for speech, expected in ((.17, True), (.7, False)):
            lines = [dict(id=i, start=i, end=i+1, nonverbal='singing_label' if i!=1 else None)
                     for i in range(3)]
            evidence = {1: dict(events=dict(Speech=speech, Music=.3, Singing=.09))}
            actors.protect_song_phrases(lines, evidence)
            self.assertEqual(bool(lines[1].get('unclear')), expected)

    def test_skip_only_redundant_warmup(self):
        worker = Mock(generic=False)
        worker.language._russian_recognizer.return_value = None
        with tempfile.TemporaryDirectory() as tmp, patch('relay.speakers.diarize') as fallback:
            worker.speakers.start_diart.return_value = True
            analysis_warmup.run(worker, False, Path(tmp), part='first')
            fallback.assert_not_called()
            worker.speakers.start_diart.side_effect = RuntimeError('offline')
            analysis_warmup.run(worker, False, Path(tmp), part='first')
            fallback.assert_called_once()
