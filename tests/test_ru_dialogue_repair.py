import unittest
from unittest.mock import Mock

from relay import actor_pipeline as ap, russian, russian_corrections as rc
from relay.nonverbal import nonverbal_audio_reason


class DialogueRepair(unittest.TestCase):
    def test_intensifier_with_object_only(self):
        self.assertEqual(russian.normalize('Я смерть люблю книги.'), 'Я очень люблю книги.')
        self.assertEqual(russian.problem('Я смерть люблю книги.', 'I love death, books.'), 'literal_intensifier')
        for words in ('Я люблю смерть.', 'Я смерть люблю.', 'Свою смерть люблю.'):
            self.assertEqual(russian.normalize(words), words)

    def test_speech_over_choir(self):
        features = dict(pitch_range_semitones=9, longest_held_note_s=.18, voiced_fraction=.4)
        def reason(speech):
            return nonverbal_audio_reason(features, dict(Speech=speech, Choir=.22),
                                          text='Сегодня мы идём в магазин', duration=2)
        self.assertIsNone(reason(.68))
        self.assertEqual(reason(.15), 'singing_label')
        features['longest_held_note_s'] = 1.4
        self.assertTrue(reason(.70))

    def test_review_requires_unique_time_text_language_and_valid_english(self):
        lines = [dict(id=i, start=i*2, text='Стой!', language='ru') for i in range(2)]
        entry = dict(at=2, source='Стой!', english='Stop!')
        model = Mock(return_value=[('Wait!', 'model')])
        answers = rc.translated_batch(lines, lines, dict(reviewed_lines=[entry]), model)
        self.assertEqual(answers, [('Wait!', 'model'), ('Stop!', 'reviewed-russian-speech')])
        model.assert_called_once_with([dict(text='Стой!', language='ru')])
        for items in ([entry, entry], [dict(entry, at=9)], [dict(entry, source='Стоп!')],
                      [dict(entry, english='line\nbreak')], [dict(entry, english='Стой!')]):
            model.return_value = [('Wait!', 'model')]*2
            self.assertEqual(rc.translated_batch(lines, lines, dict(reviewed_lines=items), model),
                             model.return_value)
        self.assertFalse(rc.reviewed(dict(reviewed_lines=[entry]), [dict(lines[1], language='en')]))

    def test_silence_and_wrong_scene_stay_untouched(self):
        c = dict(id=1, language='ru', start=10, text='Шум', unclear=True, nonverbal='no_signal')
        doc = dict(reviewed_lines=[dict(at=10, source='Шум', kind='dialogue')])
        self.assertFalse(rc.classify(doc, [c], {1:{}}))
        c['nonverbal'] = 'singing_label'
        self.assertTrue(rc.classify(doc, [c], {1:{}}))
        self.assertFalse(c['unclear'])

    def test_pitch_rescue_requires_real_speaker_agreement(self):
        import numpy as np
        rate = 16000
        def line(i, start, end):
            return dict(id=i, start=start, end=end, words=[dict(start=start, end=end)])
        short, donor = line('a',0,.5), line('b',1,2.8)
        samples = np.sin(np.arange(rate*3)*2*np.pi*180/rate)
        def retry(speaker='A', coverage=.5):
            turns = [dict(start=0, end=coverage, speaker=speaker), dict(start=1, end=3, speaker='A')]
            return ap.retry_pitch_donors([short,donor], {'a':'reference_too_short'}, {},
                                          lambda c:True, turns, samples, 0, rate)
        self.assertEqual(retry()['a']['donor'], 'b')
        self.assertFalse(retry('B'))
        self.assertFalse(retry(coverage=.1))
        donor['film_speaker'], short['film_speaker'] = 'actorB', 'actorA'
        self.assertFalse(retry())
        self.assertIsNone(ap._periodic_pitch(np.zeros(rate), rate))

    def test_plan_pace_before_voice(self):
        self.assertEqual(ap.overlong_translation("Where did you put my keys?", 1.2), (2,3))
        self.assertIsNone(ap.overlong_translation("Where are they?", 1.2))
