"""Offline recognition review with synthetic audio and no loaded speech model."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from relay import recognition_review as review
from relay.beta_line_ledger import Superseded
from relay.movie_faults import MovieCancelled, MovieResourceWait


def word(text, a, b):
    return dict(text=' '+text, start=a, end=b, probability=.9)


def reading(offset=0., middle=None):
    words = [word('Вчера', 1., 1.4)] + (middle or [word('передоговой', 1.4, 2.9)]) + [word('поработали.', 3., 3.6)]
    return [dict(start=1.-offset, end=3.6-offset, text=' '.join(w['text'].strip() for w in words),
                 words=[dict(w, start=w['start']-offset, end=w['end']-offset) for w in words])]


class CrosscheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.audio = np.full((48000*5, 2), .08, dtype='float32')
        self.initial = reading()
        self.turns = [dict(start=30., end=34., speaker='one')]
        self.fresh = [word('перед', 1.4, 1.92), word('дорогой', 1.93, 2.9)]
        self.reread = Mock(side_effect=lambda a,b,raw: reading(a, self.fresh))
        self.client = Mock()
        self.client.speech.return_value = (reading(.62, self.fresh), {'language':'ru'})
        self.available = Mock(return_value=True)

    def run_review(self):
        return review.recover(self.initial, self.turns, 30, 30, 35, 5., self.reread,
                              self.audio, 48000, self.folder, self.client, self.available)

    def test_two_timed_readings_agree_without_moving_neighbours(self):
        def inspect(path, language, vad):
            self.assertEqual((language, vad), ('ru', False))
            wave, rate = sf.read(path)
            self.assertEqual((wave.ndim, rate), (1, 16000))
            self.assertAlmostEqual(float(wave.mean()), .08, places=3)
            return reading(.62, self.fresh), {'language':'ru'}
        self.client.speech.side_effect = inspect
        corrected, checks = self.run_review()
        self.assertTrue(checks[0]['adopted'])
        self.assertEqual(corrected[0]['text'], 'Вчера перед дорогой поработали.')
        self.assertEqual(corrected[0]['words'][1]['start'], 1.4)
        self.assertEqual(corrected[0]['words'][2]['end'], 2.9)
        self.assertEqual(self.initial, reading())
        self.assertEqual(self.available.call_count, 2)
        self.assertFalse(list(self.folder.iterdir()))

    def test_second_reading_must_match_both_words_and_times(self):
        for alternate in ([word('передовой',1.4,2.9)],
                          [word('перед',1.4,1.75), word('дорогой',1.8,2.9)]):
            with self.subTest(alternate=alternate):
                self.client.speech.return_value = reading(.62, alternate), {'language':'ru'}
                result, checks = self.run_review()
                self.assertIs(result, self.initial)
                self.assertFalse(checks[0]['adopted'])
                self.assertFalse(list(self.folder.iterdir()))

    def test_first_reading_uncertain_or_protected_skips_mix(self):
        for row in (reading(.88), reading(.88, [word('не',1.4,1.6), word('передовой',1.6,2.9)]),
                    reading(.88, [word('Передовой',1.4,2.9)]), reading(.88, [word('совсем',1.4,2.9)])):
            self.reread.side_effect = None
            self.reread.return_value = row
            self.assertIs(self.run_review()[0], self.initial)
        self.client.speech.assert_not_called()

    def test_no_extra_calls_without_fresh_lead_or_isolated_turn(self):
        self.available.return_value = False
        self.assertIs(self.run_review()[0], self.initial)
        self.available.return_value = True
        self.turns.append(dict(start=31., end=32., speaker='other'))
        self.assertIs(self.run_review()[0], self.initial)
        self.reread.assert_not_called()
        self.turns.pop()
        self.available.side_effect = [True, False]
        self.assertIs(self.run_review()[0], self.initial)
        self.client.speech.assert_not_called()

    def test_optional_failure_retains_input_without_losing_controls(self):
        self.client.speech.side_effect = RuntimeError('optional reading unavailable')
        result, checks = self.run_review()
        self.assertIs(result, self.initial)
        self.assertEqual(checks[0]['error'], 'RuntimeError')
        for error in (MovieCancelled('stop', 'cancel'), MovieResourceWait('resource', 'hold'),
                      MemoryError(), Superseded('new claim')):
            with self.subTest(error=error):
                wrapper = RuntimeError('wrapper')
                wrapper.__cause__ = error
                self.client.speech.side_effect = wrapper
                with self.assertRaises(type(error)):
                    self.run_review()
                self.assertFalse(list(self.folder.iterdir()))

    def test_speech_uncertain_or_outside_claim_is_untouched(self):
        for flag in ('singing','overlapped','unclear','nonverbal','recognition_pass'):
            self.initial = [dict(reading()[0], **{flag:True})]
            self.assertIs(self.run_review()[0], self.initial)
        self.initial = reading()
        self.assertEqual(list(review._candidates(self.initial,self.turns,30.,32.,35.)), [])
        self.reread.assert_not_called()
