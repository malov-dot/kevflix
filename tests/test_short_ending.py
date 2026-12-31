"""A chopped last sentence that the recognizer completes from context."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from relay.actor_pipeline import choose_take
from relay.voice_integrity import short_ending, syllables

RATE = 16000
FIRST = 'He left the station before dawn. '
TEXT = FIRST + 'Good morning.'
CHOPPED = (1.6, -.5, .44)
COMPLETE = (1.6, -.5, .66)


def speech(*parts):
    """Voiced seconds, with pauses as negative numbers, over faint noise."""
    pieces = []
    for seconds in parts:
        t = np.arange(round(abs(seconds)*RATE))/RATE
        pieces.append(.2*np.sin(2*np.pi*180*t)*(seconds > 0))
    samples = np.concatenate(pieces)
    return samples + np.random.default_rng(42).normal(0, .0001, len(samples))


class Signal(unittest.TestCase):
    def check(self, *parts, text=TEXT):
        return short_ending(speech(*parts), RATE, text)

    def test_chopped_and_complete(self):
        self.assertIs(self.check(*CHOPPED), True)
        self.assertIs(self.check(*COMPLETE), False)

    def test_surrounding_silence_changes_nothing(self):
        for parts, expected in ((CHOPPED, True), (COMPLETE, False)):
            with self.subTest(parts=parts):
                self.assertIs(self.check(-.6, *parts, -3.), expected)
                self.assertIs(self.check(*parts, -.4, .02, -.4), expected)      # a click

    def test_tempo(self):
        for speed in (.7, 1.3, 1.6):
            with self.subTest(speed=speed):
                self.assertIs(self.check(1.6/speed, -.5/speed, .66/speed), False)

    def test_no_real_pause(self):
        self.assertIsNone(self.check(2.04))
        self.assertIsNone(self.check(1.6, -.12, .44))
        # A pause inside the earlier sentence says nothing about the last one.
        self.assertIsNone(self.check(.6, -.5, 1.44))

    def test_short_interjections_and_unclear_lengths(self):
        for last in ('Yes.', 'Oh no!', 'Go on.', 'Well, good morning.', 'Room 12 now.', 'The FBI agent.'):
            with self.subTest(last=last):
                self.assertIsNone(self.check(1.6, -.5, .25, text=FIRST+last))
        self.assertIsNone(self.check(*CHOPPED, text='Good morning.'))
        self.assertIsNone(self.check(*CHOPPED, text=None))

    def test_repeated_sentences(self):
        text = FIRST + 'Come with me. Come with me!'
        self.assertIs(self.check(1.6, -.4, .42, -.4, .42, text=text), False)
        self.assertIs(self.check(1.6, -.4, .66, -.4, .40, text=text), True)
        # Without the repetition the same brief ending is worth a second take.
        self.assertIs(self.check(1.6, -.4, .42, -.4, .42, text=FIRST+'Stay with me. Come with me!'), True)

    def test_unusable_audio(self):
        self.assertIsNone(short_ending(np.zeros(RATE*2), RATE, TEXT))
        self.assertIsNone(short_ending(np.full(RATE*2, np.nan), RATE, TEXT))
        self.assertIsNone(short_ending(speech(.3), RATE, TEXT))

    def test_syllables(self):
        for word, count in (('the', 1), ('before', 2), ('people', 2), ('while', 1), ('wanted', 2), ('looked', 1)):
            with self.subTest(word=word):
                self.assertEqual(syllables(word), count)


class SecondTake(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.budget = Mock(return_value=True)

    def take(self, seed, parts, **changes):
        path = self.folder/('%d.wav' % seed)
        sf.write(path, speech(*parts), RATE)
        seconds = sum(map(abs, parts))
        return path, dict(dict(seconds=seconds, requested_text=TEXT, requested_seed=seed), **changes)

    def choose(self, first=CHOPPED, second=COMPLETE, verdict=None, receipt=None, **options):
        self.first = self.take(42, first)
        self.second = self.take(7, second, **(receipt or {}))
        self.render = Mock(return_value=self.second)
        def check(path, _):
            return dict(dict(critical=False, error=0., readback=TEXT, intended=TEXT),
                        **((verdict or {}) if path == self.second[0] else {}))
        return choose_take(*self.first, 6., **{**dict(render=self.render, fit=lambda p, r: (p, r), check=check,
                                                      seeds=(7,), rescue_budget=self.budget), **options})

    def test_complete_second_take_is_preferred(self):
        path, receipt = self.choose()
        self.assertEqual(path, self.second[0])
        self.render.assert_called_once_with(7)
        self.budget.assert_called_once()
        self.assertTrue(receipt['seed_retry']['attempts'][0]['short_ending'])
        self.assertTrue(receipt['seed_retry']['attempts'][0]['accepted'])

    def test_ordinary_take_costs_nothing(self):
        self.assertEqual(self.choose(first=COMPLETE), self.first)
        self.render.assert_not_called()
        self.budget.assert_not_called()

    def test_without_spare_lead_the_first_take_plays(self):
        self.budget.return_value = False
        self.assertEqual(self.choose(), self.first)
        self.assertEqual(self.choose(rescue_budget=None), self.first)
        self.render.assert_not_called()

    def test_no_better_second_take_keeps_the_first(self):
        cases = dict(chopped=dict(second=CHOPPED), unmeasurable=dict(second=(2.3,)),
                     words=dict(verdict=dict(error=.1)), critical=dict(verdict=dict(critical=True)),
                     tail=dict(verdict=dict(readback=FIRST)), unmeasured=dict(verdict=dict(voice_unmeasured=True)),
                     overrun=dict(receipt=dict(seconds=7.)),
                     register=dict(pitch_distance=lambda path: 5. if path == self.second[0] else 1.))
        for name, options in cases.items():
            with self.subTest(name=name):
                path, receipt = self.choose(**options)
                self.assertEqual(path, self.first[0])
                self.assertTrue(receipt['seed_retry']['accepted'])
                self.assertFalse(receipt.get('voice_retry_unsafe'))

    def test_failed_render_keeps_the_first(self):
        path, receipt = self.choose(render=Mock(side_effect=RuntimeError('silent take')), recoverable=lambda error: True)
        self.assertEqual(path, self.first[0])
        self.assertTrue(receipt['seed_retry']['accepted'])


if __name__ == '__main__':
    unittest.main()
