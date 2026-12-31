"""A chopped last sentence after a noisy pause, and a name misspelled in both takes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from relay.actor_pipeline import choose_take
from relay.voice_integrity import short_ending

RATE = 16000
TEXT = 'He left the station before dawn. Good morning.'
# Measured on a missed take: dB relative to its loud parts, every 100 ms.
MISSED = [-52,-44,2,1,0,-8,0,-2,-6,-5,-2,-3,-3,-4,-33,-34,-34,-32,-31,-25,0,-3,-4,-3,-9,-12,
          -28,-27,-26,-26,-25,-24,-24,-24,-8,-3,-9,-19,-57]
NAMED = 'Ofelia left the station before dawn. Good morning.'
HEARD = 'Ophelia left the station before dawn. Good morning.'
CHOPPED = (1.6, -.8, .36)
COMPLETE = (1.6, -.8, .66)


def contour(levels):
    """A tone following levels in dB, one per 100 ms."""
    t = np.arange(len(levels)*RATE//10)/RATE
    db = np.interp(t, (np.arange(len(levels))+.5)/10, levels)
    return .12*10**(db/20)*np.sin(2*np.pi*200*t)


def speech(*parts, noise=.008):
    """Voiced seconds, with pauses as negative numbers, over noise 25 dB lower."""
    pieces = []
    for seconds in parts:
        t = np.arange(round(abs(seconds)*RATE))/RATE
        pieces.append(.2*np.sin(2*np.pi*180*t)*(seconds > 0))
    samples = np.concatenate(pieces)
    return samples + np.random.default_rng(42).normal(0, noise, len(samples))


class NoisyPause(unittest.TestCase):
    def test_missed_take(self):
        text = 'He left the station long before dawn today. Good morning.'      # 11 and 3 syllables, as measured
        self.assertIs(short_ending(contour(MISSED), RATE, text), True)

    def test_chopped_and_complete(self):
        for parts, expected in ((CHOPPED, True), (COMPLETE, False)):
            with self.subTest(parts=parts):
                self.assertIs(short_ending(speech(*parts), RATE, TEXT), expected)
                self.assertIs(short_ending(speech(-.3, *parts, -.4), RATE, TEXT), expected)

    def test_brief_dip_is_not_a_pause(self):
        self.assertIsNone(short_ending(speech(1.6, -.3, .36), RATE, TEXT))

    def test_soft_words_are_not_noise(self):
        steady, soft = [-25]*8, [-22,-50]*4
        self.assertIs(short_ending(contour([0]*14+steady+[-3]*3), RATE, TEXT), True)
        self.assertIsNone(short_ending(contour([0]*14+soft+[-3]*3), RATE, TEXT))


class MisspelledName(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def take(self, seed, parts, seconds=None):
        path = self.folder/('%d.wav' % seed)
        sf.write(path, speech(*parts), RATE)
        return path, dict(seconds=seconds or sum(map(abs, parts)), requested_text=NAMED, requested_seed=seed)

    def choose(self, second=COMPLETE, seconds=None, both=None, verdict=None, **options):
        self.first, self.second = self.take(42, CHOPPED), self.take(7, second, seconds)
        def check(path, _):
            return dict(dict(critical=False, error=.125, readback=HEARD, intended=NAMED), **(both or {}),
                        **((verdict or {}) if path == self.second[0] else {}))
        return choose_take(*self.first, 6., render=Mock(return_value=self.second), fit=lambda p, r: (p, r),
                           check=check, seeds=(7,), rescue_budget=Mock(return_value=True), **options)

    def test_same_readback_can_win(self):
        path, receipt = self.choose()
        self.assertEqual(path, self.second[0])
        self.assertTrue(receipt['seed_retry']['accepted'])
        self.assertTrue(receipt['seed_retry']['attempts'][1]['same_readback'])

    def test_exact_readback_can_win(self):
        self.assertEqual(self.choose(verdict={'error': 0., 'readback': NAMED})[0], self.second[0])

    def test_otherwise_the_first_take_stays(self):
        def closer(path):
            return 1. if path == self.second[0] else 5.
        def further(path):
            return 5. if path == self.second[0] else 1.
        cases = dict(chopped=dict(second=CHOPPED), chopped_with_closer_pitch=dict(second=CHOPPED, pitch_distance=closer),
                     register=dict(pitch_distance=further), overrun=dict(seconds=7.),
                     ending=dict(both={'error': .25, 'readback': HEARD.replace('morning', 'mourning')}))
        for name, options in cases.items():
            with self.subTest(name=name):
                path, receipt = self.choose(**options)
                self.assertEqual(path, self.first[0])
                self.assertTrue(receipt['seed_retry']['attempts'][0]['short_ending'])
                self.assertTrue(receipt['seed_retry']['accepted'])

    def test_other_or_worse_words_keep_the_first(self):
        for verdict in ({'readback': HEARD.replace('Ophelia', 'Amelia')}, {'readback': None}, {'error': .2},
                        {'critical': True}, {'voice_unmeasured': True}):
            with self.subTest(verdict=verdict):
                self.assertEqual(self.choose(verdict=verdict)[0], self.first[0])


if __name__ == '__main__':
    unittest.main()
