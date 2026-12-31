"""Rhythm analysis stays tied to the backing track across ASR and window offsets."""
import unittest

import numpy as np

from relay.chorus import scored_repeat


class ChorusClock(unittest.TestCase):
    def setUp(self):
        self.noise = np.random.default_rng(0).normal(0, .1, 15000).astype('float32')
        self.backing = self.noise.copy()
        self.backing[250::1000] += .6

    def classify(self, backing, jitter=0, offset=0):
        cues = []
        for i in range(7):
            start = .2 + 2*i + jitter/1000
            words = [dict(text=word, start=start+.3*j) for j,word in
                     enumerate('one two three four five six'.split())]
            cues.append(dict(start=start, end=start+1.9, words=words))
        return scored_repeat(cues, backing[offset:], 1000, offset/1000)

    def test_millisecond_jitter_preserves_synchronized_refrain(self):
        for ms in range(10):
            with self.subTest(ms=ms):
                result = self.classify(self.backing, jitter=ms)
                self.assertIsNotNone(result)
                self.assertEqual(result[2], set(range(7)))

    def test_unrelated_backing_remains_unprotected(self):
        for ms in range(10):
            with self.subTest(ms=ms):
                self.assertIsNone(self.classify(self.noise, jitter=ms))

    def test_offset_window_uses_same_soundtrack_clock(self):
        expected = self.classify(self.backing)
        self.assertIsNotNone(expected)
        for offset in (1, 7, 13, 55):
            self.assertEqual(self.classify(self.backing, offset=offset), expected)
