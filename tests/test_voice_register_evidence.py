"""Brief edge overlaps, and low clones without a measurable fundamental."""
import unittest
from unittest.mock import patch

import numpy as np

from relay.voice_integrity import VoiceCheck, defect, odd_harmonics, profile, retry_voicing, solo_after_overlap

RATE = 16000
HIGH = dict(low=0., high=-20., pitch=266.67, fundamental=275, harmonics=.8, voiced_fraction=.8,
            review_pitch=266.67, review_upper=280., regular=.91, strong=.96, weak=.05)
# The upper quartile stays high, so the older retry rules remain silent.
LOW = dict(HIGH, pitch=149.57, fundamental=None, harmonics=.8, review_pitch=149.57, review_upper=260.,
           regular=.87, strong=.92)
RASPY = dict(HIGH, pitch=None, fundamental=None, harmonics=None, regular=.49, weak=.45, high=-30.)


def tone(hz, harmonics, seconds=2):
    t = np.arange(RATE*seconds)/RATE
    return sum(.1/k*np.sin(2*np.pi*hz*k*t) for k in harmonics)


class EdgeOverlap(unittest.TestCase):
    def setUp(self):
        self.cue = dict(id='a', language='ru', start=1., end=3., overlapped=False, turn_overlap=False,
                        overlap_intervals=[[1., 1.026]])
        self.guard = VoiceCheck('ru')

    def voice(self, a=1.026, b=3., **meta):
        return dict(reference='ref', actor_id='line-a', source_intervals=[[a, b]],
                    line_reference=dict(dict(cue_id='a', raw_turn=None, source_interval=[a, b],
                        transcript_basis='reference-only-expanded-or-trimmed'), **meta))

    def issue(self, voice=None, **changes):
        receipt = dict(engine='VoxCPM2/audio.cpp', voice=voice or self.voice())
        with patch.object(self.guard, 'read', side_effect=lambda path, _: HIGH if path == 'ref' else RASPY):
            return self.guard.issue(dict(self.cue, **changes), 'take', receipt)

    def test_unlabelled_edge_outside_the_reference_is_checked(self):
        self.assertEqual(self.issue(), 'irregular_spectral_loss')
        self.assertEqual(self.issue(self.voice(1.026-5e-7)), 'irregular_spectral_loss')
        self.assertEqual(self.issue(overlap_relaxed='no_second_transcribed_line'), 'irregular_spectral_loss')

    def test_real_overlap_and_singing_stay_excluded(self):
        for changes in (dict(overlapped=True), dict(turn_overlap=True), dict(singing=True),
                        dict(overlap_relaxed='other')):
            with self.subTest(changes=changes):
                self.assertIsNone(self.issue(**changes))
        for flag in ('overlapped', 'turn_overlap'):
            self.assertFalse(solo_after_overlap(dict(self.cue, **{flag: True}), self.voice()))
        # Too long without a label, whether in one piece or several.
        for spans in ([[1., 1.2]], [[1., 1.07], [1.1, 1.17]]):
            self.assertIsNone(self.issue(self.voice(1.2), overlap_intervals=spans))

    def test_reference_still_needs_every_proof(self):
        for voice in (self.voice(1.02), self.voice(1.), self.voice(1.026, 1.9), self.voice(1.026, 3.1),
                      self.voice(raw_turn=[0., 4.]), self.voice(cue_id='b'), self.voice(transcript_basis='other'),
                      dict(self.voice(), actor_id='speaker-001'), dict(self.voice(), source_intervals=[[1., 3.]])):
            with self.subTest(voice=voice):
                self.assertIsNone(self.issue(voice))


class MissingFundamental(unittest.TestCase):
    def test_strong_support_is_a_fault_and_weak_support_a_retry(self):
        self.assertEqual(defect(HIGH, LOW), 'register_shift')
        for share, retry in ((.4, True), (.2, False), (None, False)):
            with self.subTest(share=share):
                take = dict(LOW, harmonics=share)
                self.assertIsNone(defect(HIGH, take))
                self.assertEqual(retry_voicing(HIGH, take), retry)

    def test_near_octave_only_compares_another_seed(self):
        ref = dict(HIGH, pitch=295., review_pitch=295.)
        self.assertIsNone(defect(ref, LOW))
        self.assertTrue(retry_voicing(ref, LOW))

    def test_uncertain_reference_or_profile_without_harmonics(self):
        self.assertIsNone(defect(dict(HIGH, fundamental=None), LOW))
        self.assertFalse(retry_voicing(dict(HIGH, fundamental=None, harmonics=None), LOW))
        old = {k: v for k, v in LOW.items() if k != 'harmonics'}
        self.assertIsNone(defect(HIGH, old))
        self.assertFalse(retry_voicing(HIGH, old))

    def test_measured_from_audio(self):
        ref = profile(tone(266.67, range(1, 9)), RATE)
        take = profile(tone(149.57, range(2, 13)), RATE)
        self.assertAlmostEqual(ref['pitch'], 266.67, delta=4)
        self.assertTrue(ref['fundamental'])
        self.assertAlmostEqual(take['pitch'], 149.57, delta=3)
        self.assertIsNone(take['fundamental'])
        self.assertGreater(take['harmonics'], .9)
        self.assertEqual(defect(ref, take), 'register_shift')
        self.assertIsNone(defect(ref, ref))
        self.assertFalse(retry_voicing(ref, ref))

    def test_higher_voice_read_too_low_has_no_support(self):
        noise = np.random.default_rng(42).normal(0, .001, RATE*2)
        for multiple in (2, 3):
            samples = tone(149.57*multiple, range(1, 9)) + noise
            frames = samples.reshape(-1, 640)
            self.assertLess(odd_harmonics(frames, np.full(len(frames), 149.57)), .1)
        # Isolated tones an octave apart confirm nothing either.
        samples = sum(tone(hz, [1]) for hz in (200, 400, 800, 1600))
        self.assertLess(profile(samples, RATE)['harmonics'], .1)


if __name__ == '__main__':
    unittest.main()
