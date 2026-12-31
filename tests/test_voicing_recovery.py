"""Dry voice rechecks require independent evidence and a faithful alternate."""
import unittest

import numpy as np

from relay.actor_pipeline import choose_take
from relay.voice_integrity import defect, profile, retry_voicing


def tone(hz):
    phase = 2 * np.pi * hz * np.arange(16000) / 16000
    return profile(.16 * np.sin(phase) + .06 * np.sin(phase * 2), 16000)


class VoicingRecovery(unittest.TestCase):
    def setUp(self):
        self.ref = dict(tone(155), regular=.89, strong=.95, voiced_fraction=.82,
                        weak=.08, high=-19, low=3)
        # Some vowels survived, but most of the voiced frames were lost.
        self.rough = dict(self.ref, regular=.52, strong=.69, weak=.36,
                          voiced_fraction=.25, pitch=None, review_pitch=None, review_upper=None)

    def test_partial_loss_is_a_review_only_with_periodic_source(self):
        self.assertTrue(retry_voicing(self.ref, self.rough))
        self.assertIsNone(defect(self.ref, self.rough))
        self.assertFalse(retry_voicing(self.rough, self.rough))
        for change in (dict(regular=.74), dict(voiced_fraction=.41), dict(strong=.76)):
            self.assertFalse(retry_voicing(dict(self.ref, **change), self.rough))
        for change in (dict(regular=.71), dict(weak=.13), dict(voiced_fraction=.62)):
            self.assertFalse(retry_voicing(self.ref, dict(self.rough, **change)))

    def test_register_and_coverage_together_can_reveal_a_rough_segment(self):
        partial = dict(self.ref, regular=.59, weak=.32, voiced_fraction=.58,
                       review_pitch=110, review_upper=150)
        self.assertTrue(retry_voicing(self.ref, partial))
        self.assertFalse(retry_voicing(self.ref, dict(partial, review_pitch=146)))
        self.assertFalse(retry_voicing(self.ref, dict(partial, regular=.85)))

    def test_downward_register_requires_a_sustained_change(self):
        ref, low = tone(285), tone(140)
        self.assertTrue(retry_voicing(ref, low))
        self.assertFalse(retry_voicing(ref, tone(240)))
        self.assertFalse(retry_voicing(ref, dict(low, review_upper=280)))
        self.assertFalse(retry_voicing(tone(145), tone(90)))

    def test_duller_consonants_alone_do_not_spend_another_seed(self):
        dark = dict(self.ref, high=-37)
        self.assertFalse(retry_voicing(self.ref, dark))
        self.assertFalse(retry_voicing(self.ref, dict(dark, regular=.75)))
        self.assertTrue(retry_voicing(self.ref, dict(dark, regular=.75, voiced_fraction=.68)))

    def test_retry_requires_matching_words_and_usable_timing(self):
        words = 'We found the keys'
        for heard, seconds, winner in [(words, 1.8, 'alternate'), ('We found keys', 1.8, 'first'),
                                       (words, 2.6, 'first')]:
            receipt = dict(requested_text=words, seconds=1.8)
            def check(path, _):
                take = self.rough if path == 'first' else self.ref
                readback = words if path == 'first' else heard
                return dict(readback=readback, error=0 if readback == words else .25,
                            review_voicing=retry_voicing(self.ref, take))
            path, result = choose_take('first', receipt, 2., seeds=(7,), fit=lambda *args:args,
                                       render=lambda seed: ('alternate', dict(receipt, seconds=seconds)),
                                       check=check, repair_failed_voice=True)
            self.assertEqual(path, winner)
            self.assertEqual(len(result['seed_retry']['attempts']), 2)
            self.assertNotIn('voice_retry_unsafe', result)
