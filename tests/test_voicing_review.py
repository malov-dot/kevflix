"""Dry, synthetic examples of optional voice retries; no actor engine required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from relay.voice_integrity import VoiceCheck, defect, profile, retry_voicing


RATE = 16000


def voiced(hz, seconds=1):
    phase = 2*np.pi*hz*np.arange(int(RATE*seconds))/RATE
    return .2*np.sin(phase) + .1*np.sin(2*phase)


class VoicingReview(unittest.TestCase):
    def test_sparse_periodic_reference_and_complete_collapse(self):
        noise = np.random.default_rng(42).normal(0, .16, RATE)
        ref = profile(np.concatenate((voiced(260, .44), noise[7040:])), RATE)
        take = profile(noise, RATE)
        self.assertTrue(retry_voicing(ref, take))
        self.assertIsNone(defect(ref, take))
        self.assertFalse(retry_voicing(take, take))
        self.assertFalse(retry_voicing(ref, ref))

    def test_high_register_including_above_original_search_range(self):
        ref = profile(voiced(290), RATE)
        for hz in (350, 445):
            with self.subTest(hz=hz):
                take = profile(voiced(hz), RATE)
                self.assertAlmostEqual(take['review_pitch'], hz, delta=8)
                self.assertTrue(retry_voicing(ref, take))
                self.assertFalse(retry_voicing(take, take))
        self.assertLess(profile(voiced(445), RATE)['pitch'], 400)
        for hz in (220, 290, 320):
            self.assertFalse(retry_voicing(ref, profile(voiced(hz), RATE)))
        transient = np.concatenate((voiced(290, .88), voiced(440, .12)))
        self.assertFalse(retry_voicing(ref, profile(transient, RATE)))

    def test_cached_soft_check_never_forces_original_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, take = Path(tmp)/'source.wav', Path(tmp)/'line.wav'
            sf.write(ref, voiced(290), RATE)
            sf.write(take, voiced(350), RATE)
            checker = VoiceCheck('ru')
            cue = {'id':'line'}
            receipt = dict(engine='VoxCPM2/audio.cpp', voice={'reference':str(ref)}, sha256='a',
                           cue='line', audio=str(take))
            self.assertIsNone(checker.issue(cue, take, receipt))
            with patch('soundfile.SoundFile', side_effect=AssertionError('unexpected reread')):
                self.assertTrue(checker.review(cue, take, receipt))
                fallback = {}
                checker.protect([cue], [receipt], fallback)
                self.assertEqual(fallback, {})
            for change in ({'language':'en'}, {'singing':True}, {'overlap_intervals':[[0,1]]},
                           {'unclear':True}, {'voice_source':{'delivery':'whisper'}}):
                self.assertFalse(checker.review(dict(cue, **change), take, receipt))
            self.assertFalse(checker.review(cue, take, dict(receipt, canonical_id='prior')))
            self.assertFalse(checker.review(cue, take, dict(receipt, voice={})))
            sf.write(take, voiced(290), RATE)
            self.assertFalse(checker.review(cue, take, dict(receipt, sha256='b')))
            self.assertFalse(checker.review(cue, Path(tmp)/'missing.wav', receipt))
            self.assertEqual(checker.unmeasured, set())
