"""Synthetic dry takes and temporary files only. No voice model required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from relay import voice_balance as vb
from relay.media import file_hash


def voice(high=.04):
    t = np.arange(vb.RATE)/vb.RATE
    return (.18*np.sin(2*np.pi*200*t) + high*np.sin(2*np.pi*7000*t)).astype(np.float32)


class BalanceTests(unittest.TestCase):
    def test_high_band_reduced_but_same_pitch_timing_and_low_band(self):
        take = voice()
        original = take.copy()
        result, info = vb.balance_samples(take, voice(.005))
        self.assertTrue(info['applied'])
        self.assertEqual(info['max_cut_db'], 4.)
        np.testing.assert_array_equal(take, original)
        self.assertEqual((take.shape, take.dtype), (result.shape, result.dtype))
        before, after = [np.abs(np.fft.rfft(x)) for x in (take, result)]
        self.assertEqual(np.argmax(after), 200)
        self.assertAlmostEqual(after[200]/before[200], 1., places=5)
        self.assertTrue(-4.01 <= 20*np.log10(after[7000]/before[7000]) < -3.5)

    def test_matching_tone_and_unvoiced_noise_stay_untouched(self):
        take = voice()
        for ref in (take*.35, voice(.022), voice(.07)):
            result, info = vb.balance_samples(take, ref)
            self.assertIs(result, take)
            self.assertFalse(info['applied'])
        noise = np.random.default_rng(75).normal(0., .1, len(take)).astype(np.float32)
        self.assertIs(vb.balance_samples(noise, voice(.004))[0], noise)
        # An isolated hiss after otherwise balanced speech cannot trigger a cut.
        mixed = np.concatenate([take, np.zeros(4800), noise])
        self.assertIs(vb.balance_samples(mixed, take)[0], mixed)
        # Even when the voiced portion needs correction, do not dull that hiss.
        result, info = vb.balance_samples(mixed, voice(.005))
        self.assertTrue(info['applied'])
        np.testing.assert_array_equal(result[-len(noise):], noise)

    def test_insufficient_or_bad_evidence(self):
        take = voice()
        for ref in (np.zeros_like(take), take[:1000], np.stack([take, take], axis=1),
                    np.full_like(take, np.nan)):
            self.assertIs(vb.balance_samples(take, ref)[0], take)
        self.assertIs(vb.balance_samples(take, voice(.005), 24000)[0], take)
        too_loud = take*7
        self.assertEqual(vb.balance_samples(too_loud, voice(.005))[1]['reason'], 'unsafe_peak')


class BalanceFileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.take = self.root/'take.wav'
        self.ref = self.root/'ref.wav'
        sf.write(self.take, voice(), vb.RATE, subtype='FLOAT')
        sf.write(self.ref, voice(.004), vb.RATE, subtype='FLOAT')
        self.receipt = dict(audio=str(self.take), seconds=1., sha256=file_hash(self.take),
                            voice=dict(reference=str(self.ref), reference_sha256=file_hash(self.ref)),
                            deess=dict(applied=True))

    def test_atomic_publication_hashes_and_idempotent_reuse(self):
        target, updated = vb.balance(self.take, self.receipt)
        self.assertNotEqual(target, self.take)
        self.assertEqual(target.parent, self.root)
        self.assertEqual(updated['sha256'], file_hash(target))
        self.assertEqual(updated['pre_balance_sha256'], self.receipt['sha256'])
        self.assertEqual(updated['audio'], str(target))
        self.assertEqual(updated['seconds'], self.receipt['seconds'])
        self.assertEqual(updated['deess'], self.receipt['deess'])
        self.assertNotIn('voice_balance', self.receipt)
        self.assertEqual(file_hash(self.take), self.receipt['sha256'])
        self.assertEqual(file_hash(self.ref), self.receipt['voice']['reference_sha256'])
        with patch.object(vb.os, 'replace', side_effect=AssertionError('unexpected rewrite')):
            self.assertEqual(vb.balance(self.take, self.receipt), (target, updated))
            self.assertEqual(vb.balance(target, updated), (target, updated))
        target.write_bytes(b'incomplete')
        repaired, meta = vb.balance(self.take, self.receipt)
        self.assertEqual(repaired, target)
        self.assertEqual(file_hash(repaired), meta['sha256'])
        np.testing.assert_array_equal(sf.read(repaired, dtype='float32')[0],
                                      vb.balance_samples(voice(), voice(.004))[0])

    def test_mismatched_inputs_or_failed_write_never_replace_take(self):
        for changes in (dict(sha256='wrong'), dict(reference_sha256='wrong'), dict(voice={}),
                        dict(voice=dict(reference=str(self.ref), reference_sha256='wrong'))):
            target, updated = vb.balance(self.take, dict(self.receipt, **changes))
            self.assertEqual(target, self.take)
            self.assertFalse(updated['voice_balance']['applied'])
        with patch.object(vb.os, 'replace', side_effect=OSError('busy')):
            target, updated = vb.balance(self.take, self.receipt)
        self.assertEqual(target, self.take)
        self.assertFalse(updated['voice_balance']['applied'])
        self.assertEqual(set(self.root.iterdir()), {self.ref, self.take})
