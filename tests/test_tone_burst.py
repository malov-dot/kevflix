import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from relay.actor_pipeline import _periodic_pitch
from relay.tone_fit import high_register_burst, stabilize


class ToneBurst(unittest.TestCase):
    rate = 48000

    def speech(self, hz=360, spans=((.7, 1.04),), lower=0.):
        t = np.arange(2*self.rate)/self.rate
        high = np.logical_or.reduce([(t >= a) & (t < b) for a, b in spans])
        return .3 * (np.sin(2*np.pi*t*np.where(high, hz, 180))
                     + lower * np.sin(2*np.pi*t*180))

    def test_median_hides_a_sustained_jump_and_retry_keeps_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'dry.wav'
            sf.write(path, self.speech(), self.rate, subtype='FLOAT')
            original = path.read_bytes()
            meta = dict(sha256='original')
            run = Mock()
            args = dict(target=195, pitch=_periodic_pitch, ffmpeg='ffmpeg', runner=run)
            result, receipt = stabilize(path, meta, **args)
            self.assertEqual(result, path)
            self.assertEqual(original, path.read_bytes())
            self.assertNotIn('pitch_burst', meta)
            self.assertGreater(receipt['pitch_burst']['rise_st'], 10.)
            self.assertAlmostEqual(receipt['pitch_burst']['start_seconds'], .7, delta=.05)
            self.assertNotIn('pitch_burst', stabilize(path, dict(meta, singing=True), **args)[1])
            run.assert_not_called()

    def test_inflection_pause_and_high_target_do_not_trigger(self):
        for pcm, target in ((self.speech(hz=245), 185),
                            (self.speech(spans=((.3,.44), (1.,1.14))), 180),
                            (self.speech(), 300)):
            track = []
            center = _periodic_pitch(pcm, self.rate, track=track)
            self.assertIsNone(high_register_burst(pcm, self.rate, track, center, target))

    def test_harmonic_mistaken_for_a_pitch_jump(self):
        track = [(t, 360 if .73 < t < 1. else 180) for t in np.arange(.025, 1.975, .015)]
        self.assertIsNone(high_register_burst(self.speech(lower=.35), self.rate, track, 180, 180))
        self.assertIsNone(high_register_burst(np.zeros(2*self.rate), self.rate, track, 180, 180))
