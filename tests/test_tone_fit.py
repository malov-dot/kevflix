import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from relay import tone_fit
from relay.process import Cancelled


class ToneFit(unittest.TestCase):
    def test_gentle_speech_and_uncertain_register_are_untouched(self):
        track = [(i*.015, 200 + i%10) for i in range(150)]
        for hz in (200, 210, 110, 300):
            self.assertEqual([], tone_fit.envelope(track, 2.25, 205, hz))
        self.assertEqual([], tone_fit.envelope(track[:12], 2.25, 205, 170))

    def test_sustained_drift_and_rise_are_gently_reduced(self):
        track = [(i*.015, 250 if i<100 else 325) for i in range(160)]
        curve=tone_fit.envelope(track, 2.4, 250, 250)
        self.assertEqual(curve[0][1], 0)
        self.assertLess(curve[-1][1], -1.25)
        self.assertTrue(all(-4.25<=st<=0 for _,st in curve))

    def test_dry_take_keeps_original_and_hashes_new_bytes(self):
        import numpy as np
        import soundfile as sf
        from relay.actor_pipeline import _periodic_pitch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'speech.wav'
            t=np.arange(96000)/48000
            sf.write(path,.3*np.sin(2*np.pi*280*t),48000,subtype='FLOAT')
            original=hashlib.sha256(path.read_bytes()).hexdigest()
            meta=dict(sha256=original,audio=str(path))
            run=Mock(return_value=(.3*np.sin(2*np.pi*230*t)).astype('<f4').tobytes())
            args=dict(target=230,pitch=_periodic_pitch,ffmpeg='ffmpeg',runner=run)
            self.assertEqual(path,tone_fit.stabilize(path,dict(meta,singing=True),**args)[0])
            run.assert_not_called()
            result,receipt=tone_fit.stabilize(path,meta,**args)
            self.assertNotEqual(result,path)
            self.assertEqual(sf.info(path).frames,sf.info(result).frames)
            self.assertEqual(original,hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(receipt['sha256'],hashlib.sha256(result.read_bytes()).hexdigest())
            run.side_effect=TimeoutError()
            self.assertEqual((path,meta),tone_fit.stabilize(path,meta,**args))
            run.side_effect=Cancelled()
            with self.assertRaises(Cancelled):
                tone_fit.stabilize(path,meta,**args)
