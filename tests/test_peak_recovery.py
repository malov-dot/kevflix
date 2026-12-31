import unittest

try:
    import numpy as np
except ImportError:
    np = None

from relay import actor_pipeline as ap
from relay.peak_recovery import remix_if_needed


@unittest.skipIf(np is None, 'numpy needed for PCM')
class PeakRecovery(unittest.TestCase):
    def setUp(self):
        self.source = np.full((4000, 2), .6, np.float32)
        self.mask = np.zeros(4000, np.float32)
        self.mask[1000:3000] = 1
        self.voice = np.zeros_like(self.source)
        self.voice[1200:2400] = .07
        self.removal = np.zeros_like(self.source)
        self.removal[1500, 0] = -.42

    def mix(self, protected=(), gain=None):
        beds = []
        audio, info = remix_if_needed(ap.protect_dialogue_mix, self.source, self.removal,
            self.voice, self.mask, origin=0., rate=16000, bed_out=beds, bed_gain=gain,
            transition_seconds=.005, protected_intervals=list(protected),
            channel_layout='stereo' if self.source.shape[1]==2 else '5.1')
        self.assertEqual(len(beds), 1)
        return audio, info, beds[0]

    def test_linked_repair_preserves_voice_and_untouched_channels(self):
        for channels in (2, 6):
            if channels == 6:
                self.source, self.removal, self.voice = [np.tile(a,(1,3)) for a in
                    (self.source,self.removal,self.voice)]
            audio, info, bed = self.mix()
            self.assertEqual(info['overrange_samples'], 0)
            self.assertEqual(info['separation_peak_repair']['samples'], channels//2)
            np.testing.assert_array_equal(audio[self.mask==0], self.source[self.mask==0])
            np.testing.assert_allclose(audio[1500]-bed[1500], self.voice[1500], atol=1e-6)
            np.testing.assert_allclose(bed[1500]/(self.source[1500]-self.removal[1500]),
                                       bed[1500,1]/.6, atol=1e-6)
            self.assertLessEqual(abs(audio).max(), 1.)

    def test_source_peak_and_protected_audio_remain_original(self):
        self.source[60,0] = 1.05
        audio, info, _ = self.mix()
        self.assertGreater(info['overrange_samples'], 0)
        self.assertEqual(audio[60,0], self.source[60,0])
        self.source[60,0] = .6
        audio, info, _ = self.mix([(.09,.10)])
        self.assertTrue(info['requires_rescheduling'])
        np.testing.assert_array_equal(audio[1500], self.source[1500])
        self.assertNotIn('separation_peak_repair', info)

    def test_no_repair_for_normal_or_invalid_input(self):
        self.removal[:] = 0
        audio, info, _ = self.mix()
        self.assertNotIn('separation_peak_repair', info)
        np.testing.assert_array_equal(audio, self.source+self.voice)
        self.removal[1,0] = np.nan
        with self.assertRaises(ValueError):
            self.mix()

    def test_existing_duck_and_edge_fade(self):
        self.mask[1501:1601] = np.linspace(1,0,100)
        self.mask[1601:] = 0
        self.voice[1600:] = 0
        duck = np.ones_like(self.mask)
        duck[1200:1300] = .8
        audio, info, bed = self.mix(gain=duck)
        self.assertEqual(info['overrange_samples'], 0)
        self.assertAlmostEqual(bed[1250,0], .48, places=6)
        self.assertLess(np.max(np.abs(np.diff(bed[1500:1610,1]))), .002)
        np.testing.assert_array_equal(audio[1600:],self.source[1600:])


class VoiceRecovery(unittest.TestCase):
    def test_damaged_voice_then_wrong_words_try_checked_rephrasing(self):
        def render(seed, text='We should go home now'):
            return (seed,text),dict(seconds=2.,requested_text=text)
        def check(path, receipt):
            seed,text = path
            if text=='We can go home':
                return dict(readback=text,error=0.)
            return dict(readback='Go home now', error=.4,
                        voice_issue='register_shift' if seed==42 else None)
        for wording in ['We can go home', None]:
            path,receipt=ap.choose_take(*render(42),3.,render=render,fit=lambda *t:t,
                check=check,seeds=(7,),concise=lambda:wording,concise_seeds=(42,7),
                repair_failed_voice=True)
            if wording:
                self.assertTrue(receipt['seed_retry']['accepted'])
                self.assertEqual(path[1],wording)
            else:
                self.assertTrue(receipt['voice_retry_unsafe'])
