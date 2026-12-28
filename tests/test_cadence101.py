import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from relay import actor_pipeline as actors
from relay import slot_fill


class PaceBeforeRetry(unittest.TestCase):
    def setUp(self):
        self.text = 'She went to the market this morning'
        self.cfg = dict(slot_fill.settings({}), dubbed=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'line.wav'
        sf.write(self.path, np.sin(np.arange(96000) * .03).astype('float32') * .1,
                 48000, subtype='FLOAT')
        self.receipt = dict(seconds=2., requested_text=self.text)
        self.read = dict(readback=self.text, critical=False, error=0.)

    def pace(self, verdict=None, **changes):
        opts = dict(span=2.4, window=2.6, lead=.15, cfg=self.cfg,
                    ffmpeg='unused', text=self.text, check=Mock(return_value=self.read),
                    pitch_distance=lambda path: 1.25)
        opts.update(changes)
        if verdict is not None:
            opts['check'] = Mock(side_effect=[self.read, verdict])
        return actors.fit_clear_fast_speech(self.path, self.receipt, **opts)

    def test_real_onset_required_and_no_second_tempo_pass(self):
        check = Mock(side_effect=AssertionError('unnecessary readback'))
        self.assertIsNone(self.pace(window=2.4, lead=.2, check=check))
        self.assertIsNone(self.pace(cfg=dict(self.cfg, enabled=False), check=check))
        self.assertIsNone(self.pace(cfg=dict(self.cfg, max_slowdown=1.1), check=check))
        self.assertIsNone(self.pace(text='Go home.', check=check))
        self.receipt['fit'] = dict(applied=True)
        self.assertIsNone(self.pace(check=check))

    def test_one_pass_with_readback_on_both(self):
        with patch.object(slot_fill._fit, '_atempo',
                          return_value=np.zeros(111360, dtype='float32')) as tempo:
            check = Mock(return_value=self.read)
            path, receipt = self.pace(check=check)
            self.assertTrue(receipt['paced_before_retry'])
            self.assertAlmostEqual(receipt['seconds'], 2.32)
            self.assertEqual(receipt['slot_fill']['applied'], True)
            self.assertLess(7 / receipt['seconds'], 3.1)
            self.assertEqual(check.call_count, 2)
            self.assertEqual(tempo.call_count, 1)
            self.assertNotEqual(path, self.path)

    def test_uncertain_or_mismatched_pitch_keeps_seed_comparison(self):
        for delta in (None, 3., 9., 12., float('nan')):
            self.assertIsNone(self.pace(pitch_distance=lambda path: delta))
        with patch.object(slot_fill._fit, '_atempo', return_value=np.zeros(111360, dtype='float32')):
            self.assertIsNone(self.pace(pitch_distance=Mock(side_effect=[.5, 4.])))

    def test_no_loss_of_words_or_meaning(self):
        with patch.object(slot_fill._fit, '_atempo', return_value=np.zeros(111360, dtype='float32')):
            for bad in (dict(self.read, error=.1), dict(self.read, critical=True),
                        dict(self.read, readback='She went to the market')):
                self.assertIsNone(self.pace(bad))
                if bad['error'] == 0:
                    self.assertIsNone(self.pace(check=Mock(return_value=bad)))
            self.assertIsNone(self.pace(check=Mock(return_value=dict(self.read, error=.5))))

    def test_short_output_and_overshoot_go_through_normal_retry(self):
        for seconds in (2.1, 2.55):
            with patch.object(slot_fill._fit, '_atempo',
                              return_value=np.zeros(round(seconds*48000), dtype='float32')):
                self.assertIsNone(self.pace())
