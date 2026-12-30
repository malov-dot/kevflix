import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from relay import actor_pipeline as actors
from relay.take_quality import vox_fit_bounds


RATE = 48000


def take():
    # Decoder noise above the ordinary sample threshold at both ends.
    x = np.full(RATE, .00042, dtype='float32')
    x[9600:38400] = .28 * np.sin(.03 * np.arange(28800))
    x[18000:28000] = 0  # internal pause
    return x


class VoxTakeBounds(unittest.TestCase):
    def test_only_spend_excess_preserve_internal_pause_and_release(self):
        x = take()
        original = x.copy()
        first, last = vox_fit_bounds(x, RATE, .82, 0, len(x))
        self.assertLessEqual(first, 9600 - round(.060 * RATE))
        self.assertGreaterEqual(last, 38400 + round(.100 * RATE))
        self.assertTrue(.815 < (last - first) / RATE <= .82)
        np.testing.assert_array_equal(x, original)

    def test_low_transient_and_quiet_consonant_stop_search(self):
        x = take()
        x[3600] = .005
        x[-6001:-5400] = .0015
        first, last = vox_fit_bounds(x, RATE, .5, 0, len(x))
        self.assertLessEqual(first, 3600 - round(.060 * RATE))
        self.assertGreaterEqual(last, len(x) - 5400 + round(.100 * RATE))

    def test_partial_last_frame_is_protected(self):
        x = take()[:-17]
        x[-1] = .008
        self.assertEqual(vox_fit_bounds(x, RATE, .6, 0, len(x))[1], len(x))

    def test_existing_bounds_are_never_expanded(self):
        x = take()
        first, last = vox_fit_bounds(x, RATE, .6, 8500, 43100)
        self.assertEqual((first, last), (8500, 43100))

    def test_no_op_when_it_fits_or_evidence_is_weak(self):
        x = take()
        for samples, rate, window in ((x, RATE, 1.), (x, RATE, 0.), (x, 44100, .9),
                                      (x * .01, RATE, .9), (x[:, None], RATE, .9)):
            self.assertEqual(vox_fit_bounds(samples, rate, window, 0, len(x)), (0, len(x)))

    def test_overrun_fits_without_ffmpeg_and_no_change_to_raw_file(self):
        x = take()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'take.wav'
            sf.write(path, x, RATE, subtype='FLOAT')
            runner = Mock(side_effect=AssertionError('unnecessary tempo change'))
            out, receipt = actors.fit_rendered_take(path, dict(engine='VoxCPM2/audio.cpp', seconds=1.),
                                                    .82, ffmpeg='unused', runner=runner)
            runner.assert_not_called()
            self.assertNotEqual(out, path)
            self.assertFalse(receipt['fit']['applied'])
            self.assertFalse(receipt['timing_overrun'])
            lead, tail = receipt['fit']['removed_silent_edge_frames']
            np.testing.assert_array_equal(sf.read(path)[0], x)
            np.testing.assert_array_equal(sf.read(out)[0], x[lead:len(x) - tail])
