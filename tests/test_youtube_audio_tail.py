"""YouTube VOD EOF handling with real PCM files and an offline decoder stub."""
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay import media


class YouTubeAudioTail(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name)/'original-layout.wav'
        self.owner = Mock()
        self.renewal = Mock(current={'audio': object()})
        self.stream = SimpleNamespace(audio='unused', audio_index=0, renewal=self.renewal,
                                      metadata={'duration': 120.})

    @staticmethod
    def pcm(frames, *, first=1, last=0):
        return bytes([first])+bytes(frames*4-2)+bytes([last])

    def extract(self, first, retry, *, start=102., seconds=18.):
        attempts = iter((first, retry))
        def decode(command, timeout):
            with wave.open(str(command[-1]), 'wb') as audio:
                audio.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
                audio.writeframes(next(attempts))
        self.owner.run.side_effect = decode
        with patch('relay.youtube_stream.range_session', return_value=self.stream):
            return media.extract_audio({'ffmpeg':'unused'}, self.owner, 'test.kvstream', 1,
                                       start, seconds, self.dest, preserve_layout='stereo')

    def test_repeated_silent_end_preserves_exact_decoded_frames(self):
        pcm = self.pcm(852076)  # 17.75158 seconds for an 18 second request
        self.assertEqual(self.extract(pcm, pcm)['layout'], 'stereo')
        self.assertEqual(self.owner.run.call_count, 2)
        self.renewal.refresh.assert_not_called()
        with wave.open(str(self.dest), 'rb') as audio:
            self.assertEqual(audio.getnframes(), 852076)
            self.assertEqual(audio.readframes(852076), pcm)

    def test_silence_before_end_still_requires_full_audio(self):
        pcm = self.pcm(852076)
        with self.assertRaisesRegex(ValueError, 'Incomplete YouTube'):
            self.extract(pcm, pcm, start=99.)
        self.renewal.refresh.assert_called_once()
        self.assertEqual(self.owner.run.call_count, 2)

    def test_refuses_active_tail_or_large_gap_even_at_eof(self):
        for pcm in (self.pcm(852076, last=1), self.pcm(839999)):
            with self.subTest(frames=len(pcm)//4), self.assertRaisesRegex(ValueError, 'Incomplete YouTube'):
                self.extract(pcm, pcm)
        self.assertEqual(self.renewal.refresh.call_count, 2)

    def test_unequal_retries_are_not_proof_of_eof(self):
        first = self.pcm(852076)
        for retry in (self.pcm(852075), self.pcm(852076, first=2)):
            with self.subTest(frames=len(retry)//4), self.assertRaisesRegex(ValueError, 'Incomplete YouTube'):
                self.extract(first, retry)

    def test_successful_retry_still_wins(self):
        self.extract(self.pcm(852076), self.pcm(864000))
        self.assertEqual(self.owner.run.call_count, 2)
        with wave.open(str(self.dest), 'rb') as audio:
            self.assertEqual(audio.getnframes(), 864000)
