"""The film scout on a streamed (.kvstream) film: audio-only input, small lead, whole blocks, seeks. No network, no model."""
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from relay import film_scout, film_speakers
from relay.youtube_stream import RangeSession

RATE = film_scout.RATE
WINDOW = 30.0


class FakeProxy:
    def add(self, *args, **kwargs):
        pass

    def start(self):
        return self

    def url_for(self, kind):
        return 'http://127.0.0.1:9/secret-token/' + kind

    def stop(self):
        pass


class FakeStore:
    """jobs / chunk_rows / chunk, shaped like relay.store.Store."""

    def __init__(self, job):
        self.job, self.windows, self.now = job, {}, 0

    def jobs(self):
        return [self.job]

    def put(self, index, state):
        self.now += 1
        self.windows[index] = (state, self.now)

    def chunk_rows(self, job_id):
        return [{'job_id': job_id, 'idx': i, 'state': s, 'priority': 1, 'updated': at}
                for i, (s, at) in sorted(self.windows.items())]

    def chunk(self, job_id, index):
        return {'idx': index, 'payload': {'start': index * WINDOW, 'end': (index + 1) * WINDOW}}


class FakeClient:
    """One Diart scout stream: one speaker, turns final 5 s behind the fed audio."""

    def __init__(self):
        self.fed, self.until, self.errors = [], None, []

    def scout_feed(self, samples, start, fingerprint):
        if self.errors:
            raise self.errors.pop(0)
        created = self.until is None or abs(start - self.until) > .02
        self.until = start + len(samples) / RATE
        self.fed.append((round(start, 3), len(samples)))
        return {'rows': [{'start': start, 'end': self.until, 'speaker': 'D000'}], 'from': start,
                'committed_until': self.until - 5.0, 'created': created}

    def scout_centers(self, fingerprint):
        return {'D000': [1.0, 0.0]}


class Config(dict):
    cache = None


class RangeScoutTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.busy = False
        self.client, self.commands, self.short, self.error, self.on_read = FakeClient(), [], 0.0, None, None
        for patch in (mock.patch.object(subprocess, 'run', self.ffmpeg),
                      mock.patch.object(film_scout.FilmScout, '_measure_pitch', lambda scout: None)):
            patch.start()
            self.addCleanup(patch.stop)

    def ffmpeg(self, command, **kwargs):
        self.commands.append(command)
        if self.on_read:
            self.on_read()
        if self.error:
            raise self.error
        seconds = float(command[command.index('-t') + 1]) - self.short
        return types.SimpleNamespace(returncode=0, stderr=b'', stdout=np.full(round(seconds * RATE), .1, dtype='<f4').tobytes())

    def open(self, kinds=('video', 'audio'), duration=3600.0, source=None):
        if source is None:
            self.session = RangeSession(self.root / 'streams', [{'kind': k, 'url': 'https://x.googlevideo.com/' + k} for k in kinds],
                                        {'duration': duration}, proxy=FakeProxy())
            self.addCleanup(self.session.close)
            source = self.session.path
        job = {'id': 'job', 'state': 'processing', 'payload': {
            'source': str(source), 'audio_index': 1, 'duration': duration, 'source_fingerprint': 'f',
            'media': {'streams': [{'index': 1, 'codec_type': 'audio', 'channel_layout': 'stereo'}]}}}
        self.store = FakeStore(job)
        config = Config(ffmpeg='ffmpeg', actor_beta={'enabled': True})
        config.cache = self.root / 'cache'
        self.host = film_scout.ScoutHost(config, self.store, types.SimpleNamespace(scout_client=lambda: self.client),
                                         busy=lambda: self.busy)
        self.map_path = film_speakers.path_for(config.cache / 'job')

    def steps(self, count):
        """``count`` polls with every rest period already over; how many of them fed a block."""
        fed = 0
        for _ in range(count):
            if self.host._scout is not None:
                self.host._scout.rest_until = 0.0
            fed += self.host.step()
        return fed

    def starts(self):
        return [start for start, _ in self.client.fed]

    def test_reads_the_audio_input_and_publishes_after_the_first_block(self):
        self.open()
        self.store.put(0, 'ready')
        self.assertEqual(self.steps(1), 1)
        command = self.commands[0]
        self.assertEqual(command[command.index('-i') + 1], self.session.audio)
        self.assertEqual(command[command.index('-map') + 1], '0:0')
        self.assertNotIn(str(self.session.path), command)
        artifact = film_speakers.load(self.map_path)
        self.assertEqual(film_speakers.state(artifact, 25.0), 'ready')
        self.assertEqual(film_speakers.map_window([{'start': 1, 'end': 9, 'speaker': 'L'}], artifact, 0, 25), {'L': 'S01'})
        self.assertNotIn('secret-token', self.map_path.read_text(encoding='utf-8'))

    def test_waits_for_a_finished_window(self):
        self.open()
        self.store.put(0, 'working')
        self.assertEqual(self.steps(3), 0)
        self.assertEqual(self.commands, [])

    def test_keeps_a_small_lead_and_follows_the_dub(self):
        self.open()
        self.store.put(0, 'ready')
        self.store.put(1, 'working')
        for index in range(2, 40):
            self.store.put(index, 'pending')           # requested is not progress
        self.assertEqual(self.steps(20), 4)            # reached 60 s + 60 s lead
        self.assertEqual(len(self.commands), 4)
        self.store.put(2, 'working')
        self.assertEqual(self.steps(5), 1)
        self.assertEqual(self.starts(), [0.0, 30.0, 60.0, 90.0, 120.0])

    def test_a_film_opened_in_the_middle_is_scouted_from_there(self):
        self.open()
        self.store.put(80, 'ready')
        self.steps(1)
        self.assertEqual(self.starts(), [2400.0])

    def test_muxed_source_is_never_read(self):
        self.open(kinds=('muxed',))
        self.store.put(0, 'ready')
        self.assertEqual(self.steps(3), 0)
        self.assertEqual(self.commands, [])
        self.assertEqual(self.host.finished, {'job': 'skipped:muxed_source'})

    def test_closed_stream_ends_the_scout(self):
        self.open()
        self.store.put(0, 'ready')
        self.steps(1)
        self.session.close()
        self.steps(1)
        self.assertEqual(self.host.finished, {'job': 'failed:ValueError'})
        self.assertEqual(len(self.commands), 1)

    def test_an_incomplete_block_is_not_fed_and_is_read_again(self):
        self.open()
        self.store.put(0, 'ready')
        self.steps(1)
        self.short = 5.0
        self.assertEqual(self.steps(2), 0)
        self.assertEqual(self.starts(), [0.0])
        self.short = 0.0
        self.assertEqual(self.steps(2), 2)
        self.assertEqual(self.client.fed, [(0.0, 480000), (30.0, 480000), (60.0, 480000)])
        self.assertIsNone(self.host._scout.stopped)

    def test_failed_reads_back_off_are_bounded_and_name_no_address(self):
        self.open()
        self.store.put(0, 'ready')
        self.error = subprocess.TimeoutExpired(['ffmpeg', '-i', self.session.audio], 30)
        self.assertEqual(self.steps(1), 0)
        self.assertFalse(self.host.step())             # still resting: no second read
        self.assertEqual(len(self.commands), 1)
        self.steps(50)
        self.assertEqual(len(self.commands), film_scout.RANGE_RETRIES + 1)
        self.assertEqual(self.host.finished, {'job': 'failed:BlockUnavailable'})
        read = film_scout.range_block_reader('ffmpeg', self.session.path, False, 3600.0)
        with self.assertRaises(film_scout.BlockUnavailable) as caught:
            read(0.0, 30.0)
        self.assertNotIn('secret-token', str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)

    def test_first_feed_waits_for_the_sidecar_without_reading_again(self):
        self.open()
        self.store.put(0, 'ready')
        self.client.errors = [RuntimeError('sidecar_not_running')] * 2
        self.assertEqual(self.steps(3), 1)
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.starts(), [0.0])

    def test_a_later_feed_failure_ends_the_scout_and_keeps_the_map(self):
        self.open()
        self.store.put(0, 'ready')
        self.steps(1)
        self.client.errors = [RuntimeError('sidecar_crashed')]
        self.steps(3)
        self.assertEqual(self.host.finished, {'job': 'failed:RuntimeError'})
        self.assertEqual(film_speakers.load(self.map_path)['covered_until'], 25.0)

    def test_a_window_that_comes_up_during_a_read_goes_first(self):
        self.open()
        self.store.put(0, 'ready')
        self.on_read = lambda: setattr(self, 'busy', True)
        self.assertEqual(self.steps(3), 0)
        self.assertEqual((len(self.commands), self.client.fed), (1, []))
        self.on_read, self.busy = None, False
        self.assertEqual(self.steps(1), 1)
        self.assertEqual(len(self.commands), 1)

    def test_a_worker_that_ends_during_a_read_is_not_revived(self):
        self.open()
        self.store.put(0, 'ready')
        self.steps(1)
        client = self.client
        self.on_read = lambda: setattr(self, 'client', None)
        self.assertEqual(self.steps(3), 0)
        self.assertEqual((len(self.commands), len(client.fed)), (2, 1))
        self.on_read, self.client = None, client
        self.assertEqual(self.steps(1), 1)
        self.assertEqual(len(self.commands), 2)        # the block that was read is used
        self.assertEqual(self.starts(), [0.0, 30.0])

    def test_seek_before_the_first_block_moves_the_scout(self):
        self.open()
        self.store.put(0, 'ready')
        self.short = 5.0
        self.steps(1)
        self.store.put(60, 'ready')
        self.short = 0.0
        self.steps(1)
        self.assertEqual(self.starts(), [1800.0])

    def test_seek_after_a_map_waits_and_goes_on_when_the_dub_returns(self):
        self.open()
        self.store.put(0, 'ready')
        self.steps(1)
        self.store.put(60, 'ready')
        self.assertEqual(self.steps(5), 0)
        self.assertEqual(len(self.commands), 1)
        self.store.put(1, 'working')
        self.assertEqual(self.steps(1), 1)
        self.assertEqual(self.starts(), [0.0, 30.0])

    def test_an_earlier_map_is_never_continued_by_a_new_stream(self):
        self.open()
        self.store.put(0, 'ready')
        film_speakers.save(self.map_path, film_speakers.build({}, [], 90.0))
        self.assertEqual(self.steps(2), 0)
        self.assertEqual(self.host.finished, {'job': 'skipped:earlier_map'})
        self.assertEqual(self.commands, [])

    def test_audio_that_ends_just_before_the_listed_duration_is_done(self):
        self.open(duration=60.0)
        self.store.put(0, 'ready')
        self.store.put(1, 'working')
        self.steps(1)
        self.short = .3
        self.steps(2)
        self.assertEqual(self.host.finished, {'job': 'done'})
        self.assertEqual(len(self.commands), 2)
        self.assertAlmostEqual(film_speakers.load(self.map_path)['covered_until'], 59.7, places=2)

    def test_a_local_file_is_scouted_as_before(self):
        self.open(source=self.root / 'film.mkv')       # no window reached at all
        self.assertEqual(self.steps(3), 3)
        command = self.commands[0]
        self.assertEqual(command[command.index('-i') + 1], str(self.root / 'film.mkv'))
        self.assertEqual(command[command.index('-map') + 1], '0:1')
        self.assertIsNone(self.host._scout.limit)
        self.assertEqual(self.host._scout.rebuild_every, film_scout.REBUILD_EVERY_BLOCKS)


if __name__ == '__main__':
    unittest.main()
