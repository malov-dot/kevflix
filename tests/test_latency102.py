"""CPU-only checks of staged warm-up using the real finished-line dispatch path."""
import queue
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import soundfile  # load its native dependencies before the temporary module patch

from relay import language
from relay.movie_faults import MovieCancelled, MovieResourceWait
from relay.movie_pipeline import analysis_child, analysis_warmup


class StagedWarmupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.tools = tools = language.LanguageTools.__new__(language.LanguageTools)
        tools.device_name = 'cuda:0'
        tools.config = {'asr_cpu_check_model': str(self.folder)}
        tools.first_listener = None
        tools._listener_loading = threading.Lock()
        tools._russian_recognizer = Mock(return_value=None)
        tools._asr_model = Mock(side_effect=AssertionError('unexpected large ASR'))
        tools._listen_first = Mock(return_value=([], {}))
        tools.english_batch = Mock()
        self.worker = SimpleNamespace(language=tools, speakers=None, device='cuda', generic=False)
        self.fake = Mock()
        for p in (patch.dict(sys.modules, {'faster_whisper': self.fake}),
                  patch.object(language, 'ct2_compute_type', return_value='int8_float32')):
            p.start()
            self.addCleanup(p.stop)

    def warm(self, translation=True):
        return analysis_warmup.run(self.worker, translation, self.folder, part='first')

    def rest(self):
        return analysis_warmup.run(self.worker, False, self.folder, part='rest')

    def test_first_request_returns_while_listener_blocked_and_rest_reuses_it(self):
        requests, replies = queue.Queue(), queue.Queue()
        entered, release = threading.Event(), threading.Event()
        threads = {}
        listener = object()

        def load(*args, **kwargs):
            threads['cpu'] = threading.get_ident()
            entered.set()
            if not release.wait(8):
                raise RuntimeError('listener release timed out')
            return listener

        def translate(rows):
            threads['translation'] = threading.get_ident()
            self.assertTrue(entered.wait(3))

        def probe(path):
            self.assertEqual(soundfile.info(path).samplerate, analysis_warmup.RATE)
            return [], {}

        self.fake.WhisperModel.side_effect = load
        self.tools.english_batch.side_effect = translate
        self.tools._listen_first.side_effect = probe
        worker, guard = self.worker, Mock()
        worker.torch = Mock()
        worker.decode = lambda args: args
        worker.stats = worker.devices = dict
        worker.run = lambda op, args: self.warm() if args['part'] == 'first' else self.rest()
        out = SimpleNamespace(send=lambda row: None if row.get('started') else replies.put(row))
        with ThreadPoolExecutor(1) as pool:
            dispatch = pool.submit(analysis_child._dispatch, worker, out, guard, requests, set())
            try:
                requests.put(('request', dict(id=1, op='warmup', args={'part': 'first'})))
                first = replies.get(timeout=5)['result']
                self.assertIsInstance(first['steps']['translation'], float)
                self.assertNotEqual(threads['cpu'], threads['translation'])
                self.assertFalse(worker.listener_load.done())
                self.assertFalse(list(self.folder.iterdir()))
                guard.disarm.assert_called_once()
                release.set()
                requests.put(('request', dict(id=2, op='warmup', args={'part': 'rest'})))
                rest = replies.get(timeout=4)['result']
                self.assertIsInstance(rest['steps']['first_listener'], float)
                self.assertIsNone(worker.listener_load)
            finally:
                release.set()
                requests.put(None)
            self.assertEqual(dispatch.result(timeout=4), analysis_child.EXIT_OK)
        self.assertIsNone(worker.listener_pool)
        self.tools.english_batch.assert_called_once_with([analysis_warmup.SAMPLE_ROW])
        self.tools._listen_first.side_effect = None
        self.tools.speech('real-line.wav', 'en', beam_size=1, finished_line=True)
        self.assertEqual(self.tools._listen_first.call_count, 2)
        self.fake.WhisperModel.assert_called_once()
        self.assertEqual(self.fake.WhisperModel.call_args.kwargs['device'], 'cpu')
        self.assertIs(self.tools.first_listener, listener)
        self.tools._asr_model.assert_not_called()
        self.assertFalse(list(self.folder.iterdir()))

    def test_missing_listener_never_uses_large_asr_beside_translation(self):
        self.tools.config.clear()
        with ThreadPoolExecutor(1) as self.worker.listener_pool:
            self.warm()
            self.assertIsNone(self.worker.listener_load.result(timeout=3))
        self.tools._asr_model.assert_not_called()
        self.tools.english_batch.assert_called_once()

    def test_ordinary_listener_failure_leaves_later_warmup_available(self):
        self.fake.WhisperModel.side_effect = [RuntimeError('cold listener'), object()]
        with ThreadPoolExecutor(1) as self.worker.listener_pool:
            self.warm()
            result = self.rest()
        self.assertIn('cold listener', result['steps']['listener_load_wait'])
        self.assertIsInstance(result['steps']['first_listener'], float)
        self.tools.english_batch.assert_called_once()
        self.assertFalse(list(self.folder.iterdir()))

    def test_control_failures_leave_no_synthetic_audio(self):
        for error in (MovieCancelled('stop', 'cancel'), MovieResourceWait('wait', 'hold'), MemoryError()):
            with self.subTest(error=error), ThreadPoolExecutor(1) as self.worker.listener_pool:
                self.fake.WhisperModel.side_effect = error
                self.warm()
                with self.assertRaises(type(error)):
                    self.rest()
                self.assertFalse(list(self.folder.iterdir()))

    def test_cpu_and_non_translation_paths_stay_serial(self):
        with ThreadPoolExecutor(1) as self.worker.listener_pool:
            self.warm(translation=False)
            self.worker.device = 'cpu'
            self.warm()
        self.fake.WhisperModel.assert_not_called()
        self.tools.english_batch.assert_called_once()

    def test_early_real_reader_and_repeated_first_use_one_instance(self):
        with ThreadPoolExecutor(2) as self.worker.listener_pool:
            self.warm()
            reader = self.worker.listener_pool.submit(self.tools._first_listener)
            self.warm()
            self.assertIs(reader.result(timeout=3), self.worker.listener_load.result(timeout=3))
            self.rest()
        self.fake.WhisperModel.assert_called_once()
        self.tools._listen_first.assert_called_once()
        self.assertFalse(list(self.folder.iterdir()))
