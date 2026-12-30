"""Test the actual client/slot ordering with a simulated pipe. No worker started."""
import itertools
import queue
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay.movie_pipeline import analysis_service as rpc


class WarmPriority(unittest.TestCase):
    def setUp(self):
        self.owner = SimpleNamespace(cancelled=threading.Event())
        view = SimpleNamespace(device='cuda', cancel_token=threading.Event())
        self.gen = rpc._Gen(SimpleNamespace(pid=1), view, None)
        self.calls = queue.Queue()
        self.service = service = object.__new__(rpc.AnalysisService)
        service._gen, service._closed, service._lock = self.gen, False, threading.Lock()
        service._ids, service.served, service.config = itertools.count(1), 0, {}
        service._ensure = lambda: self.gen
        service._await_ready = service._measure = service.emit = Mock()
        service._encode_args = lambda args, temps: {'args': args}
        service._send = self.send
        self.speaker = service.speakers(self.owner)

    def send(self, gen, message):
        op, rid = message['op'], message['id']
        self.calls.put((op, message['args']))
        if op != 'speech':
            self.reply(rid, ([], [], {}) if op == 'analyze' else [])

    def reply(self, rid, result):
        with self.gen.lock:
            slot = self.gen.pending.pop(rid)
            slot.reply = {'result': result}
            slot.event.set()

    def test_rewrite_enters_guarded_queue_before_warm_speaker(self):
        self.gen.view.device = None  # default card lease
        waiting = threading.Event()
        clear = self.gen.reword_sent.clear
        self.gen.reword_sent.clear = lambda: (clear(), waiting.set())
        with ThreadPoolExecutor(2) as pool:
            check = pool.submit(self.service.call, 'speech', {'language': 'en', 'finished_line': True}, self.owner)
            try:
                self.assertEqual(self.calls.get(timeout=2)[0], 'speech')
                warm = pool.submit(self.speaker.warm_analyze, 'sample.wav', 4, 'source')
                self.assertTrue(waiting.wait(1))
                self.assertTrue(self.calls.empty())
                self.reply(1, [])
                self.service.call('english_batch', {'rows': [{'max_words': 4}]}, self.owner)
                self.assertEqual(self.calls.get(timeout=1)[0], 'english_batch')
                self.assertEqual(warm.result(timeout=1), ([], [], {}))
                op, args = self.calls.get(timeout=1)
                self.assertEqual(op, 'analyze')
                self.assertEqual(set(args), {'wav', 'offset', 'source_fingerprint'})
                self.assertEqual(args['source_fingerprint'], 'source')
                self.assertEqual(check.result(timeout=1), [])
            finally:
                if 1 in self.gen.pending:
                    self.reply(1, [])

    def test_grace_is_bounded_if_no_rewrite(self):
        slot = self.gen.pending[0] = rpc._Slot(())
        slot.readback = True
        with patch.object(rpc, 'WARM_SPEAKER_GRACE_S', .01):
            self.assertEqual(self.speaker.warm_analyze('test.wav'), ([], [], {}))
        self.assertEqual(self.calls.get_nowait()[0], 'analyze')

    def test_foreground_cpu_and_abandoned_checks_never_wait(self):
        slot = self.gen.pending[0] = rpc._Slot(())
        slot.readback = True
        self.gen.reword_sent.wait = Mock(side_effect=AssertionError('unexpected delay'))
        self.speaker.analyze('foreground.wav')
        self.gen.view.device = 'cpu'
        self.speaker.warm_analyze('cpu.wav')
        self.gen.view.device = 'cuda'
        slot.abandoned = True
        self.speaker.warm_analyze('abandoned.wav')
        slot.abandoned = slot.readback = False
        self.speaker.warm_analyze('ordinary.wav')
        self.assertEqual(self.calls.qsize(), 4)

    def test_cancelled_prefetch_never_submits(self):
        slot = self.gen.pending[0] = rpc._Slot(())
        slot.readback = True
        self.owner.cancelled.set()
        with self.assertRaises(rpc.AnalysisCancelled):
            self.speaker.warm_analyze('cancelled.wav')
        self.assertTrue(self.calls.empty())

    def test_bulk_or_unbudgeted_translation_does_not_release_warm_request(self):
        for rows in [[{'min_words': 4}] * 2, [{'text': 'one line'}]]:
            self.service.call('english_batch', {'rows': rows}, self.owner)
            self.assertFalse(self.gen.reword_sent.is_set())
        self.service.call('english_batch', {'rows': [{'min_words': 3}]}, self.owner)
        self.assertTrue(self.gen.reword_sent.is_set())
