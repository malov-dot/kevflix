import queue
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay import language
from relay.movie_pipeline import analysis_child as child


class ReadbackDispatch(unittest.TestCase):
    def test_uncertain_or_failed_readback_never_calls_gpu_asr(self):
        tools = language.LanguageTools.__new__(language.LanguageTools)
        tools.device_name = 'cuda:0'
        tools.first_listener = object()
        tools._asr_model = Mock(side_effect=AssertionError('unexpected GPU recognition'))
        tools._listen_first = Mock(return_value=None)
        tools._listen_closer = Mock(return_value=([], {'language': 'en'}))
        self.assertEqual(tools.speech('test.wav', 'en', finished_line=True, beam_size=1),
                         tools._listen_closer.return_value)
        tools._listen_closer.assert_called_once_with('test.wav', True)
        tools._listen_closer.side_effect = RuntimeError('listener unavailable')
        with self.assertRaisesRegex(language.MovieConfigurationError, 'listener unavailable'):
            tools.speech('test.wav', 'en', finished_line=True, beam_size=5)
        tools._asr_model.assert_not_called()

    def test_abstaining_quick_check_reports_the_beam_already_used(self):
        tools=language.LanguageTools.__new__(language.LanguageTools)
        tools.first_listener=Mock()
        tools.first_listener.transcribe.return_value=([],None)
        tools._listen_first=Mock(return_value=None)
        audio=Mock(decode_audio=Mock(return_value=[0.0]*16000))
        with patch.dict(sys.modules,{'faster_whisper':Mock(audio=audio),'faster_whisper.audio':audio}):
            _,info=tools.speech('test.wav','en',finished_line=True,beam_size=1)
        self.assertEqual(info['readback_beam_size'],5)
        self.assertEqual(tools.first_listener.transcribe.call_args.kwargs['beam_size'],5)
        self.assertEqual(tools.first_listener.transcribe.call_args.kwargs['temperature'],0.0)

    def test_compact_second_pass_and_uncertainty_fallback(self):
        tools = language.LanguageTools.__new__(language.LanguageTools)
        tools.first_listener = object()
        tools._listen_first = Mock(return_value=([{'text':'Yes'}], {}))
        tools._listen_closer = Mock(return_value=([], {'language':'en'}))
        rows, info = tools.speech('sample.wav','en',beam_size=5,finished_line=True)
        self.assertEqual(rows[0]['text'],'Yes')
        self.assertEqual(info['readback_beam_size'],5)
        self.assertTrue(info['compact_readback'])
        tools._listen_closer.assert_not_called()
        tools._listen_first.return_value = None
        tools.speech('sample.wav','en',beam_size=5,finished_line=True)
        tools._listen_closer.assert_called_once()

    def test_listener_load_and_reuse_are_independent_of_gpu_lock(self):
        fake = Mock()
        with patch.object(language, 'prepare_model_runtime'), patch.object(language, 'require_runtime'), \
                patch.object(language, 'shared_preparation', return_value=False), \
                patch.dict(sys.modules, {'lingua': Mock(), 'faster_whisper': fake}), \
                patch.object(language, 'ct2_compute_type', return_value='int8'):
            tools = language.LanguageTools({'asr_cpu_check_model': str(Path(__file__).parent)}, device='cpu')
            with ThreadPoolExecutor(3) as pool, tools.loading:
                calls = [pool.submit(tools._first_listener) for _ in range(3)]
                for call in calls:
                    self.assertIs(call.result(timeout=3), fake.WhisperModel.return_value)
            fake.WhisperModel.assert_called_once()
            self.assertEqual(fake.WhisperModel.call_args.kwargs['device'], 'cpu')

    def test_readback_runs_while_window_blocked_and_gpu_stays_serial(self):
        requests, cancelled, replies = queue.Queue(), set(), queue.Queue()
        release, started = threading.Event(), threading.Event()
        calls = []

        def invoke(op, args):
            calls.append(op)
            if op == 'language_id':
                started.set()
                release.wait(6)
            return op

        worker = SimpleNamespace(device='cuda', torch=Mock(), language=SimpleNamespace(first_listener=object()),
                                 decode=lambda args: args, run=invoke, stats=dict, devices=dict)
        out, guard = SimpleNamespace(send=lambda row: None if row.get('started') else replies.put(row)), Mock()

        def send(rid, op, **args):
            requests.put(('request', dict(id=rid, op=op, args=args, deadline_s=60)))

        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(child._dispatch, worker, out, guard, requests, cancelled)
            try:
                send(1, 'language_id')
                self.assertTrue(started.wait(3))
                send(2, 'english_batch')
                send(3, 'analyze')
                send(4, 'speech', language='en', finished_line=True)
                self.assertEqual(replies.get(timeout=3)['id'], 4)
                self.assertEqual(calls, ['language_id', 'speech'])
                guard.arm.assert_called_once_with(None, 60)
                guard.disarm.assert_not_called()
                cancelled.add(3)
                release.set()
                answers = [replies.get(timeout=3) for _ in range(3)]
                self.assertEqual([a['id'] for a in answers], [1, 2, 3])
                self.assertEqual(answers[-1]['failure']['kind'], 'cancelled')
                self.assertEqual(calls, ['language_id', 'speech', 'english_batch'])
                self.assertEqual(guard.arm.call_count, 2)
                self.assertEqual(guard.disarm.call_count, 2)
            finally:
                release.set()
                requests.put(None)
            self.assertEqual(result.result(timeout=3), child.EXIT_OK)

    def test_only_resident_english_readback_can_bypass_gpu_queue(self):
        for op, args, loaded, device, guarded in [
            ('speech', dict(language='en', finished_line=True), False, 'cuda', True),
            ('speech', dict(language='en'), True, 'cuda', True),
            ('speech', dict(language='ru', finished_line=True), True, 'cuda', True),
            ('speech', dict(language='en', finished_line=True, task='translate'), True, 'cuda', True),
            ('english_batch', {}, True, 'cpu', False),
            ('speech', dict(language='en', finished_line=True), False, 'cpu', False),
        ]:
            with self.subTest(op=op, args=args, loaded=loaded, device=device):
                requests, guard = queue.Queue(), Mock()
                requests.put(('request', dict(id=1, op=op, args=args)))
                worker = SimpleNamespace(device=device, torch=Mock(),
                                         language=SimpleNamespace(first_listener=object() if loaded else None))
                with patch.object(child, '_answer', side_effect=lambda *unused: requests.put(None)) as answer:
                    self.assertEqual(child._dispatch(worker, Mock(), guard, requests, set()), child.EXIT_OK)
                    self.assertIs(answer.call_args.args[2], guard if guarded else None)

    def test_dispatch_propagates_guard_failure(self):
        requests = queue.Queue()
        requests.put(('request', dict(id=1, op='analyze')))
        requests.put(('request', dict(id=2, op='language_id')))
        guard = Mock()
        guard.arm.side_effect = RuntimeError('guard failed')
        with self.assertRaisesRegex(RuntimeError, 'guard failed'):
            child._dispatch(SimpleNamespace(device='cuda', torch=Mock()), Mock(), guard, requests, set())
        guard.arm.assert_called_once()

    def test_window_inherits_device_and_grad_mode_before_first_call(self):
        requests, torch, local, seen = queue.Queue(), Mock(), threading.local(), []
        local.device, local.grad = 2, False
        torch.cuda.current_device.side_effect = lambda: local.device
        torch.is_grad_enabled.side_effect = lambda: local.grad
        torch.cuda.set_device.side_effect = lambda x: setattr(local, 'device', x)
        torch.set_grad_enabled.side_effect = lambda x: setattr(local, 'grad', x)

        def answer(*args):
            seen.append((local.device, local.grad, threading.get_ident()))
            requests.put(None)

        requests.put(('request', dict(id=1, op='language_id')))
        with patch.object(child, '_answer', side_effect=answer):
            child._dispatch(SimpleNamespace(device='cuda', torch=torch), Mock(), Mock(), requests, set())
        self.assertEqual(seen[0][:2], (2, False))
        self.assertNotEqual(seen[0][2], threading.get_ident())

    def test_failed_initializer_stops_before_model_work(self):
        requests, torch = queue.Queue(), Mock()
        requests.put(('request', dict(id=1, op='analyze')))
        torch.cuda.set_device.side_effect = RuntimeError('device unavailable')
        with patch.object(child, '_answer') as answer, self.assertRaisesRegex(RuntimeError, 'device unavailable'):
            child._dispatch(SimpleNamespace(device='cuda', torch=torch), Mock(), Mock(), requests, set())
        answer.assert_not_called()

    def test_eof_joins_running_window_and_drops_queued_work(self):
        requests, guard = queue.Queue(), Mock()
        started, closing, release = threading.Event(), threading.Event(), threading.Event()

        class Pool(ThreadPoolExecutor):
            def shutdown(self, *args, **kwargs):
                closing.set()
                super().shutdown(*args, **kwargs)

        def blocked(*args):
            started.set()
            release.wait(6)

        worker = SimpleNamespace(device='cuda', torch=Mock())
        with patch.object(child, 'ThreadPoolExecutor', Pool), patch.object(child, '_answer', side_effect=blocked) as answer, \
                ThreadPoolExecutor(1) as dispatcher:
            result = dispatcher.submit(child._dispatch, worker, Mock(), guard, requests, set())
            try:
                requests.put(('request', dict(id=1, op='analyze')))
                self.assertTrue(started.wait(3))
                requests.put(('request', dict(id=2, op='language_id')))
                requests.put(None)
                self.assertTrue(closing.wait(3))
                self.assertFalse(result.done())
            finally:
                release.set()
                requests.put(None)
            self.assertEqual(result.result(timeout=3), child.EXIT_OK)
            answer.assert_called_once()

    def test_failure_during_eof_join_reaches_caller(self):
        requests, closing = queue.Queue(), threading.Event()

        class Pool(ThreadPoolExecutor):
            def shutdown(self, *args, **kwargs):
                closing.set()
                super().shutdown(*args, **kwargs)

        def fail_late(*args):
            requests.put(None)
            self.assertTrue(closing.wait(3))
            raise BrokenPipeError('late write')

        requests.put(('request', dict(id=1, op='language_id')))
        with patch.object(child, 'ThreadPoolExecutor', Pool), patch.object(child, '_answer', side_effect=fail_late), \
                self.assertRaisesRegex(BrokenPipeError, 'late write'):
            child._dispatch(SimpleNamespace(device='cuda', torch=Mock()), Mock(), Mock(), requests, set())
