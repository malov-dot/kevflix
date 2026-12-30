"""Exercise Windows playback launch and guard paths without starting any workers."""
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay import background_gate as gate, diart_stream, first_pass_resident
from relay.movie_faults import MovieConfigurationError
from relay.movie_pipeline import analysis_service, resident_demucs


class PlaybackWorkerPriority(unittest.TestCase):
    def assert_launch(self, module, launch, spawn, error):
        # Simulate the Windows branch locally even on a non-Windows test host.
        windows = SimpleNamespace(name='nt', environ=os.environ)
        with patch.object(module, 'os', windows), patch.object(
                subprocess, 'NORMAL_PRIORITY_CLASS', gate.NORMAL_PRIORITY_CLASS, create=True):
            with self.assertRaises(error):
                launch()
        spawn.assert_called_once()
        self.assertEqual(spawn.call_args.kwargs['creationflags'], 0x08000000 | gate.NORMAL_PRIORITY_CLASS)

    def test_leased_workers_launch_normal_and_keep_cpu_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            class Config(dict):
                file = __file__
                cache = state = tmp

            view = SimpleNamespace(device='cpu', check=Mock(), cancel_token=threading.Event(),
                                   spawn=Mock(side_effect=OSError('stop before launch')), release=Mock())
            lease = Mock(return_value=view)
            analysis = analysis_service.AnalysisService(Config(python=sys.executable), lease,
                                                        log_path=Path(tmp) / 'analysis.log')
            demucs = resident_demucs.ResidentDemucs(
                python=sys.executable, relay_dir=Path(first_pass_resident.__file__).parent, model_dir=tmp,
                model_pins={}, threads=1, device='cuda', lease_source=lease, log_path=Path(tmp) / 'demucs.log',
                resource_yield=RuntimeError, cancelled=InterruptedError)
            for module, launch in [(analysis_service, analysis._spawn), (resident_demucs, lambda: demucs._start(Mock()))]:
                with self.subTest(module=module.__name__):
                    self.assert_launch(module, launch, view.spawn, MovieConfigurationError)
                    self.assertEqual(view.spawn.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                    view.check.assert_called_once()
                    view.release.assert_called_once()
                    for mock in (view.check, view.spawn, view.release):
                        mock.reset_mock()

    def test_nested_diart_launches_normal(self):
        stream = diart_stream.DiartStream(command=['fake-python'])
        with patch.object(subprocess, 'Popen', side_effect=OSError('stop before launch')) as spawn:
            self.assert_launch(diart_stream, stream.start, spawn, diart_stream.DiartStreamUnavailable)

    def test_shared_guard_leaves_active_and_background_priority_under_parent_control(self):
        for priority, label in [(gate.NORMAL_PRIORITY_CLASS, 'normal'), (gate.BELOW_NORMAL_PRIORITY_CLASS, 'below_normal')]:
            with self.subTest(priority=label):
                kernel = Mock()
                kernel.GetPriorityClass.return_value = priority
                bed = SimpleNamespace(_kernel32=lambda: kernel, BELOW_NORMAL=gate.BELOW_NORMAL_PRIORITY_CLASS,
                                      working_set=lambda: 1, available_ram=lambda: 4, MAX_WORKING_SET=2, MIN_AVAILABLE=2)
                client = SimpleNamespace(cancel_is_set=Mock(return_value=False))
                guard = first_pass_resident.LeaseGuard({'cancel_event_name': 'test'}, bed, client)
                guard.ready.set()
                with patch.object(threading, 'Thread') as thread, guard:
                    self.assertEqual(guard.telemetry['priority'], label)
                    client.cancel_is_set.assert_called_once_with('test')
                    thread.return_value.start.assert_called_once()
                kernel.SetPriorityClass.assert_not_called()
