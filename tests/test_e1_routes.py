import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock


@unittest.skipUnless(sys.platform == 'win32', 'Windows production lease')
class E1Routes(unittest.TestCase):
    def setUp(self):
        from relay.app_runtime import keystone_lease as k
        self.k = k
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/'voice.json'
        path.write_text(json.dumps(dict(transport='cadence-local-v1',modelSha256=k.wire.E1)))
        self.data = dict(actor_runtime_manifest=str(path), gpu_lease={'sem_mode':'keystone'})
        self.client = k.Client(self.data, margin=512)
        self.client.available_vram = Mock(return_value=SimpleNamespace(free_mib=22000,total_mib=32000))

    def test_absent_uses_normal_headroom_even_with_stale_endpoint(self):
        k=self.k
        with patch.object(k.lc, 'SemPresence') as presence, patch('relay.app_runtime.winjob.tcp_listeners',return_value={}), \
                patch.object(k.wire, 'discover', return_value=(4444,99,b'')), patch.object(k.Keystone,'request',side_effect=AssertionError):
            presence.return_value.scan.return_value=[]
            result=self.client.plan()
            self.assertEqual(result['voice_route'],'standalone')
            self.assertEqual(result['budget_mib'],6144+2700)
            self.assertEqual(result['target_mib'],6144+2700+3072+512)
            self.client.available_vram.return_value.free_mib=4000
            with self.assertRaises(k.MovieResourceWait):
                self.client.plan()
            presence.return_value.scan.return_value=[('sem','host')]
            self.assertTrue(k.shared_required())
            presence.return_value.scan.side_effect=OSError('cannot verify')
            self.assertTrue(k.shared_required())

    def test_resident_or_starting_never_cold_loads(self):
        k=self.k
        with patch.object(k.lc,'SemPresence') as presence, patch('relay.app_runtime.winjob.tcp_listeners') as listeners, \
                patch.object(k.wire,'discover',return_value=(4444,99,b'')):
            presence.return_value.scan.return_value=[]
            for ports in ({4444:[99]}, {8094:[3]}):
                listeners.return_value=ports
                self.assertTrue(k.shared_required())
                with patch.object(self.client.engine,'check_activity',side_effect=k.MovieResourceWait('lease_keystone_busy','busy')):
                    with self.assertRaises(k.MovieResourceWait):
                        self.client.plan()
                self.client.available_vram.assert_not_called()
                with self.assertRaises(k.lc.LeaseUnavailable):
                    self.client._acquire('test',self.client.local_need,5,0,'test')

    def test_absent_watcher_detects_sem6_after_start(self):
        k=self.k
        watcher=k.StandaloneWatcher.__new__(k.StandaloneWatcher)
        watcher.telemetry={}
        watcher.presence=k.lc.SemPresence()
        with patch.object(k.lc.Watcher,'setup'):
            watcher.setup()
        with patch.object(watcher.presence,'scan',return_value=[watcher.presence._verdict(42,'sem-6-host.exe',None,None)]):
            self.assertEqual(watcher.absent_check()[0],'sem_started')
        self.assertIn('sem-wsl-keystone.exe',watcher.presence.always)
        self.assertTrue(set(k.lc.SEM_PROCESS_RULES['names_always']).issubset(watcher.presence.always))

    def test_voice_guard_switches_only_with_proven_absence(self):
        from relay import actor_beta_hook as hook
        module=Mock()
        source=Mock(key=('movie',))
        with patch.object(self.k,'shared_required') as shared, patch.object(hook,'movie_lease_source',return_value=source):
            shared.return_value=True
            self.assertIs(hook.movie_lease_guard_factory(self.data,module).func,hook.CadenceRequestGuard)
            shared.return_value=False
            self.assertIs(hook.movie_lease_guard_factory(self.data,module).func,module.MovieLeaseGuard)
