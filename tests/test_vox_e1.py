"""Exercise model selection and GPU admission without starting a voice worker."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

from relay.app_runtime import vox_provision as provision


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('test_movie_adapter', ROOT / 'actor-tts/runtime-adapter/__init__.py')
sys.modules[spec.name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules[spec.name])
from test_movie_adapter import approved, factory
from test_movie_adapter.vox_renderer import VoxActorRenderer, ActorUnavailable


class CheckpointTests(unittest.TestCase):
    def test_host_is_specific_to_each_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            cfg = {'actor_runtime_manifest': str(path), 'resource_process_names': ['other.exe']}
            renderer = VoxActorRenderer(cfg, None)
            pins = provision.approved_constants(ROOT)
            for digest in (approved.MODEL_SHA256, approved.E1_SHA256):
                data = provision.write_runtime_manifest(path, model='fixture.gguf', library='fixture.dll',
                                                        artifacts=approved.RUNTIME_ARTIFACTS_SHA256,
                                                        approved=pins, digest=digest)
                options = factory.host_options(cfg)
                self.assertEqual(options['expected_model_sha256'], digest)
                self.assertEqual(renderer._manifest()[1], digest)
                self.assertFalse(options['budget']['require_process_absence'])
                if digest == approved.E1_SHA256:
                    self.assertEqual(options['instances'], 1)
                    self.assertEqual(set(options['budget']['process_names']), {'other.exe'})
                    self.assertEqual(data['transport'], 'cadence-local-v1')
                health = dict(engine=approved.ENGINE, expected_model_sha256=digest, model_sha256=digest,
                              capacity_seconds=renderer.capacity_seconds, manifest=str(path))
                host = Mock()
                host.health.return_value = health
                if digest == approved.E1_SHA256:
                    with self.assertRaises(ActorUnavailable):
                        renderer._verify_model(host, data)
                    health['shared_sem_worker_used'] = True
                renderer._verify_model(host, data)
            data['modelSha256'] = approved.MODEL_SHA256
            with self.assertRaises(ActorUnavailable):
                renderer._verify_model(host, data)
            data['modelSha256'] = '0' * 64
            path.write_text(json.dumps(data))
            with self.assertRaises(ActorUnavailable):
                factory.host_options(cfg)
            with self.assertRaises(ActorUnavailable):
                renderer._manifest()

    @unittest.skipUnless(os.getenv('KEVFLIX_TEST_E1'), 'requires local weights and native runtime')
    def test_actual_files_without_inference(self):
        pins = provision.approved_constants(ROOT)
        model = Path(os.environ['KEVFLIX_TEST_E1'])
        runtime = Path(os.environ['KEVFLIX_TEST_RUNTIME'])
        with self.assertRaises(provision.ProvisionError):
            provision.verify_model(model, pins)
        digest = provision.verify_model(model, pins, reference_in_place=True)
        self.assertEqual(digest, approved.E1_SHA256)
        artifacts = provision.verify_runtime(runtime, pins)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            provision.write_runtime_manifest(path, model=model, library=runtime / provision.LIBRARY,
                                             artifacts=artifacts, approved=pins, digest=digest)
            cfg = {'actor_runtime_manifest': str(path)}
            ok, reason = provision.configured_manifest_ok(cfg, pins)
            self.assertTrue(ok, reason)
            self.assertEqual(VoxActorRenderer(cfg, None)._manifest()[1], digest)
            self.assertEqual(factory.host_options(cfg)['expected_model_sha256'], digest)
            from test_movie_adapter.vox_engine_host import shared_host, close_shared, HostHold
            from test_movie_adapter.cadence_client import CadenceClient
            try:
                client = shared_host(factory.host_options(cfg))
                self.assertIsInstance(client, CadenceClient)
                with self.assertRaises(HostHold):
                    client.health()  # no movie GPU lease
            finally:
                close_shared()
