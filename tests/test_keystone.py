"""No live GPU, model or Keystone operations."""
from types import SimpleNamespace
import unittest
import threading
from unittest.mock import Mock, patch

from relay.app_runtime.keystone import Keystone, required_budget
from relay.movie_faults import MovieResourceWait
from relay.language import (LanguageTools, Qwen3Translator, qwen3_batch_size, qwen3_policy,
                            qwen3_int8_budget)


class ExpertCache(unittest.TestCase):
    def setUp(self):
        self.engine = Keystone(8094, 13969)
        self.idle = dict(serial=44, state='normal', reserved_mib=0, free_mib=4562, pool_mib=11416,
                         lease_seconds_left=None)
        self.held = dict(self.idle, serial=45, state='held', reserved_mib=13969, met=True,
                         lease_seconds_left=11, free_mib=14110)
        self.engine.check_activity = Mock()

    def test_dry_plan_and_conditional_renew(self):
        client = self.engine
        client.status = Mock(side_effect=[self.idle, self.idle, self.held, self.held, self.held])
        self.assertEqual(client.plan(), self.idle)
        client.status.assert_called_once_with()
        client.reserve()
        client.next_renew = 0
        client.monitor()
        self.assertEqual([c.args[0] for c in client.status.call_args_list if c.args],
                         [dict(headroom_mib=13969, lease_seconds=12),
                          dict(headroom_mib=13969, lease_seconds=12, renew=True)])

    def test_refuse_another_lease_or_impossible_target(self):
        for s in (self.held, dict(self.idle, pool_mib=2000)):
            self.engine.status = Mock(return_value=s)
            with self.assertRaises(MovieResourceWait):
                self.engine.reserve()
            self.engine.status.assert_called_once_with()

    def test_cannot_renew_expired_or_replaced_lease(self):
        self.engine.serial = 45
        for change in (dict(serial=46), dict(reserved_mib=13968), dict(lease_seconds_left=1),
                       dict(met=False), dict(state='releasing')):
            self.engine.status = Mock(return_value=dict(self.held, **change))
            with self.assertRaises(MovieResourceWait):
                self.engine.monitor()
            self.engine.status.assert_called_once_with()

    def test_fail_closed_on_missing_or_busy_engine(self):
        engine = Keystone(8094, 13969)
        for text in ('', 'basalt_requests_running 0\n', 'basalt_requests_running 1\nbasalt_requests_waiting 0\n',
                     'basalt_requests_running 0\nbasalt_requests_waiting 1\n'):
            engine.request = Mock(return_value=text)
            with self.assertRaises(MovieResourceWait):
                engine.check_activity()

    def test_budget_cap_respected(self):
        with self.assertRaises(ValueError):
            required_budget({'gpu_lease': {'budget_cap_mib': 1000}})


class SharedTranslation(unittest.TestCase):
    def test_weights_unchanged_and_batch_reduced(self):
        dims = dict(hidden_size=4096, intermediate_size=12288, num_hidden_layers=36, vocab_size=151936,
                    num_attention_heads=32, num_key_value_heads=8, head_dim=128)
        self.assertEqual(qwen3_batch_size({}), 16)
        batch = qwen3_batch_size({'gpu_lease': {'sem_mode': 'keystone'}})
        self.assertEqual(batch, 2)
        a, b = [qwen3_int8_budget(dims, batch=n) for n in (16, batch)]
        self.assertEqual(a['resident_mib'], b['resident_mib'])
        self.assertLess(b['footprint_mib'], a['footprint_mib'])
        self.assertNotEqual(qwen3_policy('int8', batch=batch), qwen3_policy('int8'))
        translator = Qwen3Translator('.', quantization='int8', batch=batch)
        translator.tokenizer = lambda *a, **k: dict(input_ids=[1])
        translator.load = Mock()
        translator._run = Mock(side_effect=lambda chunk: [r[0] for r in chunk])
        cues = ['Hallo ' + str(i) for i in range(5)]
        self.assertEqual(translator.translate_batch([(c, 'de') for c in cues]), cues)
        self.assertEqual([len(c.args[0]) for c in translator._run.call_args_list], [2, 2, 1])

    def test_recognition_and_translation_switch_in_order(self):
        history = []
        tools = object.__new__(LanguageTools)
        tools.loading = threading.RLock()  # Mirror the constructor without opening models.
        tools.share_vram, tools.asr_parked = True, True
        tools.asr = SimpleNamespace(model=Mock())
        tools.asr.model.load_model.side_effect = lambda: history.append('recognize')
        tools.asr.model.unload_model.side_effect = lambda to_cpu: history.append('unload' if to_cpu else 'wrong')
        q = Qwen3Translator('.', quantization='int8', batch=2)
        q.model = SimpleNamespace(model=SimpleNamespace(layers=[Mock() for _ in range(36)]))
        for layer in q.model.model.layers:
            layer.to.side_effect = history.append
        q.translate_batch = Mock(side_effect=lambda rows: history.append('translate'))
        tools.translator = tools.qwen3 = q
        tools._qwen3_translator = lambda: q
        with patch.object(q, '_release_cache'):
            tools._asr_model()
            tools._asr_model()
            tools._qwen3_translate([('Hallo', 'de')])
        self.assertEqual(history, ['cpu'] * 12 + ['recognize', 'unload'] + ['cuda:0'] * 12 + ['translate'])
