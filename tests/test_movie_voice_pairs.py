"""CPU regressions for recurring dialogue with no single long reference."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from relay import movie_voices as mv
from relay.actor_reference import make_pure_reference


class MovieVoicePairs(unittest.TestCase):
    def setUp(self):
        self.ident = 'speaker-001'
        self.bank = SimpleNamespace(known={self.ident: dict(voice={})}, voice=lambda _: {})
        self.cues = [
            dict(id=str(i), text=str(i), language='ru', probability=.95, speaker=f'line-{i}',
                 start=t, end=t+2, speech_start=t, speech_end=t+2,
                 voice_source=dict(mode='line-own', local_speaker='A', bank_ident=self.ident,
                                   bind_reason='new_identity'))
            for i,t in enumerate((1,4,7))]
        self.turns = [dict(start=0, end=10, speaker='A')]
        self.samples = (.05*np.sin(np.arange(160000)*2*np.pi*150/16000))[:, None]
        self.evidence = {c['id']:dict(events={'Speech':.85}) for c in self.cues}
        self.report = {}

    def select(self, *, probe=lambda _: [1.,0.], minimum=3, limit=8, **kw):
        return mv.assign(self.cues, self.bank, self.evidence, self.turns, self.samples, 16000, 0,
                         lambda x,r:150., probe, self.report, minimum, limit, **kw)

    def test_pair_uses_exact_verified_source_cuts(self):
        cuts = self.select()[self.ident]
        self.assertEqual(cuts, self.cues[:2])
        self.assertTrue(all(c['speaker'] == self.ident for c in self.cues))
        self.assertEqual(self.report['movie_voices']['2']['base_cue_ids'], ['0','1'])
        with tempfile.TemporaryDirectory() as folder:
            choice = make_pure_reference(self.samples, cuts, 0, 16000, Path(folder)/'ref.wav',
                                         speech_regions=self.turns)
        self.assertEqual(choice['intervals'], [[.94,3.06],[3.94,6.06]])
        self.assertEqual(choice['voiced_seconds'], 4.)
        self.assertEqual(choice['text'], '0 1')

    def test_no_silence_credit_or_overlong_pair(self):
        self.assertFalse(self.select(minimum=4.1))
        self.assertFalse(self.select(limit=4.3))

    def test_peer_and_rival_checks(self):
        self.assertFalse(self.select(probe=lambda c:[0.,1.] if c is self.cues[2] else [1.,0.]))
        self.bank.known['speaker-002'] = dict(reference_vectors=[[0.,1.]])
        self.assertFalse(self.select(probe=lambda c:[.65,.76] if c is self.cues[2] else [1.,0.]))
        self.bank.known['speaker-002'] = dict(reference_vectors=[[.999,.01]])
        self.assertFalse(self.select())
        self.assertFalse(self.report)

    def test_no_mixing_local_labels_or_using_replies(self):
        self.cues[2]['voice_source']['local_speaker'] = 'B'
        self.assertFalse(self.select())
        self.cues[2]['voice_source']['local_speaker'] = 'A'
        self.cues[2]['separate_reply'] = True
        self.assertFalse(self.select())
        self.cues.pop()
        self.assertFalse(self.select())

    def test_padding_with_other_speech_refuses_pair(self):
        others = [dict(id='x', start=3.01, end=3.3), dict(id='y', start=6.02, end=6.3)]
        self.assertFalse(self.select(all_cues=self.cues+others))

    def test_variant_needs_a_detected_event(self):
        base = dict(db=-23, hz=150)
        for voice, event, expected in [(dict(db=-15, hz=175), 'Yell', 'yell'),
                                       (dict(db=-33, hz=None), 'Whispering', 'whisper')]:
            self.assertEqual(mv.delivery(voice, base, {'Speech':.8}), 'base')
            self.assertEqual(mv.delivery(voice, base, {event:.2}), expected)
