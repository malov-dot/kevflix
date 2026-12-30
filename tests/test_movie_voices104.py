"""CPU-only checks of per-movie acoustic matching and delivery selection."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from relay import movie_voices as mv


class MovieVoices(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.actor = 'speaker-001'
        self.base = dict(engine='actor', speaker=self.actor)
        self.known = {self.actor: dict(voice=self.base)}
        self.bank = SimpleNamespace(known=self.known, voice=lambda ident: self.known[ident]['voice'])
        self.samples = .05*np.sin(np.arange(16000*8)*2*np.pi*150/16000)
        self.turns = [dict(start=0, end=8, speaker='A')]

    def cue(self, i=0, length=2.2):
        a = 1+3*i
        return dict(id=str(i), speaker='line-'+str(i), language='ru', probability=.95,
                    start=a, end=a+length, speech_start=a, speech_end=a+length,
                    voice_source=dict(mode='line-own', bank_ident=self.actor, bind_reason='bound_existing'))

    def frozen(self):
        path = Path(self.tmp.name)/'voice.wav'
        sf.write(path, self.samples[:32000], 16000)
        self.base.update(reference=str(path))
        self.known[self.actor]['reference_vectors'] = [[1., 0.]]

    def select(self, *cues, event='Speech', probe=lambda c:[1., 0.], **kw):
        evidence = {c['id']:dict(events={event:.85}) for c in cues}
        self.report = {}
        return mv.assign(cues, self.bank, evidence, self.turns, self.samples, 16000, 0,
                         lambda x, r:150., probe, self.report, 2, 8, **kw)

    def test_requires_independent_confirmation(self):
        self.assertFalse(self.select(self.cue()))
        self.assertFalse(self.select(self.cue(), self.cue(1), event='Shout'))
        self.assertIn(self.actor, self.select(self.cue(), self.cue(1)))
        self.assertEqual(len(self.report['movie_voices']), 2)
        self.known[self.actor]['reference_vectors'] = [[1., 0.]]
        self.assertFalse(self.select(self.cue(), self.cue(1), probe=lambda c:[float(c['id']=='0'), float(c['id']=='1')]))

    def test_band_limited_dialogue_does_not_become_a_permanent_anchor(self):
        self.samples = .05*np.sin(np.arange(16000*8)*2*np.pi*900/16000)
        self.assertFalse(self.select(self.cue(), self.cue(1)))

    def test_clipped_stored_sample_cannot_replace_own_line(self):
        self.frozen()
        sf.write(self.base['reference'], np.clip(self.samples[:32000]*35,-1,1),16000)
        self.assertFalse(self.select(self.cue()))

    def test_style_and_reuse(self):
        self.frozen()
        for event, mode in [('Whispering', 'whisper'), ('Shout', 'yell')]:
            key = self.actor+'-'+mode
            c = self.cue()
            self.assertIn(key, self.select(c, event=event))
            self.assertEqual(c['speaker'], key)
            self.known[self.actor].setdefault('deliveries', {})[mode] = dict(self.base, speaker=key)
            self.assertFalse(self.select(self.cue(), event=event))
            self.assertEqual(self.report['movie_voices']['0']['origin'], 'frozen')

    def test_rival_and_rapid(self):
        self.frozen()
        c = self.cue(length=.55)
        self.select(c, probe=lambda c:[.7,.714])
        self.assertEqual(c['speaker'], 'line-0')
        self.select(c)
        self.assertEqual(c['speaker'], self.actor)
        self.known['speaker-002'] = dict(reference_vectors=[[.995,.1]])
        self.select(self.cue())
        self.assertFalse(self.report)

    def test_exclusions(self):
        self.frozen()
        for event in ('Singing', 'Music'):
            self.select(self.cue(), event=event)
            self.assertFalse(self.report)
        for flag in ('unclear', 'singing', 'overlapped', 'nonverbal'):
            self.select(dict(self.cue(), **{flag:True}))
            self.assertFalse(self.report)
        other = dict(id='other', start=3.21, end=4)
        self.assertFalse(self.select(self.cue(), event='Shout', all_cues=[other]))
        self.samples[:] = 1.
        self.select(self.cue())
        self.assertFalse(self.report)

    def test_pitch_bound(self):
        self.assertAlmostEqual(mv.pitch_target(300, 150), 150*2**(2/12))
        self.assertAlmostEqual(mv.pitch_target(152, 150), 152)
