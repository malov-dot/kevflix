"""Boundary children must independently match the frozen movie voice."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from relay import movie_voices as mv


class SplitVoiceReview(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'actor.wav'
        self.samples = .1 * np.sin(np.arange(16000 * 6) * .047)
        sf.write(path, self.samples[:48000], 16000)
        self.actor = 'speaker-001'
        local = 'KNOWN::' + self.actor
        known = {self.actor: dict(voice=dict(reference=str(path)), reference_vectors=[[1., 0.]])}
        self.bank = SimpleNamespace(known=known, voice=lambda ident: known[ident]['voice'])
        self.parent = dict(id='source', speaker=local, start=1., end=5., language='ru',
                           basis='audio', probability=.95,
                           words=[dict(start=1., end=3., text='Привет.'),
                                  dict(start=3.2, end=5., text='Пока.')])
        self.report = dict(dialogue_raw_cues=[self.parent], movie_voices={'existing': {}},
                           speaker_binding_evidence=dict(local_decisions={
                               local: dict(decision=self.actor, reason='known_ok')}))
        self.evidence = {'source': dict(events={'Speech': .85})}
        self.turns = [dict(start=1., end=5., speaker='A')]
        self.probes = []

    def child(self, index=0, **changes):
        word = copy.deepcopy(self.parent['words'][index])
        cue = dict(id=str(index), speaker='line-'+str(index), language='ru', basis='audio',
                   probability=.95, words=[word], start=word['start'], end=word['end'],
                   split_parent='source', split_reason='window_clause',
                   voice_source=dict(mode='line-own', bank_ident=self.actor, bind_reason='known_ok',
                                     local_speaker=self.parent['speaker']))
        cue.update(changes)
        return cue

    def assign(self, *cues, review=True, vectors=None, pitch=120.):
        def probe(cue):
            self.probes.append(cue['id'])
            return (vectors or {}).get(cue['id'], [1., 0.])
        cuts = mv.assign(cues, self.bank, self.evidence, self.turns, self.samples, 16000, 0.,
                         lambda x, sr: 120. if len(x) == 48000 else pitch,
                         probe, self.report, 3., 8., review=review)
        self.assertEqual(cuts, {})
        return [cue['speaker'] for cue in cues]

    def test_only_child_with_own_match_uses_frozen_reference(self):
        self.assertEqual(self.assign(self.child(), review=False), ['line-0'])
        self.assertEqual(self.probes, [])
        self.assertEqual(self.assign(self.child(), self.child(1, split_reason='prepared_prefix'),
                                     vectors={'0': [0., 1.]}), ['line-0', self.actor])
        self.assertEqual(self.probes, ['0', '1'])
        audit = self.report['movie_voices']
        self.assertEqual(set(audit), {'existing', '1'})
        self.assertEqual(audit['1']['event_parent'], 'source')
        self.assertEqual(audit['1']['origin'], 'frozen')
        self.assertFalse(audit['1']['supported_run'])

    def test_parent_cannot_override_child_exclusions(self):
        for flag in ('singing', 'nonverbal', 'overlapped', 'turn_overlap', 'unclear', 'isolated_reply'):
            self.assertEqual(self.assign(self.child(**{flag: True})), ['line-0'])
        self.evidence['0'] = dict(events={'Singing': .9})
        self.assertEqual(self.assign(self.child()), ['line-0'])
        self.assertFalse(self.probes)

    def test_parent_must_be_clean_and_present(self):
        for event, value in [('Music', .35), ('Singing', .05), ('Choir', .2),
                             ('Whispering', .2), ('Shout', .2), ('Speech', .1)]:
            self.evidence['source']['events'] = {'Speech': .8, event: value}
            self.assertEqual(self.assign(self.child()), ['line-0'])
        self.evidence['source'] = dict(events={'Speech': .9}, reason='protected')
        self.assertEqual(self.assign(self.child()), ['line-0'])
        self.evidence.clear()
        self.assertEqual(self.assign(self.child()), ['line-0'])
        self.assertFalse(self.probes)

    def test_reject_inconsistent_source_and_other_speakers_in_parent(self):
        for changes in (dict(split_parent='wrong'), dict(start=1.1), dict(language='en'),
                        dict(words=[dict(start=1., end=3., text='Other')])):
            self.assertEqual(self.assign(self.child(**changes)), ['line-0'])
        self.turns.append(dict(start=3.5, end=4., speaker='B'))
        self.assertEqual(self.assign(self.child()), ['line-0'])
        self.assertFalse(self.probes)

    def test_no_new_seed_and_no_bypass_for_pitch_or_close_rival(self):
        self.assertEqual(self.assign(self.child(), pitch=170.), ['line-0'])
        self.bank.known['speaker-002'] = dict(reference_vectors=[[.999, .01]])
        self.assertEqual(self.assign(self.child()), ['line-0'])
        self.bank.known[self.actor]['voice'].clear()
        self.assertEqual(self.assign(self.child(), self.child(1)), ['line-0', 'line-1'])
