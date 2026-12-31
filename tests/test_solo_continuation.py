"""Additional evidence for a returning actor with a single frozen sample."""
import copy
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from relay import movie_voices


def vector(score):
    return [score, math.sqrt(1-score**2)]


class SoloContinuation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/'voice.wav'
        self.samples = .1*np.sin(np.arange(16000*16)*.047)
        sf.write(path, self.samples[:48000], 16000)
        self.actor = 'speaker-001'
        self.local = 'KNOWN::'+self.actor
        self.row = dict(voice=dict(reference=str(path), reference_sha256='digest',
                                   source_intervals=[[0,3]]),
                        reference_vectors_sha256='digest', reference_vectors_version=4,
                        embedding_space='native', reference_vectors_space='native',
                        embedding=vector(.99), reference_vectors=[vector(1),vector(.9999),vector(1)])
        self.known = {self.actor:self.row}
        self.bank = SimpleNamespace(known=self.known,voice=lambda key:self.known[key]['voice'])
        self.bind = {'A':dict(reason='bound_existing',decision=self.actor,best=.89,margin=.6),
                     self.local:dict(reason='known_ok',decision=self.actor,best=1.)}
        self.report = dict(speaker_binding_evidence=dict(local_decisions=self.bind),speaker_evidence=[])
        self.turns = [dict(start=4,end=15,speaker='A')]
        self.cue = dict(id='line',start=8.,end=10.5,basis='audio',language='ru',probability=.95,
                        speaker='line-line', voice_source=dict(mode='line-own',bank_ident=self.actor,
                                                             local_speaker=self.local,bind_reason='known_ok'))
        self.events = {'Speech':.85}
        self.evidence = {'line':dict(events=self.events)}
        self.all = [self.cue]
        self.calls = []
        self.save(self.cue)

    def save(self, cue):
        self.report['speaker_evidence'].append(dict(start=cue['start'],end=cue['end'],
            resolved=True,basis='saved-actor-reference',speaker=self.local,candidates=[[.78,self.actor]]))

    def check_voice(self, accepted, *, score=.71, hz=140., consensus=True):
        cue = copy.deepcopy(self.cue)
        self.report.pop('movie_voices',None)
        def probe(c):
            self.calls.append(c['id'])
            return vector(score) if score is not None else None
        cuts = movie_voices.assign([cue],self.bank,self.evidence,self.turns,self.samples,16000,0.,
            lambda x,sr:100. if len(x)==48000 else hz,probe,self.report,3.,8.,
            all_cues=self.all,review=False,consensus=consensus)
        self.assertFalse(cuts)
        self.assertEqual(cue['speaker'],self.actor if accepted else 'line-line')
        if accepted:
            self.assertEqual(cue['voice_source']['delivery'],'base')
            return self.report['movie_voices']['line']['confirmed_base']['corroboration']
        self.assertNotIn('movie_voices',self.report)

    def test_greater_pitch_distance_requires_independent_agreement(self):
        self.assertEqual(self.check_voice(True),'saved_utterance')
        self.check_voice(False,consensus=False)
        self.check_voice(False,hz=170.)
        self.check_voice(False,score=.61)
        self.bind['A']['decision']='speaker-002'
        self.check_voice(False)
        self.bind['A']['decision']=self.actor
        self.report['speaker_evidence'][0]['candidates'].append([.70,'speaker-002'])
        self.check_voice(False)
        self.report['speaker_evidence'].clear()
        self.check_voice(False)

    def test_stale_reference_rival_or_weak_portions_cannot_support_voice(self):
        self.known['speaker-002']=dict(embedding_space='native',embedding=vector(.8))
        self.check_voice(False)
        self.known.pop('speaker-002')
        self.row['reference_vectors_sha256']='changed'
        self.check_voice(False)
        self.row['reference_vectors_sha256']='digest'
        self.row['reference_vectors'][-1]=[-1.,0.]
        self.check_voice(False)

    def test_pause_overlap_and_acting_are_protected(self):
        self.cue['separate_reply']=True
        self.check_voice(False)
        self.cue.pop('separate_reply')
        for label in ('Shout','Whispering','Yell','Bellow','Screaming'):
            self.events[label]=.05
            self.check_voice(False)
            self.events.pop(label)
        self.turns.append(dict(start=8.,end=8.5,speaker='B'))
        self.check_voice(False)

    def test_line_with_moderate_match_must_have_two_independent_neighbours(self):
        self.cue['voice_source'].update(local_speaker='A',bind_reason='bound_existing')
        left = dict(id='left',start=4.,end=7.6)
        right = dict(id='right',start=10.8,end=14.)
        self.all=[left,self.cue,right]
        self.report['speaker_evidence'].clear()
        self.save(left)
        self.check_voice(False,score=.58,hz=110.)
        self.save(right)
        self.assertEqual(self.check_voice(True,score=.58,hz=110.),'saved_neighbours')
        self.check_voice(False,score=.49,hz=110.)
        self.cue['source_cue_ids']=['line','other']
        self.evidence['other']=self.evidence['line']
        self.check_voice(False,score=.58,hz=110.)
        self.cue.pop('source_cue_ids')
        self.turns.append(dict(start=7.7,end=7.9,speaker='B'))
        self.check_voice(False,score=.58,hz=110.)

    def test_child_in_lean_window_needs_exact_parent_and_own_strong_probe(self):
        words=[dict(start=8.,end=10.5,text='One'),dict(start=10.6,end=12.,text='Two')]
        parent=dict(id='source',start=8.,end=12.,language='ru',basis='audio',speaker=self.local,
                    probability=.94,words=words)
        self.report.update(dialogue_raw_cues=[parent],speaker_evidence=[])
        self.evidence['source']=self.evidence.pop('line')
        self.cue.update(split_parent='source',split_reason='window_clause',words=words[:1])
        self.check_voice(False)
        self.assertFalse(self.calls)
        self.save(parent)
        self.check_voice(False,consensus=False)
        self.assertFalse(self.calls)
        self.assertEqual(self.check_voice(True),'saved_utterance')
        self.assertEqual(self.calls,['line'])
        self.check_voice(False,hz=110.,score=.61)
        self.check_voice(False,score=None)
        self.cue['words']=[dict(words[0],text='Different')]
        self.check_voice(False)
