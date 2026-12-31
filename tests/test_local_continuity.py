import unittest

import numpy as np

from relay import actor_pipeline as ap, borrowed_reference as br
from relay.scene_consensus import local_continuity
from relay.voice_integrity import solo_after_overlap


class LocalVoice(unittest.TestCase):
    def setUp(self):
        self.cues=[]
        self.evidence={}
        self.turns=[]
        self.voices={}
        for i in range(4):
            key=str(i)
            a,b=1.+4*i,3.5+4*i
            src=dict(mode='line-own',local_speaker='A',bind_reason='ambiguous',line_reason='every_line_own')
            ref=dict(cue_id=key,source_interval=[a,b])
            self.cues.append(dict(id=key,start=a,end=b,local_speaker='A',voice_source=src,
                                  language='ru',speaker='line-'+key,line_reference=ref,
                                  words=[dict(start=a,end=b,text='speech')]))
            self.evidence[key]=dict(events=dict(Speech=.7),features=dict(rms_active_db=-24.))
            self.turns.append(dict(start=a,end=b,speaker='A'))
            self.voices['line-'+key]=dict(line_reference=ref)

    def evaluate(self,sim=lambda a,b:.7):
        self.picks={}
        return local_continuity(self.cues,self.cues,self.turns,self.voices,self.picks,
                                self.evidence,lambda c:200 if c['id']=='3' else 140,sim)

    def test_one_local_voice_no_global_id(self):
        out=self.evaluate()
        self.assertEqual(len(out),3)
        self.assertEqual(len({r['donor'] for r in out.values()}),1)
        cue=self.cues[-1]
        pick=dict(self.picks['3'])
        donor=pick.pop('donor')
        self.assertTrue(pick['pitch_mismatch'])
        cue['voice_source'].update(**pick,mode=br.MODE,donor_cue_id=donor['id'])
        cue['speaker']=donor['speaker']
        def admit():
            return br.borrowed_voice(cue,self.voices,{x['id']:x for x in self.cues})
        self.assertIsNotNone(admit())
        cue['voice_source']['pitch_delta']=7.1
        self.assertIsNone(admit())

    def test_distinct_actors_missing_or_weak_evidence(self):
        for bad in (.35,float('nan'),None):
            self.assertFalse(self.evaluate(lambda a,b:bad if a['id']=='0' else .7))
        self.cues[0]['local_speaker']='B'
        self.cues[1]['local_speaker']='B'
        self.assertFalse(self.evaluate())

    def test_no_double_borrow_or_overlap(self):
        self.turns.append(dict(start=1.3,end=6.2,speaker='B'))
        self.assertFalse(self.evaluate())

    def test_relaxed_voice_must_be_entirely_solo(self):
        c=dict(id='x',start=0.,end=2.,overlap_relaxed='no_second_transcribed_line',
               overlap_intervals=[[.3,.7]])
        meta=dict(cue_id='x',transcript_basis='reference-only-expanded-or-trimmed',source_interval=[.7,2.])
        voice=dict(actor_id='line-x',source_intervals=[[.7,2.]],line_reference=meta)
        self.assertTrue(solo_after_overlap(c,voice))
        self.assertFalse(solo_after_overlap(c,dict(voice,actor_id='line-y')))
        c['overlap_intervals'][0][1]+=.001
        self.assertFalse(solo_after_overlap(c,voice))

    def test_sung_phrase_between_spoken_replies(self):
        cues=[dict(id=str(i),language='ru',text='Реплика.',start=i*2.,end=i*2.+1.5) for i in range(3)]
        evidence={c['id']:dict(events={'Speech':.8,'Music':.2,'Singing':.05},
                 features=dict(rms_active_db=-23.,tone_run_s=.8,tone_share=.8,
                               longest_held_note_s=.3,voiced_fraction=.7)) for c in cues}
        evidence['1']['events']['Speech']=.18
        ap.protect_song_phrases(cues,evidence,background=np.ones((6*16000,2))*.07,rate=16000)
        self.assertEqual([bool(c.get('unclear')) for c in cues],[False,True,False])

    def test_reference_extension_preserves_pcm_and_excludes_overlap(self):
        from relay.reference_samples import quiet_own_plan
        c=dict(id='A',language='ru',text='voice',start=1.,end=1.92,words=[dict(start=1.,end=1.92)])
        turns=[dict(start=.9,end=1.8,speaker='A')]
        z=np.ones((48000,2),dtype=np.float32)*.03
        def plan(score=.97):
            return quiet_own_plan(c,turns,[c],z,0.,16000,verify_edges=lambda core,extended:score)
        self.assertIsNone(plan(.55))
        self.assertIsNone(plan(float('nan')))
        self.assertFalse(plan()['quiet_shoulders'])
        z[31200:31360,1]=.4
        self.assertIsNone(plan())
        z[:]=.03
        turns.append(dict(start=1.935,end=2.25,speaker='B'))
        self.assertIsNone(plan())
