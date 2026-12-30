"""CPU tests for voice continuity and bounded translation packing."""
from types import SimpleNamespace
import unittest

from relay import hymt, movie_voices as mv
from relay.language import Qwen3Translator


class Continuity(unittest.TestCase):
    def setUp(self):
        self.known = {'speaker-001':dict(embedding=[1.,0.,0.],reference_vectors=[[1.,0.,0.]])}
        self.bank = SimpleNamespace(known=self.known)
        self.r = {'speaker_binding_evidence':{'local_decisions':{'a':dict(
            decision='speaker-001',reason='bound_existing',best=.8,margin=.3)}}}
        self.cues = [dict(id=str(i),start=2*i,end=2*i+1.9,local_speaker='a') for i in range(4)]
        self.v = [[.56,.83,0.],[.90,.43,0.],[.57,.82,0.],[.92,.39,0.]]

    def select(self, indexed=None):
        return mv.supported_run([(c,{},dict(Speech=.8),'raw') for c in self.cues],
            'speaker-001',self.bank,lambda c:self.v[int(c['id'])],self.r,indexed or self.cues)

    def test_anchor_and_run(self):
        self.assertEqual(self.select(),set('0123'))
        self.v = [[.59,.8,0.]]*4
        self.assertFalse(self.select())

    def test_outlier_and_rival(self):
        self.v[2]=[.56,-.83,0.]
        self.assertFalse(self.select())
        self.v[2]=[.56,.83,0.]
        self.known['speaker-002']=dict(embedding=[.6,.8,0.])
        self.assertFalse(self.select())

    def test_intervening_turn(self):
        intruder=dict(id='other', start=3.9, end=4.)
        order=self.cues[:2]+[intruder]+self.cues[2:]
        self.assertFalse(self.select(order))
        intruder['separate_reply']=True
        self.assertEqual(self.select(order),set('0123'))
        self.r['speaker_binding_evidence']['local_decisions']['a']['margin']=.05
        self.assertFalse(self.select(order))

    def test_separate_unresolved_reply(self):
        def trial(language='de',different=True,clone=True,singing=False):
            cues=[dict(c,language=language,speaker='a' if i==0 else None,
                       text='Ja.' if i==0 else 'Warum?',probability=.9) for i,c in enumerate(self.cues[:2])]
            ev={c['id']:dict(events=dict(Speech=.7,Singing=.5 if singing else .0)) for c in cues}
            mv.mark_replies(cues,ev,lambda c:[0.,1.] if different and c is cues[1] else [1.,0.],lambda c:clone)
            return cues[1].get('separate_reply')
        self.assertTrue(trial())
        self.assertFalse(trial(different=False))
        self.assertFalse(trial(singing=True))
        self.assertFalse(trial(clone=False))
        self.assertFalse(trial(language='en'))


class ShortTranslations(unittest.TestCase):
    def setUp(self):
        self.config=SimpleNamespace(hidden_size=4096,intermediate_size=14336,num_hidden_layers=32,
            num_key_value_heads=8,head_dim=128,vocab_size=128167)
        self.t=object.__new__(Qwen3Translator)
        self.t.model=SimpleNamespace(config=self.config)
        self.t.max_input=640
        self.t.batch=2

    def test_blocks(self):
        self.assertEqual(self.t._short_batch_rows([155]*6),4)
        self.assertEqual(self.t._short_batch_rows([180,200,300,600]),3)
        self.assertEqual(self.t._short_batch_rows([300,400,600,600]),2)
        self.t.model=None
        self.assertEqual(self.t._short_batch_rows([50]*5),2)

    def test_both_limits(self):
        def memory(n,w):
            return n*w*(131072+8*(4096+14336))+n*128167*8,n*(w+160)*131072+n*128167*8
        for n in (3,4):
            for w in range(1,737):
                if hymt.short_batch_fits(self.config,n,w,reserved_rows=2,reserved_width=736,new_tokens=160):
                    for use,total in zip(memory(n,w),memory(2,736)):
                        self.assertLessEqual(use,total*.9)
