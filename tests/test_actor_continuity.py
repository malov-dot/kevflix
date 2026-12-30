"""Actor identity should survive pitch changes without inheriting another actor's lines."""
from types import SimpleNamespace
import math
import unittest

from relay import movie_voices as mv, tone_fit


def unit(x, y=0):
    return [x, y, math.sqrt(1 - x*x - y*y)]


class ActorContinuity(unittest.TestCase):
    def setUp(self):
        self.cue = dict(start=0, end=1.9, voice_source=dict(local_speaker='A', bind_reason='bound_existing'))
        self.report = {'speaker_binding_evidence': {'local_decisions': {
            'A': dict(decision='actor', reason='bound_existing', best=.8, margin=.2)}}}
        self.bank = SimpleNamespace(known={
            'actor': dict(embedding=unit(1), reference_vectors=[unit(0, 1)]),
            'other': dict(embedding=[-1, 0, 0], reference_vectors=[[0, -1, 0]])})

    def proof(self, v):
        return mv.confirmed_base(self.cue, 'actor', v, self.bank, self.report)

    def test_agreement_is_per_utterance(self):
        self.assertIsNotNone(self.proof(unit(.69, .52)))
        self.assertIsNone(self.proof(unit(.66, .2)))
        self.assertIsNone(self.proof(unit(.27, .62)))
        self.assertIsNone(self.proof(None))
        self.cue['end'] = 1.1
        self.assertIsNone(self.proof(unit(.69, .52)))
        self.assertIsNotNone(self.proof(unit(.66, .6)))
        self.cue['source_cue_ids'] = ['a', 'b']
        self.assertIsNone(self.proof(unit(.66, .6)))

    def test_rival_and_inconsistent_mapping_veto(self):
        v = unit(.67, .55)
        self.bank.known['other']['embedding'] = v
        self.assertIsNone(self.proof(v))
        self.bank.known['other'] = dict(reference_vectors=[v])
        self.assertIsNone(self.proof(v))
        del self.bank.known['other']
        self.assertIsNone(self.proof(v))
        self.bank.known['other']=dict(embedding=[-1,0,0],reference_vectors=[[0,-1,0]])
        self.report['speaker_binding_evidence']['local_decisions']['A']['decision'] = 'other'
        self.assertIsNone(self.proof(v))

    def test_short_exchange_with_one_coarse_label_is_split(self):
        for same, changed, separate in [(False, True, True), (True, True, False), (False, False, False)]:
            a = dict(id='l', speaker='A', language='ru', text='Почему вы', probability=.9,
                     start=1., end=1.8, f0_median_hz=160)
            b = dict(a, id='r', speaker=None, text='Влюблён?', start=2.8, end=3.5,
                     f0_median_hz=245 if changed else 160)
            ev = {k:dict(events={'Speech':.8}) for k in ('l','r')}
            mv.mark_replies([a,b], ev, lambda c:[1,0] if same or c is a else [0,1], lambda c:c is b)
            self.assertEqual(bool(b.get('separate_reply')),separate)

    def test_distinct_answer_is_not_appended_to_question(self):
        a = dict(id='l', speaker='A', language='ru', text='Зачем?', probability=.9, start=1., end=2.3)
        b = dict(a, id='r', speaker=None, text='Из любви.', start=2.5, end=3.2)
        ev = {k:dict(events={'Speech':.8}) for k in ('l','r')}
        mv.mark_replies([a,b], ev, lambda c:[1,0] if c is a else [0,1], lambda c:c is a)
        self.assertTrue(b.get('separate_reply'))

    def test_unknown_answer_cannot_borrow_question_on_pitch_alone(self):
        from relay.borrowed_reference import check_reply_donors
        donor = dict(id='a',text='A question?',line_reference={'source_interval':[0,1]},start=0,end=1)
        reply = dict(id='b',text='Yes.',start=1.2,end=2.)
        for score, expected in [(.15,False),(.7,True)]:
            picks = {'b':dict(donor=donor, label_relation='unknown', adjacent=True)}
            check_reply_donors([donor,reply],picks,[],{'b':'reference_too_short'},set(),{},
                               lambda a,b:score,lambda d:True)
            self.assertEqual('b' in picks,expected)

    def test_same_label_and_pitch_cannot_override_a_different_actor(self):
        from relay.borrowed_reference import check_reply_donors
        d = dict(id='x', text='Okay.', start=0, end=1, line_reference=dict(source_interval=[0,1]))
        c = dict(id='y', text='No.', start=1.2, end=1.8)
        picks = {'y':dict(donor=d, label_relation='same', same_raw_label=True, pitch_mismatch=False)}
        check_reply_donors([d,c],picks,[],{'y':'reference_too_short'},set(),{},
                           lambda a,b:.12,lambda d:True)
        self.assertFalse(picks)

    def test_one_constant_small_adjustment_only_for_high_register(self):
        local_rise = [(0., 0.), (.5, 0.), (1., -3.)]
        self.assertFalse(tone_fit.sustained_reduction(local_rise, 240, 230))
        self.assertFalse(tone_fit.sustained_reduction(local_rise, 195, 230))
        self.assertEqual(tone_fit.sustained_reduction([(0., -4.), (.5, -3.)], 330, 250), 1.5)
