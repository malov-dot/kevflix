import unittest
from unittest.mock import Mock, patch
import numpy as np
from relay import actor_pipeline as actor, recognition_review as review, russian_corrections as rc


class AcousticRecheck(unittest.TestCase):
    def setUp(self):
        self.audio=np.zeros((48000*8,2),dtype=np.float32)
        self.audio[48000*2:48000*4]=.04
        self.lines=[dict(start=0.,end=1.,text='здесь'),dict(start=5.,end=7.,text='теперь')]
        self.observed=[dict(start=.28,end=1.2,text='мы рядом',words=[
             dict(start=.28,end=.55,probability=.9,text=' мы'),
             dict(start=.56,end=1.2,probability=.9,text=' рядом')])]
        self.client=Mock()
        self.client.audio_events.return_value=[dict(Speech=.54)]
        self.read=Mock(return_value=self.observed)

    def check(self,second):
        with patch.object(review,'_original',return_value=second):
            return review.recover_unheard(self.lines,self.audio,self.audio,48000,20.,20.,28.,
                                          'test.wav',self.read,None,self.client,lambda:True)

    def test_consensus_with_no_diarized_turn(self):
        rows,checks=self.check(self.observed)
        self.assertEqual(checks[0]['added'],1)
        self.assertEqual(rows[1]['text'],'мы рядом')
        self.assertAlmostEqual(rows[1]['start'],checks[0]['start']+.28)
        self.assertEqual(rows[::2],self.lines)

    def test_single_word_away_from_cut(self):
        word=dict(text=' Тихо.',start=.36,end=.98,probability=.9)
        rows=[dict(start=.36,end=.98,text='Тихо.',words=[word])]
        self.read.return_value=rows
        self.assertEqual(self.check(rows)[1][0]['added'],1)
        word.update(start=1.98,end=2.02)
        self.assertEqual(self.check(rows)[1][0]['added'],0)

    def test_more_than_three_gaps_with_lead_and_stop_on_seek(self):
        gaps=[(i,i+.9) for i in range(5)]
        self.client.audio_events.side_effect=lambda _,spans:[dict(Music=1.) for _ in spans]
        with patch.object(review,'acoustic_gaps',return_value=gaps):
            for budget,expected in (([True,True],5),([True,False],3)):
                self.client.reset_mock()
                _,checks=review.recover_unheard([],self.audio,self.audio,48000,20.,20.,28.,
                    'test.wav',self.read,None,self.client,Mock(side_effect=budget))
                self.assertEqual(sum(len(c.args[1]) for c in self.client.audio_events.call_args_list),expected)
                if expected<5:
                    self.assertEqual(checks[-1]['candidates'],5-expected)
        self.read.assert_not_called()

    def test_gap_budget_rechecks_playback_and_charges_later_reviews(self):
        with patch('relay.playback_lead.seconds',side_effect=[0.,24.,30.,30.,30.,41.,0.]):
            spare=actor.review_budget(None,'job',1,60.,90.,True)
            self.assertFalse(spare(.75,gap=True))
            self.assertFalse(spare(.75,gap=True))
            self.assertTrue(spare(.75,gap=True))
            self.assertTrue(spare(.75,gap=True))
            self.assertFalse(spare(.75,gap=True))
            self.assertFalse(spare(.25))
            self.assertFalse(spare(.75,gap=True))

    def test_no_extra_work_on_seek_or_stall(self):
        result,checks=review.recover_unheard([],self.audio,self.audio,48000,20.,20.,28.,
                                          'test.wav',self.read,None,self.client,lambda:False)
        self.assertEqual(result,[])
        self.assertEqual(checks[0]['result'],'low_lead')
        self.client.audio_events.assert_not_called()
        self.read.assert_not_called()

    def test_no_music_guessing(self):
        self.client.audio_events.return_value=[dict(Speech=.62,Singing=.1)]
        self.assertEqual(self.check(self.observed)[0],self.lines)
        self.read.assert_not_called()

    def test_disagreement_or_bad_timing(self):
        for change in (dict(text=' где'),dict(start=.02),dict(probability=.2)):
            second=dict(self.observed[0])
            second['words']=[dict(second['words'][0],**change),second['words'][1]]
            self.assertEqual(self.check([second])[0],self.lines)
        self.audio[:]=0
        self.assertEqual(self.check(self.observed)[1],[])


class MixedSongReview(unittest.TestCase):
    def test_original_confirms_lyric_pair_but_not_spoken_interruptions(self):
        for speech, music, expected in ((.30,.55,True),(.44,.50,False),(.20,.30,False)):
            rows=[dict(id=i,language='ru',start=10.+2*i,end=11.+2*i,text='') for i in range(3)]
            ev={i:dict(features=dict(tone_run_s=.4,tone_share=.5),
                       events=dict(Music=.08,Speech=.35,Singing=.03)) for i in range(3)}
            ev[2]['events']['Speech']=.8
            check=Mock(return_value=[dict(Music=music,Speech=speech,Singing=.04)])
            actor.protect_song_phrases(rows,ev,origin=10.,mix_events=check)
            check.assert_called_once_with([[0.,3.]])
            self.assertEqual([bool(c.get('unclear')) for c in rows],[expected,expected,False])


class SpeakerReview(unittest.TestCase):
    def make(self,words,starts,ends,turns,scores,hz=None,group=False):
        tokens=[dict(text=' '+w,start=a,end=b,probability=.9) for w,a,b in zip(words.split(),starts,ends)]
        cue=dict(id='a',start=starts[0],end=ends[-1],language='ru',basis='audio',text=words,words=tokens)
        if group:
            from relay.dialogue_units import _unit
            cue=_unit([cue],'transcript-utterance','A')
        return rc.split_exchanges([cue],[],[],0.,window=(0.,10.,11.),turns=turns,
                                  compare=Mock(side_effect=scores),pitch=Mock(side_effect=hz))

    def test_hidden_answer(self):
        def read(scores,group=False):
            return self.make('верни свои вещи не вернём ничего',
                     [1,1.6,2.1,2.7,2.9,3.5],[1.6,2.1,2.5,2.9,3.5,4.3],
                     [dict(speaker='A',start=.8,end=5.)],scores,group=group)
        self.assertEqual([c['text'] for c in read([.22,.26])],['верни свои вещи','не вернём ничего'])
        self.assertEqual(len(read([.22,.26],group=True)),2)
        self.assertEqual(len(read([.22,.45],group=True)),1)
        self.assertEqual(len(read([.22,.45])),1)
        self.assertEqual(len(read([None])),1)

    def test_independent_new_turn(self):
        rows=self.make('все ждут тебя вы кто такие',
             [1,1.5,2.,2.75,3.2,3.7],[1.5,2.,2.55,3.2,3.7,4.4],
             [dict(speaker='B',start=2.7,end=4.4)],[.1,.16])
        self.assertEqual(len(rows),2)

    def test_short_first_voice(self):
        def read(hz):
            return self.make('сегодня почему вы так решили',
                [1.,1.96,2.3,2.7,3.],[1.7,2.3,2.7,3.,3.7],
                [dict(speaker='A',start=.8,end=3.7)],[.09,.07],hz)
        self.assertEqual(len(read([150.,270.])),2)
        self.assertEqual(len(read([150.,159.])),1)

    def test_clean_retry_over_scratchy_alternate(self):
        def render(seed,text=None):
            return ('short' if text else 'alternate'),dict(seconds=1.,requested_text=text or 'We are here.')
        def check(p,r):
            return dict(voice_issue='register_shift' if p=='full' else None,
                        review_voicing=p=='alternate',readback=r['requested_text'],error=0.)
        picked,_=actor.choose_take('full',dict(seconds=1.,requested_text='We are here.'),
                 2.,fit=lambda *args:args,render=render,seeds=(7,),repair_failed_voice=True,
                 concise=lambda:"We're here.",check=check)
        self.assertEqual(picked,'short')
