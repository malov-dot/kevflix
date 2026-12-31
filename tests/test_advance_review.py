import unittest
from unittest.mock import patch

from relay import actor_pipeline as ap, word_review


class ReviewTests(unittest.TestCase):
    def test_budget_uses_fresh_playback_and_does_not_wait(self):
        with patch('relay.playback_lead.seconds',side_effect=[0.,21.,55.,55.,55.,0.]) as lead:
            spare = ap.review_budget(None,'job',1,180,200,True)
            self.assertFalse(spare(.5))
            self.assertFalse(spare(.5))
            self.assertTrue(spare(2.))
            self.assertTrue(spare(3.))
            self.assertFalse(spare(.5))
            self.assertFalse(spare())
            self.assertFalse(ap.review_budget(None,'job',1,180,200,False)())
            self.assertEqual(lead.call_count,6)

    def select(self, delta, *, enabled=True, missing=False, unmeasured=False, alt=1.):
        calls=[]
        receipt=dict(seconds=2.,requested_text='Come back home',requested_seed=42)
        def render(seed):
            calls.append(seed)
            return 'retry',dict(receipt,requested_seed=seed)
        def check(path,receipt):
            return dict(readback='Come back' if missing and path=='retry' else 'Come back home',
                voice_unmeasured=unmeasured and path=='retry',error=0.)
        take=ap.choose_take('first',receipt,2.5,render=render,fit=lambda *t:t,check=check,
            seeds=(7,),repair_failed_voice=True,pitch_distance=lambda path:delta if path=='first' else alt,
            review_pitch=lambda cost:enabled)
        return take[0],calls

    def test_pitch_alternate_must_preserve_words_and_improve(self):
        self.assertEqual(self.select(4.),('retry',[7]))
        self.assertEqual(self.select(4.,missing=True),('first',[7]))
        self.assertEqual(self.select(4.,alt=3.6),('first',[7]))
        self.assertEqual(self.select(4.,unmeasured=True),('first',[7]))
        self.assertEqual(self.select(4.,enabled=False),('first',[]))
        self.assertEqual(self.select(.8),('first',[]))

    def review(self, *, change=False, overlap=False, enough=True, song=False):
        def word(text,a,b):
            return dict(text=text,start=a,end=b,probability=.9)
        row=dict(text='Я знаю',start=1.,end=2.,singing=song,
                 words=[word('Я',1.,1.23),word('знаю',1.64,2.)])
        turns=[dict(speaker='a',start=10.9,end=12.1)]
        if overlap:
            turns.append(dict(speaker='b',start=11.3,end=11.5))
        calls=[]
        def read(a,b,spoken):
            calls.append((a,b))
            extra='же' if change and len(calls)>1 else 'не'
            return [dict(words=[word('Я',1.-a,1.23-a),word(extra,1.3-a,1.5-a),
                                word('знаю',1.64-a,2.-a)])]
        rows,audit=word_review.recover([row],turns,10,10,20,10.,read,lambda:enough or not calls)
        self.assertEqual(row['text'],'Я знаю')
        return rows[0]['text'],len(calls)

    def test_missing_word_requires_two_matching_crops(self):
        self.assertEqual(self.review(),('Я не знаю',2))
        self.assertEqual(self.review(change=True),('Я знаю',2))
        self.assertEqual(self.review(overlap=True),('Я знаю',0))
        self.assertEqual(self.review(enough=False),('Я знаю',1))
        self.assertEqual(self.review(song=True),('Я знаю',0))

    def test_deadline_detaches_only_the_review_rpc(self):
        from types import SimpleNamespace
        from threading import Event
        from relay.movie_pipeline.analysis_service import LanguageClient,AnalysisCancelled
        from relay.movie_faults import MovieContentFallback
        owner=SimpleNamespace(cancelled=Event())
        def call(op,args,client):
            if client.cancelled.is_set():
                raise AnalysisCancelled('window_cancelled','stopped')
            return [dict(english='Thank you',basis='fixture')]
        client=LanguageClient(SimpleNamespace(config={},call=call),owner)
        rows=[dict(text='Спасибо',language='ru')]
        with patch('relay.movie_pipeline.analysis_service.time.monotonic',side_effect=[1.,3.1]):
            with self.assertRaises(MovieContentFallback) as context:
                client.review_english(rows)
        self.assertEqual(context.exception.fault_code,'review_deadline')
        self.assertFalse(owner.cancelled.is_set())
        self.assertEqual(client.english_batch(rows),[('Thank you','fixture')])
        owner.cancelled.set()
        with self.assertRaises(AnalysisCancelled):
            client.review_english(rows)
