"""Independent regressions for live translation, retry selection and song evidence."""
import unittest
import numpy as np

from relay import actor_pipeline as ap, hymt, russian, nonverbal, chorus


class LiveDub(unittest.TestCase):
    def test_runtime_loads_reviewed_voice_gate(self):
        from relay import actor_beta_hook, beta_caption_gate, beta_stable_gate
        self.assertIs(actor_beta_hook.pipeline_gate({}), beta_stable_gate)
        self.assertIs(beta_caption_gate.load_stable(), beta_stable_gate)

    def test_movie_cache_must_be_explicit(self):
        from relay.beta_stable_gate import path_allowed
        from pathlib import Path
        root=Path.cwd().resolve()
        self.assertFalse(path_allowed(root/'sample.wav'))
        self.assertTrue(path_allowed(root/'sample.wav',[root]))
        self.assertFalse(path_allowed(root/'profile'/'sample.wav',[root]))

    def test_translate_the_question_itself(self):
        source = 'Что вы собираетесь делать в следующем году?'
        prepared = russian.request(dict(language='ru', text=source, before='Привет!', after='Я еду в горы.'))
        self.assertEqual(prepared, {'language':'ru', 'text':source})
        for prompt in (hymt.message(source, 'ru', after='Я еду в горы.'),
                       russian.prompt(source, after='Я еду в горы.')):
            self.assertNotIn('Я еду', prompt)
            self.assertIn('Never answer', prompt)
        for mistake in ("I'm going skiing.", "Well, I'd go north.", "No, I won't."):
            self.assertEqual(russian.problem(source, mistake), 'answered_question')
        self.assertIsNone(russian.problem(source, 'What will you do next year?'))
        self.assertFalse(russian.answered_question('Я уезжаю. А ты?', "I'm leaving. And you?"))
        self.assertFalse(russian.answered_question('Ты идёшь?', "You're coming?"))

    def test_pronoun_still_has_context(self):
        row=russian.request(dict(text='Где она лежит?', language='ru', before='У тебя книга?', after='В комнате.'))
        self.assertEqual(row['before'],'У тебя книга?')
        self.assertNotIn('after',row)

    def test_full_names_both_orders_only(self):
        for source in ('Павел Иванович Соколов.', 'Соколов Павел Иванович.'):
            self.assertIsNone(nonverbal.translation_artifact_reason('Pavel Ivanovich Sokolov.', source))
        self.assertEqual(nonverbal.translation_artifact_reason(
            'Vot moya bolshaya mashina.', 'Вот моя большая машина.'), 'transliteration_not_translation')

    def test_extra_take_after_bad_voice_only(self):
        calls=[]
        def render(seed,text='We should leave now'):
            calls.append((seed,text))
            return text,dict(seconds=1.7,requested_text=text)
        def judge(path,receipt):
            return dict(readback=path, error=0, voice_issue='lost_voicing' if 'should' in path else None)
        first=render(42)
        path,r=ap.choose_take(*first,2.5,render=render,fit=lambda *v:v,check=judge,
                              seeds=(7,),concise=lambda:'We must go',concise_seeds=(42,7),
                              repair_failed_voice=True)
        self.assertEqual(path,'We must go')
        self.assertTrue(r['seed_retry']['accepted'])
        self.assertEqual(len(calls),3)

    def test_burst_retry_requires_same_words(self):
        for faulty in (True,False):
            def check(path,receipt):
                return dict(error=0,readback='Please' if faulty and path=='alt' else 'Please come home')
            receipt=dict(seconds=1.8,requested_text='Please come home')
            path,_=ap.choose_take('primary',dict(receipt,pitch_burst={'hz':380}),2,
                render=lambda seed:('alt',receipt),fit=lambda *v:v,check=check,seeds=(7,),repair_failed_voice=True)
            self.assertEqual(path,'primary' if faulty else 'alt')

    def test_backing_without_synchronized_refrain_is_not_singing(self):
        def cue(i):
            t=2*i
            return dict(id=str(i),start=t,end=t+1.9,text='one two three four five six',
                        words=[dict(text=w,start=t+j*.30) for j,w in enumerate('one two three four five six'.split())])
        cs = [cue(i) for i in range(7)]
        bg = np.zeros(14000,dtype=np.float32)
        bg[::1000]=.9
        self.assertIsNotNone(chorus.scored_repeat(cs,bg,1000,0.))
        self.assertIsNone(chorus.scored_repeat(cs,bg*0,1000,0.))
        self.assertIsNone(chorus.scored_repeat(cs[:2],bg,1000,0.))
        for c in cs:
            c['words']=c['words'][:2]
        self.assertIsNone(chorus.scored_repeat(cs,bg,1000,0.))
