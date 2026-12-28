import unittest
from unittest.mock import Mock

from relay import actor_pipeline as ap, dialogue_units as units, borrowed_reference as br
from relay.nonverbal import nonverbal_audio_reason


def cue(key, start, end, language='es', label='A'):
    return dict(id=key, start=start, end=end, language=language, local_speaker=label,
                words=[dict(start=start, end=end)], speaker='line-'+key,
                voice_source=dict(bank_ident='role-1', bind_reason='bound_existing'),
                line_reference=dict(source_interval=[start, end], cue_id=key))


class AutomaticDialogue(unittest.TestCase):
    def setUp(self):
        self.cues=[cue('a',1.,4.),cue('b',5.,6.2),cue('c',7.,8.2)]
        self.voices={c['speaker']:dict(line_reference=c['line_reference']) for c in self.cues}
        self.turns=[dict(start=0, end=9, speaker='A')]

    def reply(self, similarity, evidence=None):
        a,b,c=self.cues
        b.update(isolated_reply=True)
        b.pop('line_reference')
        picks={'b':dict(donor=a)}
        result=br.check_reply_donors(self.cues,picks,self.turns,{'b':'reference_too_short'},set(),
                                    evidence or {},similarity,lambda d:True)
        return picks,result['b']

    def test_preserve_existing_clean_probe(self):
        picks,result=self.reply(Mock(side_effect=AssertionError),{'b':dict(donor='a',similarity=.72)})
        self.assertEqual(result['result'],'verified-probe')
        self.assertEqual(picks['b']['donor']['id'],'a')

    def test_pace_uses_the_same_word_count_for_spoken_contractions(self):
        self.assertEqual(ap.english_word_count("I don’t think he’s home."),5)
        self.assertEqual(ap.english_word_count("I don't think he's home."),5)
        self.assertIsNotNone(ap.overlong_translation("I don't think he's home.",1.6))
        self.assertIsNone(ap.overlong_translation("I don't think he's home.",1.7))

    def test_next_strict_donor_on_conflict(self):
        picks,result=self.reply(Mock(side_effect=[.018,.78]))
        self.assertEqual(result['result'],'matched')
        self.assertEqual(picks['b']['donor']['id'],'c')

    def test_unmatched_reply_keeps_original(self):
        picks,result=self.reply(Mock(side_effect=[.018,None]))
        self.assertEqual(result['result'],'original')
        self.assertNotIn('b',picks)

    def test_scene_uses_next_nearest_voice_without_chaining(self):
        self.cues[2].update(end=9.,line_reference=dict(source_interval=[7.,9.],cue_id='c'))
        picks={}
        matched=br.stabilize_scene(self.cues,self.voices,picks,self.turns,[],lambda c:190.,
            lambda c,d: .81 if c['id']=='b' and d['id']=='a' else .2,{})
        self.assertEqual(matched['b']['donor'],'a')
        self.cues[1]['film_speaker']='first'
        self.cues[0]['film_speaker']='second'
        self.assertFalse(br.stabilize_scene(self.cues,self.voices,{},self.turns,[],lambda c:190.,
            lambda c,d:.81 if c['id']=='b' and d['id']=='a' else .2,{}))

    def match(self, pitches=None, reviewed=(), existing=None, score=.72, refused=None):
        picks={} if existing is None else existing
        matched=br.stabilize_scene(self.cues,self.voices,picks,self.turns,reviewed,
                                    lambda c:(pitches or {}).get(c['id'],190.),lambda c,d:score,refused or {})
        return matched,picks

    def test_consistent_admitted_reference_for_short_turns(self):
        for code in ('es','ru','ja','de','ar','fr','zh'):
            for c in self.cues:c['language']=code
            matched,picks=self.match()
            self.assertEqual({k:m['donor'] for k,m in matched.items()},{'b':'a','c':'a'})
        b=self.cues[1]
        b['speaker']='line-a'
        b['voice_source'].update(mode='borrowed-reference',donor_cue_id='a',label_relation='scene',
                                 same_raw_label=True,pitch_mismatch=False)
        by_id={c['id']:c for c in self.cues}
        self.assertIs(br.borrowed_voice(b,self.voices,by_id),self.voices['line-a'])
        b['voice_source']['bank_ident']='different'
        self.assertIsNone(br.borrowed_voice(b,self.voices,by_id))

    def test_conflicting_or_unknown_identity_is_never_pooled(self):
        for lang in ('en','eng','und',''):
            self.cues[0]['language']=lang
            self.assertFalse(self.match()[0])
        self.cues[0]['language']='es'
        self.assertFalse(self.match({'b':None,'c':123})[0])
        self.assertFalse(self.match(reviewed={'a'})[0])
        self.cues[1]['voice_source']['line_reason']='merged_label'
        self.cues[2]['local_speaker']='B'
        self.assertFalse(self.match()[0])

    def test_no_reference_chains_or_mixed_turns(self):
        self.assertFalse(self.match(score=.53)[0])
        self.assertFalse(self.match(score=None)[0])
        existing={'x':dict(donor=self.cues[1])}
        self.assertEqual(set(self.match(existing=existing)[0]),{'c'})
        self.turns.append(dict(start=2.,end=2.2,speaker='B'))
        self.assertFalse(self.match()[0])

    def test_nearby_dialogue_is_context_only(self):
        rows=[dict(id=c['id'],language='es',text=t) for c,t in zip(self.cues,['Es tu madre.', '¿Ella?', 'Ven.'])]
        rows[-1]['language']='it'
        units.add_dialogue_context(rows,self.cues)
        self.assertEqual(rows[1],dict(id='b',language='es',text='¿Ella?',before='Es tu madre.'))
        self.assertNotIn('before',rows[2])
        self.assertEqual(rows[0]['after'],'¿Ella?')

    def test_dialogue_with_music_preserves_real_song(self):
        for text in ('Hola, buenas tardes a todos.', 'Здравствуйте, очень приятно вас видеть.', '我现在正在家里面做晚饭'):
            features=dict(pitch_range_semitones=10.,longest_held_note_s=.18,voiced_fraction=.33)
            def classify(speech):
                return nonverbal_audio_reason(features,dict(Speech=speech,Choir=.198,Music=.29),text=text,duration=3.3)
            self.assertIsNone(classify(.484))
            self.assertEqual(classify(.19),'singing_label')
            features['longest_held_note_s']=1.5
            self.assertTrue(classify(.52))

    def test_no_concise_drop_of_question_name_or_second_thought(self):
        self.assertFalse(ap.keeps_the_line('Le dije a Marta.', 'I spoke to Marta.', 'I spoke.'))
        self.assertFalse(ap.keeps_the_line('Corre. Vete.', 'Run. Get out of here.', 'Run!'))
        self.assertFalse(ap.keeps_the_line('¿Vienes?', 'Are you coming?', 'Come.'))
        self.assertTrue(ap.keeps_the_line('¿Vienes?', 'Are you coming?', 'Coming?'))
        from unittest.mock import patch
        with patch.object(ap.russian,'problem',side_effect=AssertionError):
            self.assertTrue(ap.keeps_the_line('¿Vienes?', 'Are you coming?', 'Coming?', 'es'))

    def test_retry_only_skipped_for_perfect_readback_at_impossible_word_rate(self):
        text='These are the final words'
        for readback,requests in [(text,0),('These are the final',1)]:
            receipt=dict(seconds=1.3,requested_text=text)
            render=Mock(return_value=('new',receipt))
            ap.choose_take('first',receipt,1.4,render=render,fit=lambda *a:a,check=lambda p,r:dict(
                readback=readback,error=0.,critical=False),seeds=(7,),shorten_first=True)
            self.assertEqual(render.call_count,requests)

    def test_pitch_breaks_ties_only_between_clear_retries(self):
        text='The bread has gone stale'
        def call(error,hz):
            first=dict(seconds=1.,requested_text=text)
            second=dict(seconds=1.2,requested_text=text)
            return ap.choose_take('first',first,1.9,render=lambda seed:('next',second),
                fit=lambda *a:a,seeds=(7,),line_span=1.,shorten_first=True,
                check=lambda p,r:dict(readback=text,error=0. if p=='first' else error,critical=False),
                pitch_distance=lambda p:5. if p=='first' else hz)[0]
        self.assertEqual(call(0.,1.),'next')
        self.assertEqual(call(.2,1.),'first')
        self.assertEqual(call(0.,4.7),'first')
        self.assertEqual(call(0.,None),'first')

    def test_hymt_separates_short_replies_with_different_context(self):
        from relay import language
        import threading
        backend=object.__new__(language.Qwen3Translator)
        backend.hymt=True
        backend._lock=threading.Lock()
        backend.load=Mock()
        backend.tokenizer=lambda s,**kw:dict(input_ids=list(s))
        backend.max_input=1000
        backend.batch=4
        backend._run=Mock(side_effect=lambda batch:[('reply','test') for _ in batch])
        backend.translate_batch([('Sí','es',None,None,'','¿Vienes?',''),
                                 ('Sí','es',None,None,'','¿Ahora?',''),
                                 ('Already English','en',None,None,'','Other words','')])
        batch=backend._run.call_args.args[0]
        self.assertEqual(len(batch),2)
        self.assertEqual({r[5] for r in batch},{'¿Vienes?','¿Ahora?'})
        self.assertTrue(all(r[0]=='Sí' for r in batch))
    def test_pitch_rejects_octave_confusion_and_none_transcript(self):
        receive=dict(seconds=1., requested_text=None)
        render=Mock(return_value=('next',dict(seconds=1.0)))
        ap.choose_take('first',receive,2.,render=render,fit=lambda *args:args,shorten_first=True,
                       seeds=(7,),check=lambda *a:dict(critical=False,error=.4,readback='word'))
        self.assertEqual(render.call_count,1)
        text='The bread has gone stale'
        first=dict(seconds=1.,requested_text=text)
        second=dict(seconds=1.2,requested_text=text)
        path,_=ap.choose_take('first',first,1.9,render=lambda seed:('next',second),
            fit=lambda *a:a,seeds=(7,),line_span=1.,shorten_first=True,
            check=lambda p,r:dict(readback=text,error=0.,critical=False),
            pitch_distance=lambda p:12. if p=='first' else 1.)
        self.assertEqual(path,'first')

    def test_extended_span_must_not_mix_turns(self):
        c=cue('a',2.,2.92)
        turns=[dict(start=1.6,end=2.7,speaker='A')]
        self.assertIsNone(ap.clip_speech_span_to_turn(c,turns+[dict(start=2.75,end=3.,speaker='B')]))
        self.assertIsNone(ap.clip_speech_span_to_turn(c,turns,tolerance=.15))
        ap.clip_speech_span_to_turn(c,turns)
        self.assertEqual(c['speech_end'],2.7)
        self.assertEqual(c['end'],2.92)

    def test_clean_second_turn_after_overlapping_lead_in(self):
        c=dict(cue('a',1.,4.5),text='Hola.')
        turns=[dict(start=.6,end=1.03,speaker='B'),dict(start=.9,end=1.6,speaker='A'),
               dict(start=2.2,end=4.2,speaker='A')]
        def plan():
            return ap.line_reference_plan(c,turns,origin=0,end=5,rate=16000,limit=5)
        self.assertEqual(plan()['source_interval'],[2.2,4.2])
        self.assertEqual(plan()['reference_text'],'')
        turns[2]['start']=1.75
        self.assertEqual(plan()['source_interval'],[1.03,4.5])

    def test_retry_respects_committed_gap(self):
        from unittest.mock import patch
        lines=[cue('a',0,1),cue('b',1,2)]
        def place(rows,durations,*,origin,end,protected):
            if len(rows)==2:return [dict(start=0,end=1),dict(start=1.04,end=2.025)],[]
            return [dict(start=origin,end=origin+durations[0])],[]
        with patch.object(units,'silence_slack',side_effect=lambda c,**kw:dict(allowed_end=c['end'])):
            for canonical in ([],[dict(id='a',start=0,end=1)]):
                schedule=ap.schedule_with_silence_slack(place,report={},all_cues=lines,analysis_origin=0,
                    analysis_end=3,window_limit=3,canonical=canonical)
                out,issues=schedule(lines,[1,.985],origin=0,end=3,protected=[])
                self.assertEqual(bool(issues),bool(canonical))
                if not canonical:self.assertAlmostEqual(out[1]['start'],1.005)

    def test_short_unavailable_reference_can_only_receive(self):
        self.voices.pop('line-b')
        self.cues[1].pop('line_reference')
        self.assertIn('b',self.match(refused={'b':'reference_too_short'})[0])
        self.assertNotIn('b',self.match(refused={'b':'reference_overlapping_dialogue'})[0])

    def test_misaligned_rows_and_long_open_clause(self):
        rows=[dict(id='b',language='de',text='morgen.'),
              dict(id='x',language='de',text='Other.'),
              dict(id='a',language='de',text='Ich habe lange auf die Antwort gewartet und ich komme')]
        units.add_dialogue_context(rows,self.cues)
        self.assertEqual(rows[-1]['after'],'morgen.')
        self.assertNotIn('before',rows[1])

    def test_delayed_word_onset_recovers_continuous_speech_only(self):
        line=dict(cue('a',5.32,6.32),basis='audio')
        turn=dict(start=5.,end=6.5,speaker='A')
        def fix(c,turns,voice):
            units.recover_early_onsets([c],turns,0,30,lambda a,b:voice)
            return c['start']
        self.assertEqual(fix(dict(line),[turn],[(5.,5.1),(5.31,5.45)]),5.32)
        self.assertEqual(fix(dict(line),[turn,dict(start=4.,end=4.99,speaker='B')],[(5.,5.45)]),5.32)
        for override in (dict(unclear=True),dict(language='en'),dict(caption_index=0),dict(turn_overlap=True)):
            self.assertEqual(fix(dict(line,**override),[turn],[(5.,5.45)]),5.32)
        self.assertEqual(fix(line,[turn],[(5.02,5.45)]),5.02)
        self.assertEqual(line['words'][0]['start'],5.32)
        self.assertEqual(line['original_word_onset'],5.32)
        from relay.short_utterance_policy import _source_bounds
        self.assertIn(('speech',(5.02,6.32)),_source_bounds(line))
