import unittest
from unittest.mock import Mock

from relay.actor_pipeline import live_dialogue_batch, original_dialogue_rows
from relay.dialogue_units import separate_turns
from relay.russian import restore_gaps
from relay.tv import youtube_dialogue_captions
from relay.movie_faults import MovieContentFallback, MovieCancelled


class LiveDialogue(unittest.TestCase):
    def setUp(self):
        self.words = [dict(text=' '+s, start=i*.6, end=(i+1)*.6, probability=.94)
                      for i,s in enumerate('Ты придёшь? Конечно приду. Тогда жду.'.split())]
        self.segment = dict(start=0.,end=3.6,text=''.join(w['text'] for w in self.words).strip(),
                            words=self.words)
        self.turns = [dict(start=10+i*1.2+.05,end=10+(i+1)*1.2-.05,speaker=k)
                      for i,k in enumerate('ABA')]

    def test_split_complete_responses_before_voice_assignment(self):
        parts = separate_turns([self.segment],self.turns,10)
        self.assertEqual([s['text'] for s in parts],['Ты придёшь?','Конечно приду.','Тогда жду.'])
        self.assertEqual([w for s in parts for w in s['words']],self.words)
        self.assertEqual(parts[1]['start'],self.words[2]['start'])

    def test_keep_the_first_syllable_after_a_finished_dub(self):
        from relay.kept_speech import reply_onsets
        previous = dict(end=2.)
        dub = dict(start=.1,end=1.7)
        def guard(*carried):
            return reply_onsets([(2.,2.8)],[(previous,dub)],carried,0)
        self.assertEqual(guard(),[(1.88,2.)])
        self.assertFalse(guard((1.8,1.94)))
        dub['end']=1.92
        self.assertFalse(guard())
        dub['end']=1.7
        previous['end']=1.75
        self.assertFalse(guard())

    def test_no_fragment_join_across_an_ambiguous_speaker_reply(self):
        from relay.dialogue_units import group_units
        lines = [dict(id=str(i),start=a,end=b,text=text,words=[dict(start=a,end=b,text=text)],
                      language='ru',speaker='shared',probability=.94)
                 for i,(a,b,text) in enumerate([(1.,3.2,'Да, вчера.'),(3.21,4.,'Уже?'),
                                                (4.01,4.75,'Конечно.'),(4.76,6.6,'Но ведь рано?')])]
        units,_ = group_units(lines,[],[dict(speaker='shared',start=.5,end=7.)],
            origin=0,end=10,render_start=0,render_end=9,merged_labels={'shared'},fragment_seconds=1.)
        self.assertEqual([u['text'] for u in units],[c['text'] for c in lines])

    def test_each_complete_sentence_gets_its_own_budget(self):
        from relay.russian import stop_join
        first = dict(language='ru',text='Уходить ещё рано!',start=0,end=1.4)
        second = dict(language='ru',text='Где твоя сумка?',start=1.6,end=3)
        self.assertTrue(stop_join(first,second))
        self.assertTrue(stop_join(dict(first,speaker='A'),dict(second,text='Зачем?',speaker='A',end=2)))
        self.assertFalse(stop_join(dict(first,text='Когда он придёт,'),second))

    def test_short_exchange_needs_both_pitch_and_pause_evidence(self):
        from relay.dialogue_units import _isolated_reply
        def line(a,b,text,pitch):
            return dict(start=a,end=b,text=text,words=[dict(start=a,end=b,text=text)],
                        language='ru',f0_median_hz=pitch)
        a,b = line(.1,.89,'И вы',148),line(1.9,2.6,'согласны?',252)
        turns = [dict(start=0,end=.65,speaker='A'),dict(start=1.55,end=4,speaker='A')]
        self.assertTrue(_isolated_reply(a,b,turns))
        self.assertFalse(_isolated_reply(a,dict(b,f0_median_hz=160),turns))
        self.assertFalse(_isolated_reply(a,b,[dict(turns[0],end=4)]))

    def test_short_question_never_receives_its_answer(self):
        from relay.russian import request
        row=dict(text='Зачем?',language='ru',before='Уходим.',after='Опаздываем.')
        question = request(row)
        self.assertNotIn('after',question)
        self.assertEqual(question['before'],row['before'])
        self.assertIn('after',request(dict(row,text='Я не знаю.')))

    def test_two_same_actor_fragments_form_a_single_turn(self):
        parts = separate_turns([self.segment], [dict(self.turns[0],end=10.58),
            dict(self.turns[0],start=10.63),*self.turns[1:]],10)
        self.assertEqual(len(parts),3)

    def test_recover_only_inside_confirmed_continuous_speech(self):
        def row(words):
            return dict(words=words, start=words[0]['start'],end=words[-1]['end'],
                        text=''.join(w['text'] for w in words).strip())
        rows = [row(self.words[:2]),row(self.words[-2:])]
        turn = dict(start=10.,end=13.6,speaker='A')
        full = Mock(return_value=[self.segment])
        found,checks = restore_gaps(rows,[turn],10,10,14,full)
        self.assertEqual(checks[0]['added'],2)
        self.assertEqual(found[1]['text'],'Конечно приду. Тогда жду.')
        self.assertEqual(rows[1]['text'],'Тогда жду.')
        self.assertEqual(restore_gaps(rows,[turn,dict(turn,speaker='B')],10,10,14,full),(rows,[]))
        self.assertEqual(restore_gaps(rows,[turn],10,11,14,full),(rows,[]))
        full.assert_called_once()
        split,checks = restore_gaps(rows,[dict(turn,end=12.4)],10,10,14,full)
        self.assertEqual([r['text'] for r in split],['Ты придёшь?','Конечно приду.','Тогда жду.'])
        self.assertIs(split[-1],rows[-1])
        for noisy in (dict(singing=True),dict(no_speech_probability=.8)):
            self.assertEqual(restore_gaps(rows,[turn],10,10,14,
                             Mock(return_value=[dict(self.segment,**noisy)]))[0],rows)
        for idx,key,value in [(0,'text','Другой'),(5,'text','Нет'),(2,'probability',.2)]:
            words = [dict(w) for w in self.words]
            words[idx][key] = value
            self.assertEqual(restore_gaps(rows,[turn],10,10,14,Mock(return_value=[row(words)]))[0],rows)

    def test_no_guessing_at_overlaps_songs_low_confidence_or_blips(self):
        for changes in (dict(singing=True),dict(unclear=True),dict(text='truncated')):
            src = dict(self.segment,**changes)
            self.assertEqual(separate_turns([src],self.turns,10),[src])
        for turn in (dict(self.turns[1],start=11),dict(self.turns[1],end=11.6)):
            self.assertEqual(separate_turns([self.segment],[self.turns[0],turn,self.turns[2]],10),[self.segment])
        self.words[2]['probability']=.4
        self.assertEqual(separate_turns([self.segment],self.turns,10),[self.segment])

    def test_one_batch_preserves_speaker_context_and_only_displays_refused_lines(self):
        cues=[dict(id=k,language='ru',start=i,end=i+.8,text=t,probability=.98)
              for i,(k,t) in enumerate(zip('abcd',['Кто там?','Это я.','Заходи.','Песня.']))]
        cues[-1]['singing']=True
        fallback={k:['actor_reference_unavailable'] for k in 'bd'}
        extra=original_dialogue_rows(cues,fallback)
        spoken=[dict(cues[0]),dict(cues[2])]
        report=dict(cues=cues,beta_original_fallback=fallback,published_cue_ids=['a','c'])
        model=Mock(return_value=[("Who's there?",'mt'),('Come in.','mt'),("It's me.",'mt')])
        result=live_dialogue_batch(spoken,extra,cues,model,report)
        model.assert_called_once()
        self.assertEqual(len(result),2)
        self.assertIn('Это я.',model.call_args.args[0][1]['before'])
        self.assertEqual(report['original_dialogue_english'],{'b':"It's me."})
        self.assertNotIn('english',cues[1])
        actual=youtube_dialogue_captions([dict(state='ready',payload=report)],1,gaps_only=True)
        self.assertEqual([c['text'] for c in actual],["It's me."])

    def test_window_with_no_admitted_voice_can_still_translate(self):
        cue=dict(id='a',language='ru',start=0,end=.85,text='Ты здесь?',probability=.97)
        report={}
        model=Mock(return_value=[('Are you here?','mt')])
        self.assertEqual(live_dialogue_batch([], [dict(cue)], [cue], model, report),[])
        self.assertEqual(report['original_dialogue_english'],{'a':'Are you here?'})

    def test_optional_caption_fault_does_not_lose_required_dialogue(self):
        spoken = dict(id='a',language='ru',start=0,end=.85,text='Ты здесь?',probability=.97)
        other = dict(spoken,id='b',start=1,end=2,text='Да.')
        for bad in (MovieContentFallback('unclear','optional'), []):
            report = {}
            model = Mock(side_effect=[bad, [('Are you here?', 'mt')]])
            result = live_dialogue_batch([spoken],[other],[spoken,other],model,report)
            self.assertEqual(result,[('Are you here?', 'mt')])
            self.assertIn('optional_caption_error',report)
            self.assertEqual(len(model.call_args.args[0]),1)
        with self.assertRaises(MovieCancelled):
            live_dialogue_batch([spoken],[other],[spoken,other],
                                Mock(side_effect=MovieCancelled('cancel','stop')), {})
