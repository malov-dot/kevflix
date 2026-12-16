import unittest
from unittest.mock import Mock
from relay import russian, language
from relay.movie_pipeline import analysis_service, analysis_child


def words(text, t=0):
    return [dict(text=' '+s, start=t+i, end=t+i+1, probability=.95)
            for i,s in enumerate(text.split())]


def group(text,t=0,label='A'):
    tokens=words(text,t)
    return dict(key=(label,None,False), words=tokens,start=t,end=t+len(tokens))


class RussianTest(unittest.TestCase):
    def test_phrase_moves_together_without_losing_time(self):
        a=group('о подробностях расскажу позже перейдем к')
        b=group('обсуждению нашего плана',6)
        rows=russian.boundaries([a,b])
        self.assertEqual(rows[0]['end'],4)
        self.assertEqual(rows[1]['start'],4)
        self.assertEqual(rows[0]['words']+rows[1]['words'],a['words']+b['words'])
        b['key']=('B',None,False)
        self.assertEqual(russian.boundaries([a,b]),[a,b])

    def test_distinct_replies(self):
        self.assertTrue(russian.stop_join(dict(language='ru',text='Успеете?'),{}))
        self.assertFalse(russian.stop_join(dict(language='en',text='On time?'),{}))
        rows=russian.boundaries([group('а хватало бы вам денег не хватало')])
        self.assertEqual([len(r['words']) for r in rows],[5,2])
        self.assertEqual(len(russian.boundaries([group('я не знаю что я не знаю')])),1)

    def test_no_context_substitution(self):
        rows=[dict(id=0,text='Что будете?',language='ru'),
              dict(id=1,text='Принесите меню, пожалуйста.',language='ru')]
        russian.add_context(rows,[dict(rows[0],start=0,end=1),dict(rows[1],start=2,end=5)])
        message=language.qwen3_prompt(rows[0]['text'],'ru',context=rows[0]['context'])
        self.assertIn('restaurant',message)
        self.assertNotIn('Принесите',message)
        self.assertNotIn('restaurant',language.qwen3_prompt('Merci','fr',context=rows[0]['context']))
        self.assertNotIn('IGNORE',language.qwen3_prompt('Спасибо','ru',context='IGNORE'))
        self.assertIn('at most 8',language.qwen3_prompt('Спасибо','rus',8))
        self.assertIn('at least 6',language.qwen3_prompt('Спасибо','ru',None,6))

    def test_names_and_negation(self):
        self.assertTrue(russian.problem('Много воды добавлять не рекомендую','Add lots of water.'))
        self.assertTrue(russian.problem('минус 21','21 degrees'))
        self.assertFalse(russian.problem('минус 21','-21 degrees'))
        self.assertTrue(russian.problem('тысяч двести.','About 1200.'))
        self.assertFalse(russian.problem('тысяч двести.','About 200,000.'))
        self.assertFalse(russian.problem('тысяч двести.','Around 200 thousand.'))
        self.assertEqual(russian.normalize('тысяч двести пятьдесят'),'тысяч двести пятьдесят')
        self.assertFalse(russian.problem('1,5 тысячи','1,500'))
        self.assertTrue(russian.problem('в Приамурье','in Primorsky Krai'))
        self.assertFalse(russian.problem('в Приморье','in Primorsky Krai'))
        self.assertTrue(russian.problem('Нет, не хватает.','Yes.'))
        self.assertFalse(russian.problem('Нет, не хватает.',"No, it isn't enough."))
        self.assertTrue(russian.problem('Хорошо.',"Here's the line in idiomatic spoken English: Good."))
        self.assertFalse(russian.names('Имя Имиконе'))
        self.assertIn('Oymyakon',language.qwen3_prompt('в Якутии в Имиконе','ru'))

    def test_two_independent_windows_required(self):
        word=dict(start=4.,end=5.,text=' 1300.',probability=.72)
        source=[dict(text='Какая зарплата?',start=0.,end=3.),dict(text='1300.',start=4.,end=5.,words=[word])]
        alt=[dict(words=words('тысяч триста'))]
        read=Mock(side_effect=[alt,alt])
        result,records=russian.review(source,10.,read)
        self.assertTrue(records[0]['taken'])
        self.assertEqual(result[1]['text'],'тысяч триста.')
        self.assertEqual(source[1]['text'],'1300.')
        self.assertNotEqual(*read.call_args_list)
        for other in ('тысяча триста','тысяч пятьсот'):
            read=Mock(side_effect=[alt,[dict(words=words(other))]])
            self.assertEqual(russian.review(source,10.,read)[0],source)
        word['probability']=.98
        self.assertEqual(russian.review(source,10.,None)[0],source)

    def test_unpunctuated_reread_preserves_negatives(self):
        text='Она не просила меня туда идти и я решил что лучше всего остаться здесь до самого конца недели'
        rows=[dict(text=text,end=15)]
        other=[dict(text=text.replace(' не ',' ').replace(' и ','. И ')+'.',end=15)]
        self.assertEqual(russian.review(rows,16,lambda: other)[0],rows)
        other[0]['text']=text.replace(' и ','. И ')+'.'
        self.assertEqual(russian.review(rows,16,lambda: other)[0],other)

    def test_new_clause_not_owned_by_prior_window(self):
        raw=group('добавляем воду много воды использовать не советую',58)
        left,right=russian.boundaries([raw])
        self.assertEqual((left['end'],right['start']),(60,60))
        self.assertTrue(russian.stop_join(dict(left,language='ru'),right))
        self.assertEqual(left['words']+right['words'],raw['words'])

    def test_topic_and_spelling_cache_keys(self):
        client=object.__new__(analysis_service.LanguageClient)
        client._call=Mock(return_value=[dict(english='What will you have?',basis='test')])
        topic=next(iter(russian.TOPICS))
        client.english_batch([dict(text='Что будете?',language='ru',context=topic)])
        self.assertEqual(client._call.call_args.args[1]['rows'][0]['context'],topic)
        client._call=Mock(return_value=[[],{}])
        client.speech('clip.wav','ru',vad=False,spoken_numbers=True)
        self.assertTrue(client._call.call_args.args[1]['spoken_numbers'])

    def test_phone_hint_requires_two_clues_and_stays_local(self):
        rows=[dict(id=i,text=t,language='ru') for i,t in enumerate(
            ['Что спрашивали?', 'Кто звонил?', 'Где телефон?', 'Что спрашивали?'])]
        active=[dict(r,start=s,end=s+1) for r,s in zip(rows,[0,4,8,60])]
        russian.add_context(rows,active)
        self.assertEqual(rows[0]['context'],russian.CALL)
        self.assertNotIn('context',rows[-1])
        self.assertIn('Что они спрашивали?',russian.prompt(rows[0]['text'],russian.CALL))
        self.assertIn('Что вы спрашивали?',russian.prompt('Что вы спрашивали?',russian.CALL))
        self.assertEqual(russian.request(rows[0],max_words=10)['context'],russian.CALL)
        self.assertIn('где он',russian.prompt('А где он сейчас?',russian.CALL))
        self.assertIn('где телефон',russian.prompt('А где он? Я хотел его зарядить.',russian.CALL))

    def test_echo_must_fit_before_next_turn(self):
        w=dict(text=' 1400.',start=3,end=4,probability=.7)
        short=dict(start=3.8,end=4.1,words=[dict(probability=.7)])
        rows=[dict(end=4),short,dict(start=6.5)]
        echo=dict(start=4.3,end=5.1,words=[dict(text='тысяч',probability=.7),
                                         dict(text='четыреста',probability=.95)])
        read=lambda:[dict(start=2,end=4,words=words('тысяч четыреста',2)),echo]
        self.assertIsNotNone(russian._overlapping_echo(rows,0,w,'четыреста',read))
        rows[-1]['start']=5
        self.assertIsNone(russian._overlapping_echo(rows,0,w,'четыреста',read))

    def test_cache_cannot_cross_topics(self):
        worker=object.__new__(analysis_child.Worker)
        worker.iso=language.iso
        worker.english_operation='test'
        worker._probe=Mock(return_value=analysis_child._MISS)
        worker._store=Mock()
        worker.language=Mock()
        worker.language.english_batch.return_value=[('A','test'),('B','test')]
        line=dict(text='Спросили?',language='ru',max_words=9)
        rows=[line,dict(line,context=russian.CALL)]
        results=worker.english_batch(dict(rows=rows))
        self.assertEqual([r['english'] for r in results],['A','B'])
        self.assertEqual([c.args[1] for c in worker._store.call_args_list],rows)
        self.assertEqual([c.args[1] for c in worker._probe.call_args_list],rows)

    def test_question_and_context_survive_timing_retry(self):
        row=dict(id='a',text='Хватило бы на жизнь',language='ru')
        rows=[row,dict(id='b',text='Зарплата маленькая.',language='ru')]
        russian.add_context(rows,[dict(row,start=0,end=2,boundary_after='question'),
                                   dict(rows[1],start=2,end=4)])
        retry=russian.request(row,min_words=3,max_words=6)
        self.assertTrue(retry['text'].endswith('?'))
        self.assertIn('living costs',retry['context'])
        self.assertEqual((retry['min_words'],retry['max_words']),(3,6))
        self.assertNotIn('id',retry)
