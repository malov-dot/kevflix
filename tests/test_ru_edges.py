import unittest
from unittest.mock import Mock
from relay import russian
from relay.actor_pipeline import choose_take


def row(text, times):
    words = [dict(text=' '+s, start=a, end=b, probability=.96)
             for s,(a,b) in zip(text.split(),times)]
    return dict(text=text,start=words[0]['start'],end=words[-1]['end'],words=words)


class EdgeTests(unittest.TestCase):
    def test_same_onset_across_chunk_cut(self):
        short=row('А где выход?',[(0,.42),(.42,.8),(.8,1.2)])
        for cut in (3,33):
            source=row('да а где выход',[(cut-.5,cut-.02),(cut-.02,cut+.42),
                                         (cut+.42,cut+.8),(cut+.8,cut+1.2)])
            heard=Mock(return_value=[short])
            changed,checks=russian.edge_question([source],cut,cut+3,heard)
            self.assertEqual(len(checks),1)
            self.assertEqual(changed[0]['words'][1]['start'],cut)
            self.assertEqual(source['words'][1]['start'],cut-.02)
            groups=russian.boundaries([dict(key=('actor',None,False),words=changed[0]['words'])])
            self.assertEqual([g['start'] for g in groups],[cut-.5,cut])
            self.assertEqual(groups[1]['words'][-1]['text'],' выход?')
            heard.assert_called_once_with(cut,cut+3.)

    def test_never_move_an_established_sentence_or_unconfirmed_boundary(self):
        original=[row('А где выход',[(2.98,3.42),(3.42,3.8),(3.8,4.2)])]
        for other in ['А где выход','А где билет?']:
            read=Mock(return_value=[row(other,[(0,.42),(.42,.8),(.8,1.2)])])
            self.assertEqual(russian.edge_question(original,3,6,read),(original,[]))
        original[0]['words'][0]['start']=2.4
        read=Mock()
        self.assertEqual(russian.edge_question(original,3,6,read),(original,[]))
        read.assert_not_called()

    def test_turns_require_supported_words_and_amounts(self):
        turns=[dict(start=a,end=b,speaker=s) for a,b,s in
               [(0,1,'a'),(2,4,'b'),(5,7,'a'),(8,10,'b')]]
        src=[row('у меня было 15 рублей',[(2,2.2),(2.2,2.5),(2.5,3),(3,3.4),(3.4,4)])]
        def reread(amount):
            return [row('У меня было '+amount+' рублей.',[(.25,.45),(.45,.75),(.75,1.25),(1.25,1.65),(1.65,2.25)])]
        for value in ('15','50'):
            new,audit=russian.restore_turns(src,turns,0,0,10,lambda *args:reread(value))
            self.assertEqual(audit[0]['taken'],value=='15')
            self.assertIn('15',new[0]['text'])
        self.assertEqual(russian.restore_turns(src,turns[:3],0,0,10,None),(src,[]))

    def test_take_ties_use_original_timing_without_extra_synthesis(self):
        def pick(first_error,second_error,span):
            render=Mock(return_value=('second',dict(seconds=1.9)))
            path,_=choose_take('first',dict(seconds=1.),2.2,render=render,
                               fit=lambda *args:args,seeds=(7,),line_span=span,
                               check=lambda p,r:dict(error=first_error if p=='first' else second_error))
            return path,render.call_count
        self.assertEqual(pick(.26,.26,2.),('second',1))
        self.assertEqual(pick(.26,.26,None),('first',1))
        self.assertEqual(pick(.26,.32,2.),('first',1))
        self.assertEqual(pick(0,0,2.),('first',0))

    def test_workplace_needs_a_recent_occupation_question(self):
        rows=[dict(id=i,language='ru',text=text) for i,text in enumerate([
            'Я на заводе.', 'Вы из какой сферы?', 'Из банковской.', 'Я на заводе.', 'Я на заводе.'])]
        cues=[dict(r,start=t,end=t+1) for r,t in zip(rows,[0,2,4,6,35])]
        russian.add_context(rows,cues)
        self.assertNotIn('context',rows[0])
        self.assertEqual(rows[2]['context'],russian.WORK)
        self.assertIn('банковской сферы',russian.prompt(rows[2]['text'],rows[2]['context']))
        self.assertIn('Я работаю на заводе.',russian.prompt(rows[3]['text'],rows[3]['context']))
        self.assertNotIn('context',rows[4])
        self.assertNotIn('работаю',russian.prompt(rows[0]['text']))

    def test_exchange_protects_negation_and_numbers(self):
        text='Да я думаю на основные расходы хватило бы 150 тысяч а потом можно будет уже решать что делать дальше.'
        times=[(1+i*.4,1.35+i*.4) for i,_ in enumerate(text.split())]
        rows=[row(text,times),row('Потом.',[(9.5,10.)])]
        turns=[dict(start=1.6+i*1.6,end=2.8+i*1.6,speaker=str(i%2)) for i in range(4)]
        for target in ['150','250','не']:
            def read(a,b,spoken):
                punct=text.replace('думаю','думаю.').replace('тысяч','тысяч.').replace('150',target)
                return [row(punct,[(s-a,t-a) for s,t in times])]
            checks=[dict(stop=1.)]
            out=russian._exchange_after_turns(rows,turns,0,12,read,checks)
            self.assertEqual(len(checks),2 if target=='150' else 1)
            self.assertIn('150',out[0]['text'])
            self.assertEqual(out[-1],rows[-1])
