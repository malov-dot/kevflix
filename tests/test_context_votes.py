import unittest

from relay.actor_pipeline import confirmed_russian_batch
from relay.language import russian_context_votes
from relay.movie_pipeline.analysis_service import LanguageClient


class RussianContext(unittest.TestCase):
    def test_requires_actual_detection_and_consistent_script(self):
        ru = dict(language='ru',probability=.99)
        lines = [dict(text='Ты идёшь?'),dict(text='Ну да!'),dict(text='Сейчас приду.')]
        self.assertTrue(confirmed_russian_batch(ru,lines))
        self.assertTrue(confirmed_russian_batch(dict(ru,basis='film-lock',detected=ru),lines))
        for item in (dict(ru,basis='declared'),dict(ru,basis='film-lock'),
                     dict(ru,basis='film-lock',detected=dict(language='en')),
                     dict(ru,probability=.8),dict(ru,language='uk')):
            self.assertFalse(confirmed_russian_batch(item,lines))
        self.assertFalse(confirmed_russian_batch(ru,lines+[dict(text='OK да')]))

    def test_only_weak_isolated_disagreement_avoids_escalation(self):
        ru = dict(language='ru',probability=.99)
        weak = dict(language='en',probability=.31)
        sure = {0:ru,3:ru}
        found = {**sure,1:dict(language='ru',probability=.49),2:weak}
        spans = [(0,2),(3,4),(4,5),(6,8)]
        self.assertEqual(russian_context_votes(spans,found,sure),found)
        for change in ({2:dict(weak,probability=.85)},{1:weak}):
            self.assertNotIn(2,russian_context_votes(spans,{**found,**change},sure))
        for end,next_start in ((5.5,6),(5,8)):
            delayed = spans[:2]+[(4,end),(next_start,next_start+1)]
            self.assertNotIn(2,russian_context_votes(delayed,found,sure))

    def test_client_never_sets_fast_context_by_default(self):
        client=LanguageClient.__new__(LanguageClient)
        client._call=lambda op,args:[args.get('confirmed_ru')]
        self.assertEqual(client.language_id('speech.wav',[[0,1]]),[None])
        self.assertEqual(client.language_id('speech.wav',[[0,1]],confirmed_ru=True),[True])
