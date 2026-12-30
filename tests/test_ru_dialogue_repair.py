import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from relay import actor_pipeline as ap, beta_dialogue_ownership as ownership, russian, russian_corrections as rc
from relay.nonverbal import nonverbal_audio_reason, translation_artifact_reason


class DialogueRepair(unittest.TestCase):
    def test_prepared_boundary_survives_different_words_and_punctuation(self):
        def cue(text):
            words = [dict(start=26+i,end=27+i,text=' '+t) for i,t in enumerate(text.split())]
            return dict(id='a',language='es',basis='audio',start=26,end=words[-1]['end'],words=words,text=text)
        first = cue('Hoy llegaron a la estación, pero aún')
        parts = rc.split_exchanges([first], [], [], 0, window=(0,30,33),revision=2)
        self.assertEqual(parts[0]['end'],31)
        scope = dict(source_fingerprint='file',audio_index=1,engine_fingerprint='model')
        with TemporaryDirectory() as root:
            folder = Path(root)/'chunk-000001'
            earlier = Path(root)/'chunk-000000'
            earlier.mkdir()
            plan = dict(protection_scope=scope, engine_fingerprint='model', all_cues=parts,
                        report=dict(render_end=30,end=33))
            (earlier/'actor-prepared-plan.json').write_text(json.dumps(plan), encoding='utf8')
            cuts = rc.previous_cuts(folder,scope,2,30)
            self.assertEqual(len(cuts),1)
            for wrong in (dict(scope,audio_index=2),dict(scope,engine_fingerprint='other'),
                          dict(scope,source_fingerprint='elsewhere')):
                self.assertEqual(rc.previous_cuts(folder,wrong,2,30),[])
            self.assertEqual(rc.previous_cuts(folder,scope,3,30),[])
            self.assertEqual(rc.previous_cuts(folder,scope,2,60),[])
            whole = cue('Hoy llegaron a la estación pero aún.')
            plan['all_cues'] = rc.split_exchanges([whole], [], [], 0, window=(0,30,33),revision=2)
            (earlier/'actor-prepared-plan.json').write_text(json.dumps(plan), encoding='utf8')
            unsplit = rc.previous_cuts(folder,scope,2,30)
            self.assertEqual(unsplit[0]['source_end'],33)
            changed = cue('Hoy llegaron a la estación, pero aún no bajaron.')
            _, rest = rc.split_exchanges([changed], [], [], 30, window=(27,60,63), prepared=unsplit)
            self.assertEqual((rest['start'],rest['text']),(33,'no bajaron.'))
        later = cue('Hoy volvieron a la estación pero, aún no bajaron.')
        def split(source,*canonical):
            return rc.split_exchanges([source], [], canonical, 30, window=(27,60,63),prepared=cuts)
        head, tail = split(later)
        self.assertEqual((tail['start'],tail['text'],tail['split_reason']),
                         (31,'pero, aún no bajaron.','prepared_prefix'))
        self.assertEqual(head['words']+tail['words'],later['words'])
        # Recropping the same phrase changes timings even when the spoken
        # prefix is identical. Shift both sides of the cut by 200 ms.
        drift = cue('Hoy llegaron a la estación pero aún no bajaron.')
        drift['words'][4]['end'] += .2
        drift['words'][5]['start'] += .2
        committed = dict(source_start=26,source_end=31,end=30.9,source_text=first['text'].split(',')[0])
        for previous in ((), (committed,)):
            head, tail = split(drift,*previous)
            self.assertEqual(tail['text'],'pero aún no bajaron.')
            self.assertEqual(head['words']+tail['words'],drift['words'])
            owned = ownership.plan([head,tail], [], [], render_start=30, render_end=60,
                                   source_identity={}, caption_text=str)
            self.assertEqual(owned['owned_cue_ids'],[tail['id']])
        # A committed take ending at a different word supersedes the plan.
        actual = dict(source_start=26,source_end=32,end=31.9,source_text='Hoy volvieron a la estación pero')
        head, tail = split(later,actual)
        self.assertEqual((tail['start'],tail['text'],tail['split_reason']),
                         (32,'aún no bajaron.','committed_prefix'))
        self.assertEqual(split(later,dict(actual,end=32.1)),[later])
        self.assertEqual(split(later,actual,actual),[later])
        for blocked in (dict(later,turn_overlap=True),dict(later,overlap_intervals=[[30.8,31.2]]),
                        cue('Otras personas esperan la salida pero, aún no bajaron.')):
            self.assertEqual(split(blocked),[blocked])

    def test_cut_off_clause_is_owned_once_even_when_both_windows_prepare_ahead(self):
        def cue(text, times):
            words = [dict(start=a, end=b, text=' '+t) for a,b,t in zip(times,times[1:],text.split())]
            return dict(id='a', language='ru', speaker='A', basis='audio', text=text, words=words,
                        start=words[0]['start'], end=words[-1]['end'])

        # The first reading ends at the analysis cut. The next hears a
        # preposition inside the prefix and the missing end of the sentence.
        first = cue('Мы шли долго и наконец пришли город, потому что не',
                    [28,28.4,28.8,29.2,29.6,30,30.4,31,31.5,32,33])
        second = cue('Мы шли долго и наконец пришли в город, потому что не устали.',
                     [28,28.4,28.8,29.2,29.6,30,30.4,30.5,31,31.5,32,33,34])
        head, deferred = rc.split_exchanges([first], [], [], 0, window=(0,30,33))
        self.assertEqual((head['text'],head['end']), ('Мы шли долго и наконец пришли город,',31))
        self.assertEqual(head['words'] + deferred['words'], first['words'])
        def owned(parts, start):
            return ownership.plan(parts, [], [], render_start=start, render_end=start+30,
                                  source_identity={}, caption_text=str)['owned_cue_ids']
        self.assertEqual(owned([head, deferred], 0), [head['id']])
        take = dict(start=28, end=30.95, source_start=28, source_end=31, source_text=head['text'])
        def split(c, *prior):
            return rc.split_exchanges([c], [], prior, 30, window=(27,60,63))
        for prior in ([], [take]):
            previous, tail = split(second, *prior)
            self.assertEqual((tail['start'],tail['end'],tail['text']), (31,34,'потому что не устали.'))
            self.assertEqual(previous['words'] + tail['words'], second['words'])
            self.assertEqual(tail['speaker'], 'A')
            self.assertEqual(owned([previous, tail], 30), [tail['id']])
        for invalid in (dict(take, end=31.2),dict(take, source_text=head['text'].replace('долго','быстро'))):
            self.assertEqual(split(second, invalid), [second])
        self.assertEqual(split(second,take,take), [second])
        for c in (dict(second,unclear=True), dict(second,caption_index=1), dict(second,singing=True),
                  dict(second,turn_overlap=True), dict(second,overlap_intervals=[[30.9,31.1]])):
            self.assertEqual(split(c), [c])
        self.assertEqual(rc.split_exchanges([first], [], [], 0, window=(0,30,35)), [first])
        complete = dict(first, text=first['text']+'.', words=first['words'][:-1]+[dict(first['words'][-1],text=' не.')])
        self.assertEqual(rc.split_exchanges([complete], [], [], 0, window=(0,30,33)), [complete])

    def test_cut_does_not_leave_a_preposition_or_duplicate_an_introduction(self):
        for phrase in ('Мы наконец вернулись домой, дочь его','Мы наконец вернулись домой на Арбат'):
            words = [dict(start=27+i,end=28+i,text=' '+t) for i,t in enumerate(phrase.split())]
            cue = dict(id='a',language='ru',basis='audio',start=27,end=33,words=words,text=phrase)
            head,post = rc.split_exchanges([cue], [], [], 0, window=(0,30,33))
            self.assertEqual((head['end'],post['start']), (31,31))
            self.assertEqual(post['text'], ' '.join(phrase.split()[-2:]))
            self.assertEqual(rc.split_exchanges([cue], [], [], 0), [cue])

    def test_window_clause_uses_detected_language_and_preserves_word_spacing(self):
        for code, phrase, joiner, final in (
                ('es-MX', 'Hoy llegamos a casa, pero todavía no', ' ', '.'),
                ('ar', 'وصلنا إلى البيت اليوم، لكن لم نأكل', ' ', '؟'),
                ('ja', '私 は 今日 帰った、 でも まだ 食べて', '', '。'),
                ('zh', '我 今天 回 到家， 但 还 没有', '', '。')):
            with self.subTest(code=code):
                tokens = phrase.split()
                words = [dict(start=27+i,end=28+i,text=t) for i,t in enumerate(tokens)]
                cue = dict(id='a',language=code,basis='audio',start=27,end=33,words=words[:-1],
                           text=joiner.join(tokens[:-1]))
                head, deferred = rc.split_exchanges([cue], [], [], 0, window=(0,30,33))
                self.assertEqual(head['text'],joiner.join(tokens[:4]))
                self.assertEqual(deferred['start'],31)
                complete = dict(cue, text=cue['text']+final,
                                words=words[:5]+[dict(words[5],text=tokens[5]+final)])
                self.assertEqual(rc.split_exchanges([complete], [], [], 0, window=(0,30,33)), [complete])
                later = dict(cue,end=34,words=words,text=joiner.join(tokens))
                take = dict(start=27,end=30.9,source_start=27,source_end=31,source_text=head['text'])
                for prior in ([],[take]):
                    left, tail = rc.split_exchanges([later], [], prior, 30, window=(27,60,63))
                    self.assertEqual(left['words']+tail['words'], words)
                    self.assertEqual(tail['text'], joiner.join(tokens[4:]))
                self.assertEqual(rc.split_exchanges([later], [], [take], 30), [later])
                for excluded in ('en','eng','en-US','und','unknown','',None):
                    original = dict(cue,language=excluded)
                    self.assertEqual(rc.split_exchanges([original], [], [], 0, window=(0,30,33)),[original])
                for protected in (dict(cue,unclear=True),dict(cue,overlapped=True),dict(cue,caption_index=2),
                                  dict(cue,singing=True),dict(cue,text='changed')):
                    self.assertEqual(rc.split_exchanges([protected], [], [], 0, window=(0,30,33)),[protected])

    def test_only_an_address_can_be_transliterated_in_full(self):
        self.assertIsNone(translation_artifact_reason('Marina Vladimirovna...', 'Марина Владимировна...'))
        self.assertIsNone(translation_artifact_reason('Nikolai Petrovich!', 'Николай Петрович!'))
        for english, source in [('Marina Vladimirovna zhdyot.', 'Марина Владимировна ждёт.'),
                                ('Nado vozvrashchatsya.', 'Надо возвращаться.'),
                                ('Marina Vladimirovna...', 'Марина владимировна...')]:
            self.assertEqual(translation_artifact_reason(english,source), 'transliteration_not_translation')

    def test_cross_window_tail_requires_the_same_spoken_prefix(self):
        words = [dict(start=i, end=i+1, text=t) for i,t in enumerate('Я хочу сказать тебе правду'.split())]
        for w in words:
            w['text'] = ' ' + w['text']
        cue = dict(id='a', start=0, end=5, words=words, language='ru', text='Я хочу сказать тебе правду',
                   speaker='A', basis='audio')
        take = dict(start=.1, end=2.8, source_start=0, source_end=3, source_text='Я хочу сказать.')
        def split(*prior):
            return rc.split_exchanges([cue], [], prior, 1)
        head, tail = split(take)
        self.assertEqual((tail['start'], tail['text'], tail['speaker']), (3, 'тебе правду', 'A'))
        self.assertEqual(head['words'] + tail['words'], words)
        self.assertEqual(split(take, take), [cue])
        self.assertEqual(split(dict(take, end=3.1)), [cue])
        self.assertEqual(split(dict(take, source_text='Я хочу узнать.')), [cue])
        self.assertEqual(split(dict(take, source_end=2)), [cue])
        for field in ('source_end','end'):
            partial = {k:v for k,v in take.items() if k!=field}
            self.assertEqual(split(partial), [cue])
            self.assertIsNone(rc._measured_break(cue,[partial],1))

    def test_reciprocal_courtship_phrase(self):
        self.assertEqual(russian.normalize('Мы любимся с вашей дочь.'), 'мы с вашей дочерью любим друг друга.')
        self.assertEqual(russian.normalize('Мы с вашей дочерью знакомы.'), 'Мы с вашей дочерью знакомы.')

    def test_legacy_actor_assignments_never_authorize_a_loan(self):
        from relay import borrowed_reference as refs
        a = dict(id='a', start=11, end=12, speaker='line-b', language='ru', reviewed_actor=3,
                 overlap_relaxed='no_second_transcribed_line', overlap_seconds=.7,
                 voice_source=dict(mode=refs.MODE, donor_cue_id='b', label_relation='reviewed-actor'))
        b = dict(id='b', start=13, end=15, speaker='line-b', language='ru', reviewed_actor=3, reviewed_sample=True)
        voices = {'line-b': {'line_reference': {'cue_id': 'b'}}}
        self.assertIsNone(refs.borrowed_voice(a, voices, {'b': b}))
        for donor in (dict(b, reviewed_actor=2), dict(b, reviewed_sample=False), dict(b, overlapped=True),
                      dict(b, language='uk'), dict(b, speaker='line-other')):
            self.assertIsNone(refs.borrowed_voice(a, voices, {'b': donor}))
        self.assertIsNone(refs.borrowed_voice(a, {}, {'b': b}))
        self.assertIsNone(refs.borrowed_voice(dict(a, unclear=True), voices, {'b': b}))

    def test_rapid_exchange_never_uses_uncommitted_space_across_a_wall(self):
        a = dict(id='a', language='ru', start=1., end=2.)
        b = dict(id='b', language='ru', start=2., end=3.)
        def allowed(stop=2.1, start=2.15, finish=2.9, following=b, **kwargs):
            params = dict(all_cues=[a,b], protected=[], canonical=[], limit=4.)
            return ap.exchange_tail(a, following, dict(end=stop), dict(start=start, end=finish),
                                    dict(onset_source='other_cue'), **{**params, **kwargs})
        self.assertTrue(allowed())
        self.assertFalse(allowed(stop=2.19, start=2.2))
        self.assertFalse(allowed(finish=3.01))
        self.assertFalse(allowed(start=2.09))
        self.assertFalse(allowed(following=dict(b, start=2.03)))
        self.assertFalse(allowed(following=dict(b, language='en')))
        a['language']='fr'
        self.assertFalse(allowed())
        self.assertTrue(allowed(following=dict(b, language='fr')))
        a['language']='ru'
        self.assertFalse(allowed(protected=[(2., 2.05)]))
        self.assertFalse(allowed(limit=2.05))
        self.assertFalse(allowed(canonical=[dict(id='b', start=2.2, end=2.9)]))
        self.assertFalse(allowed(all_cues=[a,b,dict(id='c',start=2.02,end=2.03)]))

    def test_missing_raw_turn_needs_nearby_matching_label_pitch_and_embedding(self):
        import numpy as np
        rate = 16000
        a = dict(id='a', start=0, end=.6, probability=.98, local_speaker='A', words=[dict(start=0, end=.6)])
        b = dict(id='b', start=1, end=2.8, local_speaker='A', speaker='line-b', words=[dict(start=1, end=2.8)],
                 line_reference=dict(source_interval=[1, 2.8]))
        turns = [dict(start=1, end=3, speaker='S')]
        def match(hz=180, other=b, vectors=None):
            audio = np.sin(np.arange(rate*3)*2*np.pi*180/rate)
            audio[:rate] = np.sin(np.arange(rate)*2*np.pi*hz/rate)
            embed = Mock(side_effect=vectors or [[1.,0.],[1.,0.]])
            return ap.recover_short_references([a,other], {'a':'reference_not_one_raw_speaker'}, {}, turns,
                                               {'line-b':{}}, np.column_stack([audio,audio]), 0, rate, embed)
        self.assertTrue(match()['a']['no_raw_turn'])
        self.assertFalse(match(270))
        self.assertFalse(match(other=dict(b, local_speaker='B')))
        self.assertFalse(match(vectors=[[1.,0.],[0.,1.]]))

    def test_intensifier_with_object_only(self):
        self.assertEqual(russian.normalize('Я смерть люблю книги.'), 'Я очень люблю книги.')
        self.assertEqual(russian.problem('Я смерть люблю книги.', 'I love death, books.'), 'literal_intensifier')
        for words in ('Я люблю смерть.', 'Я смерть люблю.', 'Свою смерть люблю.'):
            self.assertEqual(russian.normalize(words), words)

    def test_speech_over_choir(self):
        features = dict(pitch_range_semitones=9, longest_held_note_s=.18, voiced_fraction=.4)
        def reason(speech):
            return nonverbal_audio_reason(features, dict(Speech=speech, Choir=.22),
                                          text='Сегодня мы идём в магазин', duration=2)
        self.assertIsNone(reason(.68))
        self.assertEqual(reason(.15), 'singing_label')
        features['longest_held_note_s'] = 1.4
        self.assertTrue(reason(.70))

    def test_pitch_rescue_requires_real_speaker_agreement(self):
        import numpy as np
        rate = 16000
        def line(i, start, end):
            return dict(id=i, start=start, end=end, words=[dict(start=start, end=end)])
        short, donor = line('a',0,.5), line('b',1,2.8)
        samples = np.sin(np.arange(rate*3)*2*np.pi*180/rate)
        def retry(speaker='A', coverage=.5):
            turns = [dict(start=0, end=coverage, speaker=speaker), dict(start=1, end=3, speaker='A')]
            return ap.retry_pitch_donors([short,donor], {'a':'reference_too_short'}, {},
                                          lambda c:True, turns, samples, 0, rate)
        self.assertEqual(retry()['a']['donor'], 'b')
        self.assertFalse(retry('B'))
        self.assertFalse(retry(coverage=.1))
        donor['film_speaker'], short['film_speaker'] = 'actorB', 'actorA'
        self.assertFalse(retry())
        self.assertIsNone(ap._periodic_pitch(np.zeros(rate), rate))

    def test_plan_pace_before_voice(self):
        self.assertEqual(ap.overlong_translation("Where did you put my keys?", 1.2), (2,3))
        self.assertIsNone(ap.overlong_translation("Where are they?", 1.2))
