import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from relay import borrowed_reference as refs, language, russian, youtube_source as yt
from relay.movie_pipeline import analysis_child


class RussianReliabilityTest(unittest.TestCase):
    def test_split_hundred_needs_both_aligned_reads(self):
        def word(text, t, p=.99):
            return dict(text=' '+text, start=t, end=t+.2, probability=p)
        words=[word('600',1),word('предел',3.6),word('внутри',3.8,.38),
               word('100',4,.52),word('понятно',4.2)]
        original=[dict(text='600 предел внутри 100 понятно', start=1, end=4.4, words=words)]
        def read(a,b):
            return [dict(words=[word('предел',3.6-a),word('ну,',3.8-a),word('шестьсот',4-a),
                                word('понятно',4.2-a)])]
        rows,checks=russian.review(original,5,read)
        self.assertEqual(rows[0]['text'],'600 предел ну 600 понятно')
        self.assertTrue(checks[0]['taken'])
        self.assertEqual(rows[0]['words'][3]['start'],4)
        self.assertEqual(words[3]['text'],' 100')
        once=Mock(side_effect=[read(1.9,5),[]])
        self.assertEqual(russian.review(original,5,once)[0],original)
        self.assertEqual(russian.review(original,5,lambda a,b:read(a+1,b))[0],original)
        words[3]['probability']=.98
        self.assertEqual(russian.review(original,5,None)[0],original)

    def test_meaning_contrasts(self):
        for source, wrong, right in [
            ('Я не согласна.', 'I agree.', 'I disagree.'),
            ('Не добавляйте соль.', 'Add salt.', "Don't add salt."),
            ('Заходите в девять, а не в шесть.', 'At six, not nine.', 'At nine, not six.'),
            ('Добавьте 45 граммов муки.', 'Add 54 grams of flour.', 'Add 45 g of flour.'),
            ('Ехали в Читу.', 'We went to Chechnya.', 'We went to Chita.'),
            ('В Уфе плюс 10.', 'Minus 10 in Ufa.', '10 degrees in Ufa.'),
            ('От 30 до 50 тысяч.', '25 to 50 thousand.', '30,000 to 50,000.'),
            ('Дайте сдачу с двухсот.', 'Change for twenty.', 'Change for two hundred.'),
            ('Вчера минус 16.', '16 degrees yesterday.', '16 degrees below zero yesterday.'),
        ]:
            with self.subTest(source=source):
                self.assertTrue(russian.problem(source, wrong))
                self.assertIsNone(russian.problem(source, right))
        self.assertIsNone(russian.problem('Не могли бы вы помочь?', 'Could you help?'))
        self.assertIn('в районе 5-й', russian.normalize('Встречаемся в районе 5-й авеню.'))
        self.assertIn('from 30,000 to 50,000', russian.prompt('от 30 до 50 тысяч', maximum=6))

    def test_new_source_constructions(self):
        self.assertEqual(russian.problem('Полторы чашки.', 'Just over a cup.'), 'lost_fraction')
        self.assertIsNone(russian.problem('Полторы чашки.', 'One and a half cups.'))
        self.assertIn('one and a half', russian.prompt('Полтора часа до вылета.'))
        self.assertIn('Ты ведь помнишь', russian.normalize('Ты же не забыл, что он приедет?'))
        self.assertEqual(russian.normalize('Ты же не забыл ключи?'), 'Ты же не забыл ключи?')
        self.assertEqual(russian.normalize('Да, нет, я не уверен.'), 'Да, нет, я не уверен.')
        self.assertEqual(russian.normalize('Да нет, я шучу.'), 'Нет, я шучу.')
        self.assertIn('оставьте сдачу себе', russian.prompt('Спасибо, сдачи не нужно!'))
        self.assertNotIn('оставьте сдачу', russian.prompt('Сдача экзамена в понедельник.'))
        self.assertNotIn('оставьте сдачу', russian.prompt('Сдачи не надо бояться.'))
        self.assertEqual(russian.problem('Сдачи не надо.', 'This is a cash payment.\n\nKeep the change.'),
                         'translator_meta_text')
        self.assertIsNone(russian.problem('Сдачи не надо.', 'Keep the change.'))
        self.assertTrue(russian.problem('Сдачи не надо.', 'No need to change anything.'))
        self.assertIsNone(russian.problem('Не хотите поесть?', 'Would you like to eat?'))
        self.assertIsNone(russian.problem('От 20 до 45 тысяч.', 'Between 20 and 45 thousand.'))
        self.assertIsNone(russian.problem('В Улан -Удэ', 'In Ulan Ude'))
        self.assertIsNone(russian.problem('1,5 килограмма', '1.5 kilograms'))
        self.assertIsNone(russian.problem('10 -15 минут', '10 to 15 minutes'))
        self.assertIsNone(russian.problem('Не добавляйте соль.', 'Skip the salt.'))
        self.assertIsNone(russian.problem('В квартире 215.', 'In apartment 215.'))

    def test_cache_and_new_replies(self):
        worker = object.__new__(analysis_child.Worker)
        worker.iso = language.iso
        worker.english_operation = 'test'
        worker._probe = Mock(return_value=['About 1,200.', 'test'])
        worker._store = Mock()
        worker.language = Mock()
        worker.language.english_batch.side_effect = [[('About 200,000.', 'test')], [('About 1,200.', 'test')]]
        row = dict(text='Тысяч двести.', language='ru', max_words=5, context='a street interview about living costs')
        result = worker.english_batch(dict(rows=[row]))
        self.assertEqual(result[0]['english'], 'About 200,000.')
        worker.language.english_batch.assert_called_once_with([row])
        failure = worker.english_batch(dict(rows=[row]))[0]['failure']
        self.assertEqual(failure['code'], 'translation_unfaithful')
        worker._store.assert_called_once()

    def test_overlap_is_not_identity(self):
        a = dict(id='a', start=112.8, end=112.96, f0_median_hz=175.8,
                 overlap_relaxed='no_second_transcribed_line', overlap_seconds=.151,
                 speaker='line-b', voice_source=dict(mode=refs.MODE, donor_cue_id='b'))
        b = dict(id='b', start=112.96, end=118.3, local_speaker='A', f0_median_hz=171.1, speaker='line-b')
        def choose():
            return refs.choose_reference_donors([a,b], {'a'}, lambda _: True, [],
                                                 raw_label=lambda *_: 'A', strict=True)
        voices = {'line-b': {'line_reference': {'cue_id': 'b'}}}
        self.assertFalse(choose())
        self.assertIsNone(refs.borrowed_voice(a, voices, {'b': b}))
        a['local_speaker'] = 'A'
        self.assertIn('a', choose())
        self.assertEqual(refs.borrowed_voice(a, voices, {'b': b}), voices['line-b'])
        a.update(local_speaker=None, overlap_seconds=.03)
        self.assertIn('a', choose())


class YouTubeReuseTest(unittest.TestCase):
    def test_no_second_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            source = yt.YouTubeSource(dict(media_dir=temp))
            job = yt._Job('aBC12345678')
            data = dict(id=job.id, extractor_key='Youtube', formats=[dict(url='https://example.org/private')])
            path = Path(temp, job.id, job.id+'.mp4')
            def spawn(command, **kwargs):
                path.write_bytes(b'media')
                child = Mock(stdout=io.StringIO(''), returncode=0)
                child.stdin.__enter__ = Mock(return_value=child.stdin)
                child.stdin.__exit__ = Mock(return_value=False)
                return child
            with patch.object(yt.subprocess, 'Popen', side_effect=spawn) as calls:
                self.assertEqual(source._download(job, data), path)
                command = calls.call_args.args[0]
                self.assertEqual(command[-2:], ['--load-info-json', '-'])
                self.assertNotIn('private', str(command))
                self.assertIn(source._format(), command)
                self.assertEqual(json.loads(job.proc.stdin.write.call_args.args[0])['id'], job.id)
                source._download(job, {})
                self.assertEqual(calls.call_args.args[0][-2:], ['--','https://www.youtube.com/watch?v='+job.id])
                job.cancelled = True
                with self.assertRaises(yt.SourceError):
                    source._download(job, data)
                self.assertEqual(calls.call_count, 2)
