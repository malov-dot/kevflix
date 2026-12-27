"""CPU-only checks for title isolation and protection of the original transcript."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from relay import russian, russian_corrections as corrections, language
from relay.movie_faults import MovieContentFallback
from relay.tv import TVService


class LocalCorrections(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = SimpleNamespace(file=Path(folder.name)/'relay-config.json')
        self.video = 'Fiction_123'
        self.path = Path(folder.name)/'russian-corrections'/(self.video+'.json')
        self.path.parent.mkdir()
        self.stream = {'kevflix_youtube_id': self.video}
        self.rule = dict(at=21, heard='замок', intended='замочек')
        self.path.write_text(json.dumps(dict(video_id=self.video, corrections=[self.rule])), encoding='utf8')
        self.cue = dict(id='a', start=20, end=22, text='Где замок?', language='ru')

    def test_tv_session_carries_id_to_audio_stream(self):
        tv = TVService.__new__(TVService)
        tv._yt_opt = Mock(return_value=5)
        tv.youtube_source = Mock()
        tv._node = Mock(return_value={'id':'node'})
        tv.open_movie = Mock()
        info = dict(formats=[], video_id=self.video, duration=300, title='Film', uploader='Studio',
                    language='ru', dub_default=True)
        with patch('relay.tv._ystream.RangeSession') as session, patch('relay.tv.fingerprint'):
            tv._open_youtube_range('device', info)
        stream = session.call_args.args[2]['audio'][0]
        self.assertEqual(corrections.load(self.config, stream), [(21,'замок','замочек')])
        self.assertNotIn('kevflix_youtube_id', session.call_args.args[2]['streams'][0])

    def test_exact_window_preserves_audio_text_and_translation_retries(self):
        rows = [dict(self.cue)]
        audit = corrections.apply(rows, [self.cue], corrections.load(self.config, self.stream))
        self.assertEqual(audit, [dict(cue='a', heard='замок', intended='замочек')])
        self.assertEqual(self.cue['text'], 'Где замок?')
        self.assertEqual(russian.request(rows[0], max_words=3)['text'], 'Где замочек?')
        self.assertEqual(russian.alone(rows[0])['text'], 'Где замочек?')

    def test_other_uploads_and_bad_data_are_ignored(self):
        for video in (self.video.lower(), 'not-an-id', '../' + self.video, None):
            self.assertFalse(corrections.load(self.config, {'kevflix_youtube_id':video}))
        for raw in ('{', '[]', '{"video_id":1}', ' ' * 70000,
                    json.dumps(dict(video_id=self.video, corrections=[dict(self.rule, heard='.*')]))):
            self.path.write_text(raw, encoding='utf8')
            self.assertFalse(corrections.load(self.config, self.stream))

    def test_skip_unrelated_turns_substrings_and_conflicts(self):
        rules = corrections.load(self.config, self.stream)
        for change in [dict(start=60, end=64), dict(language='en'), dict(unclear=True),
                       dict(text='замок, замок!'), dict(text='подзамок')]:
            cue = dict(self.cue, **change)
            self.assertFalse(corrections.apply([dict(cue)], [cue], rules))
        self.assertFalse(corrections.apply([dict(self.cue)], [self.cue], rules+rules))

    def test_reported_proposal_is_left_intact(self):
        for prefix in ('Он говорит:', 'Она ответила,', 'Он шепнул —', 'Мои слова:'):
            self.assertIsNone(russian.spoken_clause(prefix + ' прошу руки и сердца.'))
        self.assertEqual(russian.spoken_clause('Прошу руки и сердца.'), ('', 'Will you marry me?'))

    def test_empty_lead_cannot_drop_half_the_sentence(self):
        backend = Mock()
        backend.translation_engine.return_value = 'qwen3'
        backend._qwen3_translate.return_value = [('  ', 'stub')]
        result = language.LanguageTools.english_batch(backend, [('Решайте мою судьбу, прошу руки и сердца.', 'ru')])
        self.assertIsInstance(result[0], MovieContentFallback)
