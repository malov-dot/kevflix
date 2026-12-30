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


class LiveOnly(TestCase):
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
        self.assertEqual(stream['kevflix_youtube_id'],self.video)
        self.assertNotIn('kevflix_youtube_id', session.call_args.args[2]['streams'][0])

    def test_legacy_overrides_cannot_replace_live_speech(self):
        from relay import actor_pipeline
        import inspect
        legacy = dict(self.cue, video_id=self.video, english='Wrong!',
                      reviewed_lines=[dict(at=20,source=self.cue['text'],english='Wrong!',kind='song',actor=2)])
        self.path.write_text(json.dumps(legacy),encoding='utf8')
        self.assertEqual(russian.request(legacy),dict(text=self.cue['text'],language='ru'))
        self.assertEqual(corrections.split_exchanges([self.cue],[]),[self.cue])
        for name in ('load','document','reviewed','translated_batch','classify','match_actors','vocabulary'):
            self.assertFalse(hasattr(corrections,name))
        for module in (actor_pipeline, corrections):
            for key in ('reviewed_lines','review_sha256','russian-corrections','reviewed-russian-speech'):
                self.assertNotIn(key,inspect.getsource(module))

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
