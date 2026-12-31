import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from relay import language


class ReadbackCompactRetry(unittest.TestCase):
    def tools(self):
        tools = language.LanguageTools.__new__(language.LanguageTools)
        tools.device_name = 'cpu'
        tools.first_listener = MagicMock()
        tools._asr_model = Mock(side_effect=AssertionError('unexpected GPU recognition'))
        return tools

    def ask(self, *answers, beam_size=1, vad=True):
        """(result, tools) of one finished line whose compact passes give `answers` in order."""
        tools = self.tools()
        tools._listen_first = Mock(side_effect=answers)
        tools._listen_closer = Mock(return_value=([], {'language': 'en', 'readback_beam_size': 5}))
        return tools.speech('line.wav', 'en', vad=vad, beam_size=beam_size, finished_line=True), tools

    def test_clear_quick_pass_is_the_only_pass(self):
        (rows, info), tools = self.ask(([{'text': 'Yes'}], {'language': 'en'}))
        self.assertEqual(rows[0]['text'], 'Yes')
        # Unlabelled, so the caller still asks for beam 5 when the words differ.
        self.assertNotIn('readback_beam_size', info)
        self.assertEqual(tools._listen_first.call_args_list, [call('line.wav')])
        tools._listen_closer.assert_not_called()

    def test_abstaining_quick_pass_tries_the_compact_beam_search(self):
        (rows, info), tools = self.ask(None, ([{'text': 'Yes'}], {'language': 'en'}))
        self.assertEqual(rows[0]['text'], 'Yes')
        self.assertEqual(info, {'language': 'en', 'readback_beam_size': 5, 'compact_readback': True})
        self.assertEqual(tools._listen_first.call_args_list, [call('line.wav'), call('line.wav', beam_size=5)])
        tools._listen_closer.assert_not_called()

    def test_unresolved_line_still_gets_the_full_window(self):
        for vad in (True, False):
            with self.subTest(vad=vad):
                result, tools = self.ask(None, None, vad=vad)
                self.assertIs(result, tools._listen_closer.return_value)
                self.assertEqual(tools._listen_first.call_count, 2)
                tools._listen_closer.assert_called_once_with('line.wav', vad)

    def test_beam_five_request_runs_one_compact_pass(self):
        _, tools = self.ask(None, beam_size=5)
        tools._listen_first.assert_called_once_with('line.wav', beam_size=5)
        tools._listen_closer.assert_called_once_with('line.wav', True)

    def decode(self, text, *, silence=.1, score=-.2):
        """(rows, info, beams, transcribe) when greedy hears nothing and the compact beam search hears `text`."""
        tools, beams = self.tools(), []

        def generate(*args, beam_size, **options):
            beams.append(beam_size)
            return [SimpleNamespace(sequences_ids=[[beam_size] * 3], scores=[score], no_speech_prob=silence)]

        tools.first_listener.model.generate.side_effect = generate
        tools.first_listener.transcribe.return_value = ([SimpleNamespace(
            start=0.0, end=2.0, text=' Full window.', tokens=[1] * 3, avg_logprob=-.2, no_speech_prob=.1)], None)
        audio = Mock(decode_audio=Mock(return_value=[0.0] * 32000))
        tokenizer = Mock()
        tokenizer.Tokenizer.return_value = Mock(sot_sequence=[1], no_timestamps=2,
                                                decode=lambda ids: text if ids[0] == 5 else '')
        with patch.dict(sys.modules, {'faster_whisper': Mock(audio=audio, tokenizer=tokenizer),
                                      'faster_whisper.audio': audio, 'faster_whisper.tokenizer': tokenizer}):
            rows, info = tools.speech('line.wav', 'en', beam_size=1, finished_line=True)
        return rows, info, beams, tools.first_listener.transcribe

    def test_confident_compact_beam_search_settles_the_line(self):
        rows, info, beams, transcribe = self.decode(' We have to leave now.')
        self.assertEqual([x['text'] for x in rows], ['We have to leave now.'])
        self.assertTrue(info['compact_readback'])
        self.assertEqual(beams, [1, 5])
        transcribe.assert_not_called()

    def test_doubtful_compact_beam_search_settles_nothing(self):
        for text, doubt in (('', {}), ('Go home. Go home.', {}), ('Thank you.', {'silence': .6}), ('Thank you.', {'score': -1.1})):
            with self.subTest(text=text, **doubt):
                rows, info, beams, transcribe = self.decode(text, **doubt)
                self.assertEqual([x['text'] for x in rows], ['Full window.'])
                self.assertNotIn('compact_readback', info)
                self.assertEqual(beams, [1, 5])
                transcribe.assert_called_once()


if __name__ == '__main__':
    unittest.main()
