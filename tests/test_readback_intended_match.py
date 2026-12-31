import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

from relay import language
from relay.actor_pipeline import ActorPipeline
from relay.movie_pipeline import analysis_child, analysis_service

FULL = ([{'text': 'Wanna come?'}], {'language': 'en', 'probability': 1.0, 'readback_beam_size': 5})
QUICK, COMPACT = call('line.wav'), call('line.wav', beam_size=5)


def heard(text):
    return [{'text': text}], {'language': 'en', 'probability': 1.0}


def listener(*answers):
    """LanguageTools whose compact passes give `answers` in order; one pass more than that fails the test."""
    tools = language.LanguageTools.__new__(language.LanguageTools)
    tools.device_name = 'cpu'
    tools.first_listener = MagicMock()
    tools._asr_model = Mock(side_effect=AssertionError('unexpected GPU recognition'))
    tools._listen_first = Mock(side_effect=answers)
    tools._listen_closer = Mock(return_value=FULL)
    return tools


class IntendedMatch(unittest.TestCase):
    def ask(self, tools, intended, beam_size=1):
        return tools.speech('line.wav', 'en', vad=False, beam_size=beam_size, finished_line=True, intended=intended)

    def test_exact_words_settle_the_line_without_the_full_window(self):
        for text in ('Wanna come?', 'wanna come', 'Wanna, come!'):
            with self.subTest(text=text):
                tools = listener(None, heard(text))
                rows, info = self.ask(tools, 'Wanna come?')
                self.assertEqual(rows[0]['text'], text)
                self.assertEqual(info['readback_beam_size'], 5)
                self.assertTrue(info['compact_readback'])
                self.assertEqual(tools._listen_first.call_args_list, [QUICK, COMPACT])
                tools._listen_closer.assert_not_called()

    def test_any_other_words_go_to_the_full_window(self):
        for intended, text in (('Wanna come?', 'Want a cup?'), ('Wanna come?', 'Wanna come? Now.'),
                               ('Wanna come?', 'Wanna'), ('Do not go in there with them.', 'Do go in there with them.'),
                               ('Come at five.', 'Come at 5.'), ('', 'Thank you.'), ('...', '...')):
            with self.subTest(intended=intended, text=text):
                tools = listener(None, heard(text))
                self.assertIs(self.ask(tools, intended), FULL)
                self.assertEqual(tools._listen_first.call_args_list, [QUICK, COMPACT])
                tools._listen_closer.assert_called_once_with('line.wav', False)

    def test_compact_abstention_goes_to_the_full_window(self):
        tools = listener(None, None)
        self.assertIs(self.ask(tools, 'Wanna come?'), FULL)
        tools._listen_closer.assert_called_once_with('line.wav', False)

    def test_heard_quick_pass_is_returned_unlabelled_even_when_wrong(self):
        tools = listener(heard('Want a cup?'))
        rows, info = self.ask(tools, 'Wanna come?')
        self.assertEqual(rows[0]['text'], 'Want a cup?')
        self.assertNotIn('readback_beam_size', info)
        self.assertEqual(tools._listen_first.call_args_list, [QUICK])
        tools._listen_closer.assert_not_called()

    def test_beam_five_request_is_not_judged(self):
        tools = listener(heard('Want a cup?'))
        rows, info = self.ask(tools, 'Wanna come?', beam_size=5)
        self.assertEqual(rows[0]['text'], 'Want a cup?')
        self.assertTrue(info['compact_readback'])
        self.assertEqual(tools._listen_first.call_args_list, [COMPACT])
        tools._listen_closer.assert_not_called()


class IntendedReachesTheListener(unittest.TestCase):
    def pipeline(self, tools, small='small-model'):
        """(pipeline, requests, cache): a real client and worker, joined without a process in between."""
        cache, requests = {}, []

        def get_or_compute(operation, inputs, compute):
            key = (operation, repr(sorted(inputs.items())))
            if key not in cache:
                cache[key] = compute()
            return cache[key]

        worker = analysis_child.Worker.__new__(analysis_child.Worker)
        worker.language, worker.file_identity = tools, str
        worker.language_cache = SimpleNamespace(get_or_compute=get_or_compute)

        def answer(op, args, owner):
            requests.append(args)
            return worker.run(op, dict(args, wav=args['wav'].path))

        service = SimpleNamespace(config={}, call=answer)
        service.language = lambda owner: analysis_service.LanguageClient(service, owner)
        pipeline = ActorPipeline.__new__(ActorPipeline)
        pipeline.config, pipeline.analysis_service = {'asr_cpu_check_model': small}, service
        return pipeline, requests, cache

    def test_misreading_is_replaced_and_repeats_come_from_the_cache(self):
        tools = listener(None, heard('Want a cup?'))
        pipeline, requests, _ = self.pipeline(tools)
        for _ in range(2):
            rows, info = pipeline._speech(None, 'line.wav', 'en', vad=False, beam_size=1, finished_line=True,
                                          intended='Wanna come?')
            self.assertEqual(rows[0]['text'], 'Wanna come?')
            # The caller never asks for beam 5 again on this label.
            self.assertEqual(info['readback_beam_size'], 5)
            self.assertNotIn('compact_readback', info)
        self.assertEqual([r['intended'] for r in requests], ['Wanna come?'] * 2)
        self.assertEqual(tools._listen_first.call_count, 2)
        tools._listen_closer.assert_called_once_with('line.wav', False)

    def test_answer_for_other_words_is_never_reused(self):
        tools = listener(None, heard('Want a cup?'), None, heard('Want a cup?'))
        pipeline, _, cache = self.pipeline(tools)
        answers = [pipeline._speech(None, 'line.wav', 'en', vad=False, beam_size=1, finished_line=True, intended=text)
                   for text in ('Want a cup?', 'Wanna come?')]
        self.assertEqual([rows[0]['text'] for rows, _ in answers], ['Want a cup?', 'Wanna come?'])
        self.assertEqual(len(cache), 2)
        tools._listen_closer.assert_called_once()

    def test_other_requests_keep_their_payload_and_cache_key(self):
        tools = Mock()
        tools.speech.side_effect = lambda *args, **options: heard('Yes')
        pipeline, requests, cache = self.pipeline(tools)
        pipeline._speech(None, 'line.wav', 'en', vad=False, beam_size=5, finished_line=True)
        pipeline._speech(None, 'line.wav', 'ru')
        for request in requests:
            self.assertNotIn('intended', request)
        self.assertNotIn('intended', repr(list(cache)))
        for used in tools.speech.call_args_list:
            self.assertNotIn('intended', used.kwargs)

    def test_large_recognizer_is_never_given_the_words(self):
        tools = Mock()
        tools.speech.side_effect = lambda *args, **options: heard('Yes')
        pipeline, requests, _ = self.pipeline(tools, small='')
        pipeline._speech(None, 'line.wav', 'en', beam_size=1, finished_line=True, intended='Yes')
        self.assertNotIn('intended', requests[0])
        self.assertNotIn('finished_line', requests[0])


if __name__ == '__main__':
    unittest.main()
