import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay import language


def segment(text, tokens=5):
    return SimpleNamespace(start=0.0, end=2.0, text=text, tokens=[1] * tokens, avg_logprob=-.2, no_speech_prob=.1)


class ReadbackLoopGuard(unittest.TestCase):
    def listen(self, *segments, seconds=2.08, vad=True):
        """(rows, info, transcribe mock) of one closer listen over silent stand-in audio."""
        tools = language.LanguageTools.__new__(language.LanguageTools)
        tools.first_listener = Mock()
        # transcribe() answers with a generator, not a list
        tools.first_listener.transcribe.return_value = ((x for x in segments), None)
        audio = Mock(decode_audio=Mock(return_value=[0.0] * round(seconds * 16000)))
        with patch.dict(sys.modules, {'faster_whisper': Mock(audio=audio), 'faster_whisper.audio': audio}):
            rows, info = tools._listen_closer('line.wav', vad)
        return rows, info, tools.first_listener.transcribe

    def test_decoding_is_bounded_by_the_length_of_the_take(self):
        for seconds, cap in ((.5, 29), (2.08, 44), (19.9, 223), (20, 224), (60, 224)):
            with self.subTest(seconds=seconds):
                _, _, transcribe = self.listen(seconds=seconds, vad=False)
                transcribe.assert_called_once()
                options = transcribe.call_args.kwargs
                self.assertEqual(options['max_new_tokens'], cap)
                self.assertIs(options['without_timestamps'], True)
                self.assertEqual(options['beam_size'], 5)
                self.assertEqual(options['temperature'], 0.0)
                self.assertIs(options['vad_filter'], False)
                self.assertIs(options['condition_on_previous_text'], False)

    def test_only_the_full_cap_counts_as_cut_off(self):
        for tokens, kept in ((21, True), (22, True), (23, True), (43, True), (44, False), (45, False)):
            with self.subTest(tokens=tokens):
                rows, info, _ = self.listen(segment(' We have to leave now.', tokens))
                self.assertEqual([x['text'] for x in rows], ['We have to leave now.'] if kept else [])
                self.assertEqual(info, {'language': 'en', 'probability': 1.0, 'readback_beam_size': 5})

    def test_one_cut_off_window_empties_the_whole_verification(self):
        rows, _, _ = self.listen(segment('First part.'), segment('second part', 224), seconds=40)
        self.assertEqual(rows, [])

    def test_the_cap_applies_to_each_window_not_their_sum(self):
        rows, _, _ = self.listen(segment('First part.', 120), segment('Second part.', 120), seconds=40)
        self.assertEqual([x['text'] for x in rows], ['First part.', 'Second part.'])

    def test_letter_loops_verify_nothing(self):
        for text in ('S-S-S-S-S-S-S-S', 'a a a a a a a a a a', 'M. m. M. m. M. m. M. m.', 'A' * 20,
                     'We have to go. T-T-T-T-T-T-T-T-T-T', 'Ж, ж, ж, ж, ж, ж, ж, ж'):
            with self.subTest(text=text):
                self.assertEqual(self.listen(segment(text))[0], [])

    def test_a_loop_split_over_two_segments_is_found(self):
        self.assertEqual(self.listen(segment('S-S-S-S'), segment('S-S-S-S'))[0], [])

    def test_genuine_lines_stay(self):
        for text in ('B-b-b-b-but why?', 'I, I, I, I do not know.', 'Aaaaaaaaah!', 'Shhhhhh.', 'Ha ha ha ha ha ha ha ha ha ha!',
                     'No, no, no, no, no, no, no, no, no!', 'It is 1 1 1 1 1 1 1 1 1.', '100000000000000000000000',
                     'The F.B.I. and the C.I.A.', 'A B C D E F G H I J'):
            with self.subTest(text=text):
                self.assertEqual([x['text'] for x in self.listen(segment(text))[0]], [text])


if __name__ == '__main__':
    unittest.main()
