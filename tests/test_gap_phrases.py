"""A soft phrase after one loud word."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review
from relay.process import Cancelled


PHRASE = [('Тихо', 3., 3.54), ('подойди', 3.7, 4.3), ('ко', 4.35, 4.5), ('мне', 4.55, 5.1)]


def line(words, offset=0.):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=review.WORD_PROBABILITY) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class WholePhrase(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*10, 2), dtype='float32')
        self.audio[48000*3:round(48000*3.54)] = .04
        self.audio[round(48000*3.7):round(48000*5.1)] = .005
        self.before = [dict(start=0., end=1., text='здесь'), dict(start=8.5, end=9.5, text='теперь')]
        self.fragment = line(PHRASE[:1])
        self.segments = [self.before[0], self.fragment, self.before[1]]
        self.seconds = .1
        self.hold = Mock(return_value=None)
        self.lead = Mock(return_value=True)
        self.refusal = None
        self.client = Mock()
        self.client.audio_events.return_value = [dict(Speech=.6)]
        self.read = Mock()

    def check(self, vocals=PHRASE, original=PHRASE, turns=()):
        if not self.read.side_effect:
            self.read.side_effect = lambda a, b, numbers: [line([w for w in vocals if a <= w[1] and w[2] <= b], a)]
        def mixed(audio, rate, gaps, *args):
            return [[line(original, gaps[0][0])]], []
        checks = [dict(kind='acoustic_gap', start=2.8, stop=4., added=1),
                  dict(kind='acoustic_gap_coverage', seconds=self.seconds)]
        with patch.object(review, '_batch_reading', side_effect=mixed), \
                patch.object(review, '_refusal', return_value=self.refusal):
            return review.recover_phrases(self.segments, self.before, checks, self.audio, self.audio, 48000,
                                          20., 20., 30., 'test.wav', self.read, None, self.client, self.lead,
                                          hold=self.hold, turns=turns)

    def unchanged(self, result, **options):
        rows, checks = self.check(**options)
        self.assertEqual(rows, self.segments)
        self.assertEqual(checks[0]['result'], result)

    def test_soft_words_join_the_fragment(self):
        rows, checks = self.check()
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Тихо подойди ко мне', 'теперь'])
        self.assertAlmostEqual(rows[1]['start'], 3.)
        self.assertAlmostEqual(rows[1]['words'][-1]['end'], 5.1)
        self.assertEqual(rows[::2], self.before)
        self.assertEqual(checks[0]['added_words'], 3)
        self.client.audio_events.assert_called()

    def test_every_word_needs_both_readings(self):
        self.unchanged('no_consensus', original=PHRASE[:2]+[('от', 4.35, 4.5), PHRASE[3]])
        self.assertEqual(self.read.call_count, 2)

    def test_a_separate_phrase_is_never_added(self):
        extra = [('почему', 6., 6.5), ('молчишь', 6.6, 7.2)]
        self.audio[48000*6:round(48000*7.2)] = .005
        for original in (PHRASE+extra[:1], PHRASE+extra):
            with self.subTest(original):
                rows, checks = self.check(PHRASE+extra, original)
                self.assertEqual([r['text'] for r in rows], ['здесь', 'Тихо подойди ко мне', 'теперь'])
                self.assertEqual(checks[0]['added_words'], 3)

    def test_fragment_must_be_heard_again(self):
        self.unchanged('no_consensus', vocals=PHRASE[1:], original=PHRASE[1:])

    def test_no_words_over_silence(self):
        self.audio[round(48000*4.5):] = 0
        self.unchanged('inaudible_words')

    def test_two_detected_speakers_are_not_joined(self):
        self.unchanged('speaker_change', turns=[dict(start=23., end=23.6, speaker='A'),
                                                dict(start=23.7, end=25.1, speaker='B')])

    def test_singing_and_unconfirmed_whisper(self):
        self.refusal = 'sustained_pitch'
        self.unchanged('sustained_pitch')
        self.refusal = 'no_voice'
        self.lead.side_effect = [True, True, False, False]
        self.unchanged('low_lead')
        self.client.audio_events.assert_not_called()
        self.lead.side_effect = None
        self.client.audio_events.return_value = [dict(Speech=.6, Music=.5)]
        self.unchanged('no_voice')
        self.client.audio_events.return_value = [dict(Speech=.6)]
        self.assertEqual(self.check()[1][0]['added_words'], 3)

    def test_no_work_on_seek_or_past_the_shared_time_limit(self):
        self.hold.return_value = 'seek'
        self.unchanged('seek')
        self.hold.return_value = None
        self.lead.return_value = False
        self.unchanged('low_lead')
        self.seconds = 5.
        self.unchanged('time_limit')
        self.read.assert_not_called()
        self.client.audio_events.assert_not_called()

    def test_cancel_wins_but_a_failed_reading_is_optional(self):
        self.read.side_effect = RuntimeError('example')
        self.unchanged('error')
        self.read.side_effect = Cancelled('stop')
        with self.assertRaises(Cancelled):
            self.check()


if __name__ == '__main__':
    unittest.main()
