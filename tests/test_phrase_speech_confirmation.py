"""Lyrics beside a spoken fragment must never join it, however well the readings agree."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review
from relay.process import Cancelled


PHRASE = [('Тихо', 3., 3.54), ('подойди', 3.7, 4.3), ('ко', 4.35, 4.5), ('мне', 4.55, 5.1)]
LATER = [('почему', 6., 6.5), ('молчишь', 6.6, 7.2)]
SPOKEN = dict(Speech=.6)
SUNG = dict(Speech=.5, Singing=.3)


def line(words, offset=0.):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=review.WORD_PROBABILITY) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class SpeechConfirmation(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*10, 2), dtype='float32')
        self.audio[48000*3:round(48000*3.54)] = .04
        self.audio[round(48000*3.7):round(48000*5.1)] = .005
        self.audio[48000*6:round(48000*7.2)] = .005
        self.before = [dict(start=0., end=1., text='здесь'), dict(start=8.5, end=9.5, text='теперь')]
        self.fragment = PHRASE[:1]
        self.hold = Mock(return_value=None)
        self.lead = Mock(return_value=True)
        self.labels = {}            # by span; anything else is clear speech
        self.client = Mock()
        self.client.audio_events.side_effect = lambda wav, spans: [
            self.labels.get((round(a, 2), round(b, 2)), SPOKEN) for a, b in spans]

    def check(self, heard=PHRASE):
        self.segments = [self.before[0], line(self.fragment), self.before[1]]
        def reread(a, b, numbers):
            return [line([w for w in heard if a <= w[1] and w[2] <= b], a)]
        def mixed(audio, rate, gaps, *args):
            return [[line(heard, gaps[0][0])]], []
        checks = [dict(kind='acoustic_gap', start=2.8, stop=4., added=1),
                  dict(kind='acoustic_gap_coverage', seconds=.1)]
        with patch.object(review, '_batch_reading', side_effect=mixed), \
                patch.object(review, '_refusal', return_value=None):
            rows, records = review.recover_phrases(self.segments, self.before, checks, self.audio, self.audio, 48000,
                                                   20., 20., 30., 'test.wav', reread, None, self.client, self.lead,
                                                   hold=self.hold)
        return rows, records[0]

    def unchanged(self, result, *heard):
        rows, record = self.check(*heard)
        self.assertEqual(rows, self.segments)
        self.assertEqual((record['result'], record['added_words']), (result, 0))
        return record

    def spans(self):
        return [(round(a, 2), round(b, 2)) for call in self.client.audio_events.call_args_list for a, b in call.args[1]]

    def test_confirmed_speech_joins_the_fragment(self):
        rows, record = self.check()
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Тихо подойди ко мне', 'теперь'])
        self.assertEqual((record['result'], record['added_words']), ('agreed', 3))
        self.assertEqual(self.spans(), [(3.7, 5.1), (3., 5.1)])

    def test_sung_neighbour_is_blocked(self):
        # The whole phrase still sounds like speech, because the fragment is spoken.
        self.labels[3.7, 5.1] = SUNG
        self.assertEqual(self.unchanged('unconfirmed_speech')['unconfirmed'], [3.7, 5.1])

    def test_each_side_of_the_fragment_is_confirmed(self):
        self.fragment = PHRASE[1:2]
        self.assertEqual(self.check()[1]['added_words'], 3)
        self.assertEqual(self.spans(), [(3., 3.54), (4.35, 5.1), (3., 5.1)])
        for side in ((3., 3.54), (4.35, 5.1)):
            with self.subTest(side):
                self.labels = {side: SUNG}
                self.assertEqual(self.unchanged('unconfirmed_speech')['unconfirmed'], list(side))

    def test_only_positive_speech_counts(self):
        for labels in (None, {}, dict(Speech=.3), dict(Speech=.6, Music=.5), dict(Speech=.6, Humming=.1)):
            with self.subTest(labels):
                self.labels[3., 5.1] = labels
                self.unchanged('unconfirmed_speech')

    def test_low_lead_starts_nothing(self):
        self.lead.return_value = False
        self.assertEqual(self.unchanged('low_lead')['passes'], [])
        self.client.audio_events.assert_not_called()

    def test_lead_is_measured_before_every_call(self):
        passes = ['vocals', 'original', 'closer_vocals']
        for paid in range(1, 5):        # three readings, then the classifier for the new words and for the phrase
            with self.subTest(paid):
                self.client.audio_events.reset_mock()
                self.lead.side_effect = [True]*paid+[False]*2
                self.assertEqual(self.unchanged('low_lead')['passes'], passes[:paid])
                self.assertEqual(self.client.audio_events.call_count, max(0, paid-3))

    def test_no_classifier_work_during_a_seek(self):
        self.hold.side_effect = [None, None, None, 'seek']
        self.unchanged('seek')
        self.client.audio_events.assert_not_called()

    def test_failed_classifier_keeps_the_fragment_but_cancel_wins(self):
        self.client.audio_events.side_effect = RuntimeError('example')
        self.unchanged('unconfirmed_speech')
        self.client.audio_events.side_effect = Cancelled('stop')
        with self.assertRaises(Cancelled):
            self.check()

    def test_a_separate_phrase_is_not_added(self):
        self.unchanged('no_more_words', PHRASE[:1]+LATER)
        self.client.audio_events.assert_not_called()
        rows, _ = self.check(PHRASE+LATER)
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Тихо подойди ко мне', 'теперь'])


if __name__ == '__main__':
    unittest.main()
