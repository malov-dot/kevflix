"""Two matching readings of one clip can share a mistake. A closer clip must repeat the added words."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from relay import recognition_review as review


PHRASE = [('Тихо', 3., 3.54), ('подойди', 3.7, 4.3), ('ко', 4.35, 4.5), ('мне', 4.55, 5.1)]
OTHER = PHRASE[:2]+[('от', 4.35, 4.5), PHRASE[3]]


def line(words, offset=0., probability=review.WORD_PROBABILITY):
    tokens = [dict(text=' '+w, start=a-offset, end=b-offset, probability=probability) for w, a, b in words]
    return dict(start=tokens[0]['start'], end=tokens[-1]['end'], text=' '.join(w for w, _, _ in words), words=tokens)


class ThirdReading(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((48000*10, 2), dtype='float32')
        self.audio[48000*3:round(48000*3.54)] = .04
        self.audio[round(48000*3.7):round(48000*5.1)] = .005
        self.neighbours(1., 8.5)
        self.hold = Mock(return_value=None)
        self.lead = Mock(return_value=True)
        self.client = Mock()
        self.client.audio_events.return_value = [dict(Speech=.6)]
        self.probability = review.WORD_PROBABILITY

    def neighbours(self, end, start):
        self.before = [dict(start=0., end=end, text='здесь'), dict(start=start, end=9.5, text='теперь')]
        self.segments = [self.before[0], line(PHRASE[:1]), self.before[1]]

    def check(self, vocals, original):
        """vocals, original: the words heard by each successive reading of that audio, if inside its clip."""
        self.clips = []
        def reread(a, b, numbers):
            self.clips.append((a, b))
            last = len(self.clips) == len(vocals)
            words = [w for w in vocals[len(self.clips)-1] if a <= w[1] and w[2] <= b]
            return [line(words, a, self.probability if last else review.WORD_PROBABILITY)]
        mixed = Mock(side_effect=[([[line(words)]], []) for words in original])
        def batch(audio, rate, gaps, *args):
            (rows,), odd = mixed()
            a = gaps[0][0]
            for w in rows[0]['words']:
                w.update(start=w['start']-a, end=w['end']-a)
            return [rows], odd
        checks = [dict(kind='acoustic_gap', start=2.8, stop=4., added=1),
                  dict(kind='acoustic_gap_coverage', seconds=.1)]
        with patch.object(review, '_batch_reading', side_effect=batch), \
                patch.object(review, '_refusal', return_value=None):
            rows, records = review.recover_phrases(self.segments, self.before, checks, self.audio, self.audio, 48000,
                                                   20., 20., 30., 'test.wav', reread, None, self.client,
                                                   self.lead, hold=self.hold)
        self.assertEqual((len(self.clips), mixed.call_count), (len(vocals), len(original)))
        return rows, records[0]

    def unchanged(self, result, vocals, original=(PHRASE,)):
        rows, record = self.check(vocals, original)
        self.assertEqual(rows, self.segments)
        self.assertEqual((record['result'], record['added_words']), (result, 0))
        return record

    def test_a_different_clip_confirms_the_phrase(self):
        rows, record = self.check([PHRASE, PHRASE], [PHRASE])
        self.assertEqual(rows[1]['text'], 'Тихо подойди ко мне')
        self.assertEqual(record['passes'], ['vocals', 'original', 'closer_vocals'])
        (a, b), (c, d) = self.clips
        self.assertGreaterEqual(max(c-a, b-d), review._PHRASE_SHIFT)
        self.assertTrue(a <= c < 3. and 5.1 < d <= b)

    def test_a_shared_mistake_is_not_adopted_or_retried(self):
        late = PHRASE[:1]+[(w, a+.3, b+.3) for w, a, b in PHRASE[1:3]]+[('мне', 4.86, 5.2)]
        for third in (PHRASE[:1], PHRASE[:3], OTHER, late):
            with self.subTest(third):
                self.unchanged('not_corroborated', [PHRASE, third])

    def test_same_clip_is_no_third_reading(self):
        self.neighbours(2.7, 5.6)
        self.unchanged('no_third_window', [PHRASE])

    def test_seek_and_fallback_recognizer(self):
        self.hold.side_effect = [None, None, 'seek', 'seek']
        self.unchanged('seek', [PHRASE])
        self.hold.side_effect = None
        self.probability = review.WORD_PROBABILITY-.01
        self.unchanged('recognizer_unavailable', [PHRASE, PHRASE])

    def test_a_separate_phrase_is_never_added(self):
        self.audio[48000*6:round(48000*7.2)] = .005
        more = PHRASE+[('почему', 6., 6.5), ('молчишь', 6.6, 7.2)]
        rows, record = self.check([more, more], [more])
        self.assertEqual([r['text'] for r in rows], ['здесь', 'Тихо подойди ко мне', 'теперь'])
        self.assertEqual(record['added_words'], 3)
        self.assertLess(self.clips[1][1], 6.)

    def test_second_context_stays_within_the_call_limit(self):
        rows, record = self.check([PHRASE, PHRASE, PHRASE], [OTHER, PHRASE])
        self.assertEqual(record['added_words'], 3)
        self.assertEqual(len(record['passes']), review._PHRASE_CALLS)
        with patch.object(review, '_PHRASE_CALLS', 2):
            self.unchanged('call_limit', [], [])


if __name__ == '__main__':
    unittest.main()
