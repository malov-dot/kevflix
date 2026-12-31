"""The mixer may restore a distinct reply, never the tail of a shorter translation."""
import unittest

import numpy as np

from relay import cinematic, kept_speech


class UncoveredReplies(unittest.TestCase):
    def setUp(self):
        self.cue = dict(start=1., end=5., words=[
            dict(start=a, end=b) for a,b in [(1.,1.9), (1.9,3.4), (3.6,4.), (4.,5.)]])
        self.dub = dict(start=1., end=2.8)
        self.placed = [(self.cue, self.dub)]
        self.turns = [dict(speaker='A', start=1., end=5.), dict(speaker='B', start=3.41, end=3.91)]

    def replies(self, committed=(), end=7.):
        return kept_speech.uncovered_replies(self.placed, committed, self.turns, 0., end)

    def test_corroborated_reply_after_finished_dub_keeps_original_samples(self):
        holes = self.replies()
        self.assertEqual(holes, [(3.48,5.25)])
        rate = 8000
        shape = (7*rate, 2)
        original = np.full(shape, .2, dtype=np.float32)
        english = np.zeros_like(original)
        english[rate:int(2.8*rate)] = .1
        def mix(intervals):
            env = cinematic.activity_replacement_envelope(len(original), rate, 0., intervals)
            return cinematic.replace_dialogue(original, original, english, env)[0]
        spans = [(.88,5.25)]
        before, after = mix(spans), mix(kept_speech.subtract(spans, holes))
        np.testing.assert_array_equal(before[english != 0], after[english != 0])
        np.testing.assert_array_equal(after[int(3.6*rate):5*rate], original[int(3.6*rate):5*rate])

    def test_current_reused_and_carried_takes_have_priority(self):
        self.assertFalse(self.replies([dict(start=4., end=4.2)]))
        self.assertFalse(self.replies([dict(start=5.8, end=6., source_start=4., source_end=5.)]))
        self.assertFalse(self.replies(end=5.1))
        self.placed.append((dict(start=3.5, end=5.), dict(start=5.7, end=6.9)))
        self.assertFalse(self.replies())
        self.placed.pop()
        self.dub['end'] = 3.75
        self.assertFalse(self.replies())

    def test_no_late_original_without_a_separate_speaker_and_word_break(self):
        self.turns[1]['speaker'] = 'A'
        self.assertFalse(self.replies())
        self.turns[1].update(speaker='B', end=3.51)
        self.assertFalse(self.replies())
        self.turns[1]['end'] = 4.2
        self.cue['words'][1]['end'] = 3.59
        self.assertFalse(self.replies())
        self.cue['words'] = []
        self.assertFalse(self.replies())

    def test_unclear_overlapped_or_caption_authorized_spans_are_not_changed(self):
        for key in ('unclear', 'overlapped', 'singing', 'nonverbal', 'authorized_audio_spans'):
            self.cue[key] = True
            self.assertFalse(self.replies())
            del self.cue[key]

    def test_preserve_single_unanswered_reply_only_with_evidence(self):
        self.cue.update(language='ru',english='Are you coming?',end=4.)
        words = self.cue['words'][:3]
        self.cue['words'] = words
        words[1]['text']='идёшь?'
        words[2].update(text='Нет!', probability=.95)
        self.assertEqual(self.replies(),[(3.48,4.25)])
        self.assertFalse(self.replies(end=4.1))
        self.cue['english']='Are you coming? No.'
        self.assertFalse(self.replies())
        self.cue['english']='No, are you coming?'
        self.assertFalse(self.replies())
        self.cue['english']='Are you coming?'
        words[1]['text']='идёшь'
        self.assertFalse(self.replies())
