"""Short isolated replies can start slightly before the initial ASR word."""
import copy
import unittest

from relay import actor_pipeline, beta_stable_gate, dialogue_units


class ReplyOnset(unittest.TestCase):
    def setUp(self):
        self.line = dict(id='a', speaker='line-a', text='Спасибо!', language='ru',
                         start=5.125, end=6.02, basis='audio', probability=.9,
                         words=[dict(start=5.125, end=6.02)])
        self.turn = dict(start=5., end=5.7, speaker='A')

    def recover(self, *, turns=(), neighbors=(), voiced=((5., 5.26),), **changes):
        line = dict(copy.deepcopy(self.line), **changes)
        dialogue_units.recover_early_onsets([line, *neighbors], [self.turn, *turns],
                                           0, 10, lambda a, b: voiced)
        return line

    def test_same_speaker_onset_reaches_minimum_with_unchanged_words(self):
        line = self.recover()
        self.assertEqual(line['words'], self.line['words'])
        self.assertEqual(line['original_word_onset'], 5.125)
        plan = actor_pipeline.line_reference_plan(line, [self.turn], origin=0., end=10.,
                                                  rate=16000, limit=5, neighbor_cues=[line])
        self.assertEqual(plan['source_interval'], [5., 6.02])
        context = dict(origin=0., rate=16000, all_cues=[line], raw_turns=[self.turn],
                       actor_reference_seconds=5, speech=range(160000))
        self.assertEqual(beta_stable_gate._line_expected_text(
            context, 'line-a', [plan['sample_span']], dict(line_reference=plan)), line['text'])

    def test_reject_adjacent_words_overlap_and_extra_turn_including_same_label(self):
        for speaker in ('A', 'B'):
            other = dict(start=5.9, end=6.5, speaker=speaker)
            self.assertEqual(self.recover(turns=[other]), self.line)
        for evidence in (dict(words=[dict(start=5.94, end=6.1)]),
                         dict(overlap_intervals=[[5.88, 5.9]]),
                         dict(start=5.94)):
            neighbor = dict(id='b', start=7., end=8.)
            neighbor.update(evidence)
            self.assertEqual(self.recover(neighbors=[neighbor]), self.line)

    def test_short_onset_is_not_generic_padding(self):
        for changes in (dict(voiced=[]), dict(voiced=[(5., 5.05), (5.125, 5.26)]),
                        dict(voiced=[(5.03, 5.26)]), dict(probability=.4), dict(unclear=True),
                        dict(language='de'), dict(caption_index=1), dict(speech_end=5.9),
                        dict(overlap_relaxed=True), dict(words=self.line['words'] * 2)):
            self.assertNotIn('original_word_onset', self.recover(**changes))
