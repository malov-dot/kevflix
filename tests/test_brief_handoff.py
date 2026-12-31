"""CPU-only checks for separating a very short reply at a sharp speaker change."""
import copy
from unittest import TestCase
from unittest.mock import Mock

from relay import russian_corrections as corrections

BASE = 100.
WINDOW = (90., 130., 140.)


def turn(speaker, start, end):
    return dict(speaker=speaker, start=BASE+start, end=BASE+end)


def line(*spans, overlaps=()):
    words = [dict(text='слово%d' % i, start=BASE+a, end=BASE+b, probability=.95, source_cue_id='cue')
             for i, (a, b) in enumerate(spans)]
    start, end = words[0]['start'], words[-1]['end']
    return dict(id='cue', start=start, end=end, text=' '.join(w['text'] for w in words), words=words,
                language='ru', basis='audio', speaker='B', source_cue_ids=['cue'],
                source_intervals=[[start, end]],
                dialogue_unit=dict(basis='transcript-utterance', member_cue_ids=['cue']),
                overlap_intervals=[[BASE+a, BASE+b] for a, b in overlaps])


class BriefHandoff(TestCase):
    def setUp(self):
        self.two_words = line((0, .32), (.32, .79), (1.16, 2.30))
        self.two_word_turns = [turn('A', -.240, .560), turn('B', .577, 2.160)]
        self.one_word = line((0, .36), (.521, .681), (.72, 1.2), (1.25, 1.9), (2., 2.742), overlaps=[(.254, .288)])
        self.one_word_turns = [turn('A', -.112, .288), turn('B', .254, 2.704)]

    def split(self, cue, turns, *scores, issues=None, others=()):
        self.compare = Mock(side_effect=scores)
        return corrections.split_exchanges([*others, cue], [] if issues is None else issues, (), 95.,
                                           window=WINDOW, revision=1, compare=self.compare, turns=turns)

    def assert_spans(self, *expected):
        self.assertEqual(self.compare.call_count, len(expected))
        for call, span in zip(self.compare.call_args_list, expected):
            for value, offset in zip(call.args, span):
                self.assertAlmostEqual(value, BASE+offset, places=6)

    def assert_parts(self, cue, rows, cut):
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['words'] for r in rows], [cue['words'][:cut], cue['words'][cut:]])
        self.assertEqual(' '.join(r['text'] for r in rows), cue['text'])
        self.assertLessEqual(rows[0]['end'], rows[1]['start'])
        self.assertEqual((rows[0]['start'], rows[1]['end']), (cue['start'], cue['end']))
        for row in rows:
            self.assertEqual((row['split_parent'], row['split_reason']), ('cue', 'speaker_change'))
            self.assertTrue(row['separate_reply'])
            self.assertIsNone(row['speaker'])

    def test_first_two_words_of_three(self):
        rows = self.split(self.two_words, self.two_word_turns, -.019, -.004)
        self.assert_parts(self.two_words, rows, 2)
        self.assert_spans((-.240, .560, .577, 2.160), (-.140, .460, .677, 2.060))

    def test_single_word_too_short_to_trim(self):
        rows = self.split(self.one_word, self.one_word_turns, .055, .06)
        self.assert_parts(self.one_word, rows, 1)
        self.assert_spans((-.112, .254, .288, 2.704), (-.112, .254, .638, 2.604))
        self.assertEqual([r['overlap_intervals'] for r in rows], [self.one_word['overlap_intervals'], []])
        self.assertAlmostEqual(rows[0]['overlap_seconds'], .034, places=6)

    def test_brief_reply_at_the_end(self):
        cue = line((0, .4), (.45, 1.), (1.05, 1.5), (1.8, 2.3))
        rows = self.split(cue, [turn('A', -.1, 1.55), turn('B', 1.6, 2.35)], .02, .03)
        self.assert_parts(cue, rows, 3)
        self.assert_spans((0, 1.55, 1.6, 2.35), (.1, 1.45, 1.7, 2.25))

    def test_reference_never_mixes_the_voices(self):
        from relay.actor_pipeline import line_reference_plan
        for cue, turns in ((self.two_words, self.two_word_turns), (self.one_word, self.one_word_turns)):
            brief, reply = self.split(cue, turns, .01, .01)
            options = dict(origin=90., end=140., rate=48000, limit=10., neighbor_cues=[brief, reply])
            # The short side has no clean second of its own: it is refused, not cloned from both.
            with self.assertRaisesRegex(ValueError, 'reference_too_short'):
                line_reference_plan(brief, turns, **options)
            start, end = line_reference_plan(reply, turns, **options)['source_interval']
            self.assertGreaterEqual(start, turns[0]['end'])
            self.assertLessEqual(end, reply['end']+1e-6)

    def test_issue_ledger_follows_both_parts(self):
        issues = [dict(kind='speaker_unresolved', cue='cue')]
        rows = self.split(self.two_words, self.two_word_turns, 0., 0., issues=issues)
        self.assertEqual([i['cue'] for i in issues], [r['id'] for r in rows])
        self.assertEqual({i['split_parent'] for i in issues}, {'cue'})

    def test_uncertain_voices_stay_together(self):
        for scores in ((None,), (float('nan'),), (.16,), (0., None), (0., .16)):
            with self.subTest(scores=scores):
                self.assertEqual(self.split(self.two_words, self.two_word_turns, *scores), [self.two_words])
                self.assertEqual(self.compare.call_count, len(scores))
        # An untrimmed reply needs a clearer first result.
        self.assertIsNone(corrections._brief_handoff(self.one_word, self.one_word['words'], Mock(return_value=.12),
                                                     self.one_word_turns))

    def test_unsuitable_turns_are_never_compared(self):
        a, b = self.two_word_turns
        for name, turns in dict(
                none=[], one=[b], same_label=[a, dict(b, speaker='A')], unlabelled=[dict(a, speaker=None), b],
                third=[a, b, turn('C', 1.5, 1.8)], third_in_lead=[turn('C', -.4, -.1), a, b],
                pause=[a, turn('B', .75, 2.16)], shared=[a, turn('B', .4, 2.16)],
                previous_line=[turn('A', -1., .56), b], sliver=[turn('A', -.05, .28), turn('B', .29, 2.16)],
                change_after_pause=[turn('A', -.24, 1.4), turn('B', 1.41, 2.16)]).items():
            with self.subTest(name):
                self.assertEqual(self.split(self.two_words, turns), [self.two_words])
                self.compare.assert_not_called()

    def test_unsuitable_cues_are_never_compared(self):
        def changed(**fields):
            return dict(copy.deepcopy(self.two_words), **fields)
        weak = changed()
        weak['words'][0]['probability'] = .5
        for name, cue in dict(
                weak=weak, no_pause=line((0, .32), (.32, .79), (.85, 2.30)), assembled=changed(source_cue_ids=['cue', 'x']),
                overlapped=changed(overlapped=True), second_voice=changed(overlap_intervals=[[101.3, 101.5]]),
                already_split=changed(split_parent='x')).items():
            with self.subTest(name):
                self.assertEqual(self.split(cue, self.two_word_turns), [cue])
                self.compare.assert_not_called()

    def test_label_lag_from_a_neighbouring_line(self):
        before = dict(id='before', start=99.5, end=99.95, text='Да.', words=[], language='ru', basis='audio')
        self.assertEqual(self.split(self.two_words, self.two_word_turns, others=[before]), [before, self.two_words])
        self.compare.assert_not_called()

    def test_blocked_cue_is_left_alone(self):
        issues = [dict(kind='overlapping_dialogue', cue='cue')]
        self.assertEqual(self.split(self.two_words, self.two_word_turns, issues=issues), [self.two_words])
        self.compare.assert_not_called()
