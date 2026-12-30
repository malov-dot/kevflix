"""Measured timing and isolated short reference cases from YouTube dialogue."""
import copy
import unittest

import numpy as np

from relay import actor_beta_timing as timing
from relay import actor_pipeline as ap
from relay import beta_stable_gate as gate


class RapidTiming(unittest.TestCase):
    def setUp(self):
        spans = [(413.925, 415.675, 1.9413958333333334),
                 (415.924, 417.723, 1.9358541666666667),
                 (417.723, 419.013, 1.7067916666666667)]
        self.cues = [dict(id=str(i), start=a, end=b, language='ru', speaker=str(i))
                     for i, (a, b, _) in enumerate(spans)]
        self.lines = [dict(cue=c['id'], seconds=d) for c, (_, _, d) in zip(self.cues, spans)]
        self.walls = [(413.166, 413.706)]
        self.report = dict(raw_turns=[dict(start=419.508, end=419.592, speaker='other')])

    def place(self, *, canonical=(), extra=(), issues=None, scheduler=None):
        schedule = ap.schedule_with_silence_slack(
            scheduler or ap.schedule_within_limit(423.), report=self.report, all_cues=self.cues+list(extra),
            analysis_origin=387., analysis_end=423., window_limit=423., canonical=canonical)
        if issues is not None:
            return timing.schedule_with_reschedule(issues, self.report, self.cues, self.lines, self.walls,
                floor_for=lambda _: 390., end=423., schedule=schedule, merge=ap.merge_spans)
        return schedule(self.cues, [l['seconds'] for l in self.lines], origin=390., end=423., protected=self.walls)

    def test_tight_retry_keeps_all_voices_and_full_guard(self):
        cues, lines, rows, issues, walls = self.place(issues=[])
        self.assertEqual((cues, lines, issues, walls), (self.cues, self.lines, [], self.walls))
        self.assertEqual(self.report['beta_timing_reschedule']['dropped'], [])
        previous = self.walls[-1][1] + ap.PROTECTION_TRANSITION_SECONDS
        for row, line in zip(rows, lines):
            self.assertGreaterEqual(row['start'], previous + ap.TIGHT_GAP_SECONDS - .0001)
            self.assertAlmostEqual(row['end'] - row['start'], line['seconds'])
            self.assertLessEqual(row['end'], row['timing_slack']['allowed_end'] + .0001)
            previous = row['end']
        self.assertAlmostEqual(rows[-1]['end'], 419.508 - .15)

    def test_refused_tight_pair_still_tries_the_full_run(self):
        self.lines[0]['seconds'] -= .2  # The two-line suffix can now reach the tight retry.
        schedule = ap.schedule_within_limit(423.)
        refused = []

        def refuse_pair(cues, durations, **options):
            if len(cues) == 2 and abs(options['end'] - (419.358 + ap.TIGHT_GAP_SECONDS)) < .0001:
                refused.append([c['id'] for c in cues])
                raise ValueError('pair refused')
            return schedule(cues, durations, **options)

        rows, issues = self.place(scheduler=refuse_pair)
        self.assertEqual(refused, [['1', '2']])
        self.assertEqual(issues, [])
        self.assertAlmostEqual(rows[-1]['end'], 419.358)

    def test_no_reflow_across_original_or_committed_audio(self):
        for options in [dict(canonical=[dict(id='carry', start=413.74, end=413.78)]),
                        dict(extra=[dict(id='other', start=413.77, end=413.78, unclear=True)])]:
            with self.subTest(options=options):
                _, issues = self.place(**options)
                self.assertIn('2', [i['cue'] for i in issues])
        self.report['raw_turns'][0]['start'] -= .05
        self.assertTrue(self.place()[1])

    def test_readback_failure_stays_original(self):
        cues, _, _, _, walls = self.place(issues=[dict(kind='critical_readback_mismatch', cue='1')])
        self.assertNotIn('1', [c['id'] for c in cues])
        self.assertTrue(any(a <= 415.924 and b >= 417.723 for a, b in walls))


class QuietReference(unittest.TestCase):
    def setUp(self):
        self.cue = dict(id='a', speaker='line-a', start=1902.959, end=1903.564,
                        text='Name!', language='ru', basis='audio', probability=.9,
                        words=[dict(start=1902.959, end=1903.564, text='Name!')])
        self.turns = [dict(start=1902.342, end=1903.375, speaker='A')]
        self.stem = np.zeros((2000, 2), dtype=np.float32)
        self.stem[375:1375, :] = .1

    def clip(self, **options):
        args = dict(origin=1902., rate=1000, vocal_stem=self.stem, neighbor_cues=[self.cue])
        return ap.clip_speech_span_to_turn(self.cue, self.turns, **{**args, **options})

    def test_verified_silence_keeps_full_solo_reference_and_source_words(self):
        before = copy.deepcopy(self.cue)
        self.assertIsNone(ap.clip_speech_span_to_turn(self.cue, self.turns))
        record = self.clip()
        self.assertEqual(record['quiet_tail'], [1903.525, 1903.564])
        self.assertEqual(record['tolerance'], .15)
        self.assertEqual(before, {k: self.cue[k] for k in before})
        plan = ap.line_reference_plan(self.cue, self.turns, origin=1902., end=1904., rate=1000,
                                      limit=6, neighbor_cues=[self.cue])
        self.assertEqual(plan['source_interval'], [1902.375, 1903.375])
        context = dict(origin=1902., rate=1000, speech=self.stem, raw_turns=self.turns,
                       all_cues=[self.cue], actor_reference_seconds=6)
        self.assertEqual(gate._line_expected_text(context, 'line-a', [plan['sample_span']],
                                                  dict(line_reference=plan)), '')

    def test_all_channels_and_partial_last_block_required(self):
        for sample in ([.1, -.1], [0., .1], [np.nan, 0.]):
            self.stem[1563] = sample
            self.assertIsNone(self.clip())
        self.assertIsNone(self.clip(vocal_stem=self.stem[:1563]))
        self.assertIsNone(self.clip(vocal_stem=None))
        self.assertNotIn('speech_end', self.cue)

    def test_requires_isolated_clean_word(self):
        for change in (dict(unclear=True), dict(singing=True), dict(nonverbal=True),
                       dict(overlap_relaxed=True), dict(language='en'), dict(probability=.2)):
            with self.subTest(change=change):
                self.setUp()
                self.cue.update(change)
                self.assertIsNone(self.clip())
        self.setUp()
        self.assertIsNone(self.clip(neighbor_cues=()))
        self.assertIsNone(self.clip(tolerance=.15))
        neighbor = dict(id='b', start=1902.4, end=1902.55)
        self.assertIsNone(self.clip(neighbor_cues=[neighbor, self.cue]))
        self.turns.append(dict(neighbor, speaker='B'))
        self.assertIsNone(self.clip())
