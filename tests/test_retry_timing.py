"""Reduced source spans and generated lengths from the two rapid exchanges."""
import unittest

from relay import actor_pipeline as ap
from relay import actor_beta_timing as timing


EXCHANGE = [
    (1414.597, 1415.597, .96),
    (1415.597, 1419.465, 4.462625),
    (1419.475, 1421.235, 1.3099791666666667),
    (1421.434, 1422.774, 1.12),
]


class RetryTiming(unittest.TestCase):
    def place(self, spans, floor, end, *, language='ru', canonical=(), walls=(), reschedule=False, extra=()):
        cues = [dict(id=str(i), start=a, end=b, language=language) for i, (a, b, _) in enumerate(spans)]
        durations = [d for _, _, d in spans]
        schedule = ap.schedule_with_silence_slack(
            ap.schedule_within_limit(end), report={}, all_cues=cues+list(extra), analysis_origin=floor,
            analysis_end=end, window_limit=end, canonical=canonical)
        if reschedule:
            lines = [dict(cue=c['id'], seconds=d) for c, d in zip(cues, durations)]
            return timing.schedule_with_reschedule([], {}, cues, lines, walls, floor_for=lambda cs: floor,
                                                   end=end, schedule=schedule, merge=ap.merge_spans)
        return schedule(cues, durations, origin=floor, end=end, protected=walls)

    def assert_valid(self, rows, spans):
        self.assertEqual(len(rows), len(spans))
        for i, (row, (a, b, d)) in enumerate(zip(rows, spans)):
            self.assertAlmostEqual(row['end']-row['start'], d)
            self.assertGreaterEqual(row['start'], a-.75)
            self.assertLessEqual(row['end'], row['timing_slack']['allowed_end']+.0001)
            self.assertFalse(row['timing_overrun'])
            if i:
                self.assertGreaterEqual(row['start'], rows[i-1]['end']+ap.TIGHT_GAP_SECONDS-.0001)

    def test_multiline_retry_keeps_short_reply(self):
        spans = [(1383.555, 1386.873, 3.04), (1386.873, 1387.992, 1.0655833333333333),
                 (1387.992, 1388.712, .64), (1388.872, 1389.511, .9217916666666667),
                 (1389.511, 1390.191, .665125), (1390.191, 1391.19, .9387083333333334),
                 (1391.19, 1392.07, .8)]
        rows, problems = self.place(spans, 1383.396, 1413, walls=[(1408.717, 1409.647)])
        self.assertEqual(problems, [])
        self.assert_valid(rows, spans)
        self.assertLess(rows[1]['start'], spans[1][0])
        self.assertAlmostEqual(rows[4]['start'], 1389.516)

    def test_recover_only_what_fits(self):
        spans = EXCHANGE + [(1423.274, 1425.333, 1.92), (1425.913, 1427.742, 2.6273958333333334),
                            (1427.751, 1428.171, .7886875), (1429.545, 1429.984, .6695625)]
        cues, _, rows, problems, walls = self.place(spans, 1410, 1443, reschedule=True)
        self.assertEqual(problems, [])
        self.assertEqual(walls, [(1425.913, 1427.742)])
        self.assert_valid(rows, spans[:5]+spans[6:])
        self.assertEqual(cues[2]['start'], 1419.475)
        self.assertAlmostEqual(rows[2]['start'], 1419.475)

    def test_reflow_requires_identified_non_english_speech(self):
        for language in ('fr', 'ja', 'es-MX', 'en', 'und', None):
            with self.subTest(language=language):
                rows, problems = self.place(EXCHANGE, 1410, 1443, language=language)
                self.assertEqual(bool(problems), language in ('en', 'und', None))
                if not problems:
                    self.assert_valid(rows, EXCHANGE)

    def test_earlier_retry_cannot_cover_unscheduled_speech(self):
        for unclear in (True, False):
            with self.subTest(unclear=unclear):
                missing = dict(id='other', start=1414.1, end=1414.4, unclear=unclear)
                rows, problems = self.place(EXCHANGE, 1410, 1443, extra=[missing])
                self.assertTrue(problems)
                self.assertAlmostEqual(rows[0]['start'], 1414.572375)
                outside = dict(missing, start=1413.5, end=1414.)
                rows, problems = self.place(EXCHANGE, 1410, 1443, extra=[outside])
                self.assertEqual(problems, [])
                self.assert_valid(rows, EXCHANGE)

    def test_single_retry_cannot_move_over_unclear_speech(self):
        spans = [(2., 3., 1.5), (3.1, 4., 1.)]
        missing = dict(id='other', start=1.51, end=1.55, unclear=True)
        rows, problems = self.place(spans, 0., 5., extra=[missing])
        self.assertTrue(problems)
        self.assertAlmostEqual(rows[0]['start'], 1.56)

    def test_blocked_retry_preserves_original_positions(self):
        for args in (dict(floor=1414.25), dict(walls=[(1412., 1414.2)]),
                     dict(canonical=[dict(id='previous', start=1412., end=1414.2)]),
                     dict(canonical=[dict(id='0', start=1414.572375, end=1415.532375)])):
            with self.subTest(args=args):
                rows, problems = self.place(EXCHANGE, **{'floor': 1410, 'end': 1443, **args})
                self.assertTrue(problems)
                self.assertAlmostEqual(rows[0]['start'], 1414.572375)


if __name__ == '__main__':
    unittest.main()
