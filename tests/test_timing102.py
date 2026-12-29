"""Word-aligned exchanges with measured space after the response."""
import unittest

import numpy as np

from relay import actor_beta_timing as timing
from relay import actor_pipeline as ap


class VerifiedExchange(unittest.TestCase):
    def setUp(self):
        self.stem = np.zeros((4000, 2), dtype=np.float32)
        self.rate = 1000
        self.cues = [
            dict(id='a', language='es', start=10., end=11., text='Vamos a casa.', english='Go home.',
                 translation='model', words=[dict(start=10., end=11.)]),
            dict(id='b', language='es', start=11.009, end=11.429, text='Mamá.', english='Mom.',
                 translation='model', words=[dict(start=11.009, end=11.429)]),
        ]
        self.report = dict(
            raw_turns=[dict(start=9.9, end=12.2, speaker='A')],
            transcript=[dict(start=1., end=2.), dict(start=2.009, end=2.429), dict(start=3.2, end=3.55)],
            synthesis_cue_ids=['a', 'b'],
            nonverbal_evidence={c['id']: dict(events={'Speech': .75}) for c in self.cues},
            utterances=[dict(cue=c['id'], text=c['english'], readback=c['english'], seconds=d,
                             readback_word_error=0., critical_readback_issues=[])
                        for c, d in zip(self.cues, (1.12, .79))])

    def schedule(self, *, extra=(), canonical=(), walls=(), limit=13., reschedule=False):
        schedule = ap.schedule_with_silence_slack(
            ap.schedule_within_limit(limit), report=self.report, all_cues=self.cues+list(extra),
            analysis_origin=9., analysis_end=13., window_limit=limit, canonical=canonical,
            vocal_stem=self.stem, rate=self.rate)
        lines = self.report['utterances']
        if reschedule:
            return timing.schedule_with_reschedule([], self.report, self.cues, lines, walls,
                floor_for=lambda _: 10., end=13., schedule=schedule, merge=ap.merge_spans)
        return schedule(self.cues, [u['seconds'] for u in lines], origin=10., end=13., protected=walls)

    def test_both_complete_takes_stay_in_place(self):
        cues, lines, rows, problems, walls = self.schedule(reschedule=True)
        self.assertEqual((problems, walls), ([], []))
        self.assertEqual(cues, self.cues)
        self.assertEqual(len(rows), 2)
        for take, row in zip(lines, rows):
            self.assertAlmostEqual(row['end']-row['start'], take['seconds'])
            self.assertFalse(row['timing_overrun'])
        self.assertAlmostEqual(rows[0]['timing_slack']['exchange_tail_seconds'], .12)
        self.assertAlmostEqual(rows[1]['start']-rows[0]['end'], .04)
        self.assertAlmostEqual(rows[1]['timing_slack']['allowed_end'], 12.05)
        self.assertLess(rows[1]['end'], 12.05)

    def assert_blocked(self, **kwargs):
        rows, issues = self.schedule(**kwargs)
        self.assertIn('a', [i['cue'] for i in issues])
        self.assertNotIn('exchange_tail_seconds', rows[0]['timing_slack'])

    def test_unverified_and_original_lines_cannot_supply_slack(self):
        for index in (0, 1):
            for change in (dict(readback=''), dict(critical_readback_issues=['number']),
                           dict(readback_word_error=.26), dict(readback_word_error=None),
                           dict(canonical_id='committed'), dict(text='different')):
                with self.subTest(index=index, change=change):
                    self.setUp()
                    self.report['utterances'][index].update(change)
                    self.assert_blocked()
            for change in (dict(unclear=True), dict(translation=None), dict(overlapped=True),
                           dict(words=[]), dict(language='en')):
                with self.subTest(index=index, change=change):
                    self.setUp()
                    self.cues[index].update(change)
                    self.assert_blocked()
        for change in (dict(kept_original_cue_ids=['b']), dict(synthesis_cue_ids=['b']),
                       dict(beta_runtime_fallback={'a':['line_claim_lost']}),
                       dict(beta_original_fallback={'b':['unavailable']})):
            with self.subTest(change=change):
                self.setUp()
                self.report.update(change)
                self.assert_blocked()

    def test_alignment_and_speech_evidence_required(self):
        self.report['raw_turns'].append(dict(start=11.64, end=11.8, speaker='B'))
        self.assert_blocked()
        self.report['raw_turns'].pop()
        self.report['transcript'].append(dict(start=2.12, end=2.3))
        self.assert_blocked()
        self.report['transcript'].pop()
        self.report['transcript'][-1]['start'] = 3.08  # 130 ms after audio ends
        self.assert_blocked()
        self.report['transcript'].pop()
        self.assert_blocked()
        self.setUp()
        self.cues[1]['words'][0]['start'] = 11.024
        self.assert_blocked()
        self.cues[1]['start'] = 11.024
        self.report['transcript'][1]['start'] = 2.024
        self.assert_blocked()

    def test_protection_and_timing_bounds(self):
        self.assert_blocked(extra=[dict(id='unverified', start=10.1, end=10.3, unclear=True)])
        self.assert_blocked(extra=[dict(id='third', start=11.2, end=11.4, unclear=True)])
        self.assert_blocked(canonical=[dict(id='committed', start=11.03, end=11.1)])
        self.assert_blocked(canonical=[dict(id='b', start=11.7, end=11.9)])
        self.assert_blocked(walls=[(11.91, 12.1)])
        self.assert_blocked(limit=11.94)
        self.report['utterances'][0]['seconds'] = 1.19
        self.assert_blocked()

    def test_missing_or_invalid_stem_evidence_cannot_extend_reply(self):
        self.stem[2700, 1] = np.nan
        self.assert_blocked()
        self.stem = np.zeros(2949)  # last millisecond missing
        self.assert_blocked()
        self.stem = None
        self.assert_blocked()
        self.stem = np.zeros(4000)
        self.rate = None
        self.assert_blocked()

    def test_untranscribed_voice_after_turn_blocks_whole_exchange(self):
        self.report['raw_turns'][0]['end'] = 11.5
        self.stem[2600:2610, :] = [.02, -.02]  # phase-opposed stereo
        self.assert_blocked()
        self.stem[:] = 0
        self.stem[2949, 1] = .01  # one channel, partial final block
        self.assert_blocked()
        self.stem[:] = .0001
        self.stem[2425] = .2  # within the original reply
        self.stem[2955] = .2  # after English playback ends
        self.assertEqual(self.schedule()[1], [])

    def test_singing_or_missing_labels_block_exchange_even_on_quiet_stem(self):
        self.cues[1]['singing'] = True
        self.assert_blocked()
        self.cues[1].pop('singing')
        self.report['nonverbal_evidence']['b']['events']['Choir'] = .25
        self.assert_blocked()
        self.report['nonverbal_evidence']['b']['events'] = None
        self.assert_blocked()
