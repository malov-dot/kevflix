"""Round-trip speaker boundaries must be safe even at sub-sample precision."""
import unittest
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from relay import actor_pipeline as pipeline, beta_stable_gate as gate
from relay.reference_samples import inward_sample_span, quiet_own_plan


class ReferenceSamples(unittest.TestCase):
    def test_edges_round_in_both_directions(self):
        self.assertLess(3 + 105744 / 48000, 5.203)
        self.assertGreater(3 + 105648 / 48000, 5.201)
        self.assertEqual(inward_sample_span(5.203, 6., 3., 48000), (105745, 144000))
        self.assertEqual(inward_sample_span(4., 5.201, 3., 48000), (48000, 105647))
        self.assertEqual(inward_sample_span(4., 5., 3., 48000), (48000, 96000))

    def plan(self, start, stop, boundary):
        cue = dict(id='a', speaker='line-a', start=start, end=stop,
                   text='Hello', words=[dict(start=start, end=stop)])
        turns = [dict(start=3., end=boundary, speaker='A'),
                 dict(start=boundary, end=6., speaker='B')]
        plan = pipeline.line_reference_plan(cue, turns, origin=3., end=6., rate=48000, limit=5)
        context = dict(origin=3., rate=48000, all_cues=[cue], raw_turns=turns,
                       actor_reference_seconds=5, speech=range(144000))
        self.assertEqual(gate._line_expected_text(context, 'line-a', [plan['sample_span']],
                                                   dict(line_reference=plan)), '')
        return plan

    def test_trimmed_reference_never_reaches_next_speaker(self):
        plan = self.plan(3.5, 5.3, 5.201)
        self.assertEqual(plan['sample_span'], [24000, 105647])
        self.assertEqual(plan['cue_speech_span'], [3.5, 5.3])
        self.assertLess(plan['source_interval'][1], 5.201)

    def test_short_reply_shifts_within_same_turn(self):
        plan = self.plan(4.7, 5.1, 5.201)
        self.assertEqual(plan['sample_span'], [57647, 105647])
        self.assertEqual(plan['raw_turn']['speaker'], 'A')

    def test_one_sample_short_is_still_refused(self):
        with self.assertRaisesRegex(ValueError, 'reference_too_short'):
            self.plan(4.201, 5.3, 5.201)


class QuietShoulders(unittest.TestCase):
    def setUp(self):
        self.cue = dict(id='a', speaker='line-a', language='ru', start=1., end=1.94,
                        words=[dict(start=1., end=1.94)], text='Привет!')
        self.turns = [dict(start=1., end=1.65, speaker='A')]
        self.neighbors = [self.cue, dict(id='b', start=0., end=.94)]
        self.stem = np.zeros((32000, 2), dtype='float32')
        self.stem[16000:31040, 0] = .1 * np.sin(np.arange(15040) * .077)

    def plan(self):
        return quiet_own_plan(self.cue, self.turns, self.neighbors, self.stem, 0., 16000)

    def test_quiet_must_hold_on_every_channel_and_last_sample(self):
        self.assertEqual(self.plan()['sample_span'], [15040, 32000])
        for v in (.1, np.nan, np.inf):
            self.stem[-1, 1] = v
            self.assertIsNone(self.plan())
        self.stem[31040:] = [.01, -.01]
        self.assertIsNone(self.plan())

    def test_turn_words_and_overlap_even_in_quiet_audio(self):
        self.turns[0]['end'] = 1.299
        self.assertIsNone(self.plan())
        self.turns[0]['end'] = 1.3
        self.assertIsNotNone(self.plan())
        for speaker in ('A', 'B'):
            self.turns.append(dict(start=1.99, end=2.4, speaker=speaker))
            self.assertIsNone(self.plan())
            self.turns.pop()
        self.neighbors[1]['words'] = [dict(start=.9, end=1.1)]
        self.assertIsNone(self.plan())
        self.neighbors[1].pop('words')
        self.neighbors[1]['overlap_intervals'] = [[1.95, 1.96]]
        self.assertIsNone(self.plan())

    def test_recovery_is_scoped_and_preserves_source_pcm(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'ref.wav'
            def cut(cue, neighbors, **options):
                return pipeline.make_line_reference(self.stem, cue, self.turns, 0., 16000,
                                                    path, neighbor_cues=neighbors, **options)
            for cue, neighbors, options in [
                    (self.cue, (), dict(limit=5)),
                    (self.cue, self.neighbors, dict(limit=5, allow_extension=False)),
                    (self.cue, self.neighbors, dict(limit=.9)),
                    (dict(self.cue, language='de'), self.neighbors, dict(limit=5))]:
                with self.assertRaisesRegex(ValueError, 'reference_too_short'):
                    cut(cue, neighbors, **options)
            result = cut(self.cue, self.neighbors, limit=5)
            self.assertEqual(result['line_reference'], self.plan())
            self.assertEqual(result['text'], self.cue['text'])
            audio, rate = sf.read(path, dtype='float32')
            self.assertEqual(rate, 16000)
            np.testing.assert_array_equal(audio, self.stem[15040:, 0])

    def test_gate_rechecks_creation_window_and_carried_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stem, ref = root/'stem.wav', root/'ref.wav'
            sf.write(stem, self.stem, 16000, subtype='FLOAT')
            sf.write(ref, self.stem[15040:, 0], 16000, subtype='FLOAT')
            plan = self.plan()
            voice = dict(engine='actor', reference=str(ref), reference_sha256=gate.file_sha256(ref),
                         line_reference=plan, reference_text=self.cue['text'], source_intervals=[plan['source_interval']])
            source = dict(path=str(stem), sha256=gate.file_sha256(stem))
            ctx = dict(job_id='test', revision=1, origin=0., rate=16000, allowed_roots=[root],
                       source_identity=dict(source_fingerprint='example', audio_index=0),
                       source_wav=source, original=self.stem, speech_stem=source, speech=self.stem,
                       model_provenance=dict(family='example', model_path=__file__,
                                             model_sha256=gate.file_sha256(__file__), policy={'test': True}),
                       actor_reference_seconds=5, all_cues=self.neighbors, raw_turns=self.turns,
                       voices={'line-a': voice})
            receipt = gate.source_bound_receipt(ctx, 'line-a')
            later = dict(ctx, origin=10., speech=np.zeros_like(self.stem),
                         reference_receipts={'line-a': receipt})
            self.assertTrue(gate._check_actor(later, 'line-a', voice, [root])['admitted'])
            receipt['line_reference_evidence']['raw_turns'][0]['end'] = .95
            self.assertFalse(gate._check_actor(later, 'line-a', voice, [root])['admitted'])
            self.stem[-1, 0] = .1
            self.assertFalse(gate._check_actor(ctx, 'line-a', voice, [root])['admitted'])
