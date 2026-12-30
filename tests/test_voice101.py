"""Short YouTube references must prefer the cue's own speech inside a solo turn."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from relay import actor_pipeline as ap, beta_stable_gate as gate


class VoiceReferences(unittest.TestCase):
    def setUp(self):
        self.cue = dict(id='a', speaker='line-a', start=11., end=11.5, text='Hola.',
                        words=[dict(start=11., end=11.5)])
        self.previous = dict(id='b', start=10.2, end=10.95)
        self.following = dict(id='c', start=11.55, end=12.5)
        self.turns = [dict(start=10., end=13., speaker='A')]
        self.options = dict(origin=10., end=13., rate=16000, limit=5)

    def plan(self, *others, **options):
        return ap.line_reference_plan(self.cue, self.turns, neighbor_cues=[self.cue, *others],
                                      **self.options, **options)

    def test_never_render_a_short_foreign_reply_with_neighbor_syllables(self):
        cue = dict(self.cue,language='ru')
        neighbors = [cue,self.previous,self.following]
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError,'reference_too_short'):
            ap.make_line_reference(np.ones((48000,2)),cue,self.turns,10.,16000,Path(folder)/'mixed.wav',
                                   limit=5,neighbor_cues=neighbors)

    def test_shift_either_direction_without_moving_the_line(self):
        original = copy.deepcopy(self.cue)
        for neighbor, expected in [(self.previous, [10.95, 11.95]), (self.following, [10.55, 11.55])]:
            plan = self.plan(neighbor)
            self.assertEqual(plan['source_interval'], expected)
            self.assertEqual(plan['raw_turn'], self.turns[0])
            self.assertEqual(plan['cue_speech_span'], [11., 11.5])
            context = dict(self.options, all_cues=[self.cue, neighbor], raw_turns=self.turns,
                           actor_reference_seconds=5, speech=range(48000))
            self.assertEqual(gate._line_expected_text(context, 'line-a', [plan['sample_span']],
                                                       dict(line_reference=plan)), '')
        self.assertEqual(original, self.cue)

    def test_unchanged_when_no_room_or_new_span_would_hit_overlap(self):
        baseline = ap.line_reference_plan(self.cue, self.turns, **self.options)
        self.assertEqual(baseline['source_interval'], [10.75, 11.75])
        self.assertEqual(self.plan(self.previous, self.following), baseline)
        self.assertEqual(self.plan(dict(self.previous, end=11.1)), baseline)
        self.assertEqual(self.plan(dict(self.previous, overlap_intervals=[[11.8, 11.9]])), baseline)
        self.turns.append(dict(start=11.8, end=12.3, speaker='B'))
        self.assertEqual(self.plan(self.previous), baseline)

    def test_no_new_admissions(self):
        with self.assertRaisesRegex(ValueError, 'reference_too_short'):
            self.plan(self.previous, allow_extension=False)
        self.cue['turn_overlap'] = True
        with self.assertRaisesRegex(ValueError, 'reference_overlapping_dialogue'):
            self.plan(self.previous)
        self.cue['turn_overlap'] = False
        self.turns[0]['end'] = 11.4
        with self.assertRaisesRegex(ValueError, 'reference_too_short'):
            self.plan(self.previous)

    def test_written_pcm_avoids_neighbor_and_is_untouched(self):
        rate = self.options['rate']
        seconds = np.arange(rate*3)/rate
        voice = (.1*np.sin(2*np.pi*175*seconds)).astype('float32')
        stem = np.column_stack((voice, voice))
        stem[:15200] += .3  # preceding dialogue ends at 10.95
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'reference.wav'
            result = ap.make_line_reference(stem, self.cue, self.turns, 10., rate, path,
                                            limit=5, neighbor_cues=[self.cue, self.previous])
            audio, actual_rate = sf.read(path, dtype='float32')
        self.assertEqual(result['intervals'], [[10.95, 11.95]])
        self.assertEqual(result['text'], '')
        self.assertEqual(actual_rate, rate)
        np.testing.assert_array_equal(audio, voice[15200:31200])
