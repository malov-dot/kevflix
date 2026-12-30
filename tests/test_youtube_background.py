"""CPU-only checks of first-pass YouTube dialogue timing and the actual mix."""
import unittest

import numpy as np

from relay import cinematic
from relay.movie_pipeline.outcomes import carry_removal_intervals
from relay.original_audio_policy import protect_dialogue_mix


class YouTubeBackground(unittest.TestCase):
    rate = 48000
    stream = {'kevflix_youtube_id': 'aBcD_1234-x'}

    def setUp(self):
        self.t = np.arange(self.rate * 2) / self.rate
        self.voice = self.tone(233, .12)
        self.voice[~(self.during(.25, .6) | self.during(1.2, 1.65))] = 0
        self.fx = self.tone(4060, .02)
        self.removal = self.voice + .75 * self.fx
        self.original = self.voice + self.fx
        self.cue = dict(start=.25, end=1.65)

    def tone(self, hz, gain):
        wave = np.float32(gain * np.sin(2 * np.pi * hz * self.t))
        return np.column_stack([wave, wave])

    def during(self, a, b):
        return (self.t >= a) & (self.t < b)

    def mix(self, envelope, vocals, protected=()):
        return protect_dialogue_mix(self.original, self.removal, np.zeros_like(self.original), envelope,
                                    rate=self.rate, origin=0, channel_layout='stereo',
                                    protected_intervals=protected, room_vocals=vocals)

    def test_residual_effect_does_not_extend_removal_across_a_pause(self):
        activity = cinematic.dialogue_activity_stem(self.voice, self.removal, self.stream)
        old = cinematic.take_removal_intervals(self.removal, self.cue, 0, self.rate)
        spans = cinematic.take_removal_intervals(activity, self.cue, 0, self.rate, fallback=self.removal)
        self.assertEqual(len(old), 1)
        self.assertEqual(len(spans), 2)
        envelope = cinematic.activity_replacement_envelope(len(self.t), self.rate, 0, spans)
        mixed, _ = self.mix(envelope, activity)
        gap = self.during(.8, 1.)
        np.testing.assert_array_equal(mixed[gap], self.original[gap])
        speaking = self.during(.32, .56) | self.during(1.25, 1.58)
        # Only the timing changes. The full estimated removal is subtracted.
        np.testing.assert_array_equal(mixed[speaking], (self.original - self.removal)[speaking])
        old_mix, _ = self.mix(cinematic.activity_replacement_envelope(len(self.t), self.rate, 0, old), None)
        self.assertLess(np.linalg.norm(old_mix[gap]), .8 * np.linalg.norm(self.original[gap]))

    def test_carried_source_and_authorized_spans_share_the_same_absolute_timeline(self):
        origin = 3210.
        self.voice[:, 0] = 0  # only the right channel carries speech
        timed = cinematic.dialogue_activity_stem(self.voice, self.removal, self.stream)
        a, b = origin + .25, origin + 1.65
        expected = cinematic.take_removal_intervals(timed, dict(start=a, end=b), origin, self.rate,
                                                    fallback=self.removal)
        for record in (dict(source_start=a, source_end=b), dict(authorized_audio_spans=[[a, b]]),
                       dict(replacement_start=a-.12, replacement_end=b+.25)):
            self.assertEqual(carry_removal_intervals(self.removal, [record], origin, self.rate,
                                                     activity=timed), expected)
        self.assertEqual(len(expected), 2)

    def test_missing_silent_or_misaligned_vocals(self):
        self.assertIs(cinematic.dialogue_activity_stem(self.voice, self.removal, {}), self.removal)
        self.assertIs(cinematic.dialogue_activity_stem(self.voice, None, self.stream), self.voice)
        self.assertIs(cinematic.dialogue_activity_stem(None, self.removal, self.stream), self.removal)
        silent = np.zeros_like(self.voice)
        spans = cinematic.take_removal_intervals(silent, self.cue, 0, self.rate, fallback=self.voice)
        self.assertEqual(spans, cinematic.take_removal_intervals(self.voice, self.cue, 0, self.rate))
        self.assertEqual(cinematic.take_removal_intervals(silent, self.cue, 0, self.rate, fallback=silent),
                         [(.13, 1.9)])
        for bad in (self.voice[:-1], self.voice[:, :1]):
            with self.assertRaises(ValueError):
                cinematic.dialogue_activity_stem(bad, self.removal, self.stream)

    def test_kept_dialogue_is_not_room_tone(self):
        self.voice = self.tone(211, .12)
        self.original = self.voice + self.tone(1234, .00015)
        self.removal = self.voice
        envelope = self.during(.7, 1.3).astype('float32')
        mixed, receipt = self.mix(envelope, self.voice, protected=[(.15, .5)])
        self.assertEqual(receipt['room_tone_runs'], 0)
        np.testing.assert_array_equal(mixed, self.original - self.removal * envelope[:, None])
        old, _ = self.mix(envelope, None)
        self.assertGreater(np.linalg.norm(old[envelope > 0]), 100 * np.linalg.norm(mixed[envelope > 0]))

    def test_valid_context_can_still_fill_missing_room_tone_in_dual_mono(self):
        envelope = self.during(.7, 1.3).astype('float32')
        self.voice = self.tone(211, .12) * envelope[:, None]
        self.original = self.voice + self.tone(433, .003)
        self.removal = self.original * envelope[:, None]
        mixed, receipt = self.mix(envelope, self.voice)
        self.assertEqual(receipt['room_tone_runs'], 1)
        np.testing.assert_array_equal(mixed[:, 0], mixed[:, 1])
        np.testing.assert_array_equal(mixed[envelope == 0], self.original[envelope == 0])
        self.assertGreater(np.std(mixed[envelope > 0]), .001)

    def test_consecutive_lines_use_clean_context_beyond_the_immediate_pause(self):
        rate = self.rate
        t = np.arange(4*rate)/rate
        voice = np.repeat((.08*np.sin(2*np.pi*220*t))[:,None], 2, axis=1)
        voice[(t<.5)|(t>3.5)] = 0
        env = ((t>1.65)&(t<2.35)).astype('float32')
        original = voice + (.003*np.cos(2*np.pi*388*t))[:,None]
        bed = original*(1-env[:,None])
        result, fills = cinematic.fill_room_tone(bed,original,env,rate,room_vocals=voice,removal=voice)
        self.assertEqual(fills,1)
        self.assertGreater(result[env>0].std(),.0005)
        self.assertLess(result[env>0].std(),.004)
        np.testing.assert_array_equal(bed[env==0],result[env==0])

    def test_near_mono_context_gets_shared_noise_but_true_stereo_does_not(self):
        envelope = self.during(.7, 1.3).astype('float32')
        self.voice = self.tone(211, .12) * envelope[:, None]
        for difference in (.016, .002, .25):
            self.original = self.voice + self.tone(433, .003)
            self.original[:, 1] *= 1 + difference
            self.removal = self.original * envelope[:, None]
            mixed, receipt = self.mix(envelope, self.voice)
            self.assertEqual(receipt['room_tone_runs'], 1)
            fill = mixed[envelope > 0]
            self.assertEqual(np.array_equal(fill[:, 0], fill[:, 1]), difference < .1)
            np.testing.assert_array_equal(mixed[envelope == 0], self.original[envelope == 0])
