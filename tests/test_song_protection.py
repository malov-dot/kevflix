"""Language-independent acoustic regressions for the live song boundary."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases


class SongPhrases(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence = [], {}
        self.time = 0.

    def add(self, speech=.25, song=.01, *, duration=1., gap=.3, tone=.3,
            pitch=220., share=.7, anchor=None, voiced=.6, text="la puerta"):
        i = len(self.cues)
        start = self.time + gap
        self.time = start + duration
        cue = dict(id=i, start=start, end=self.time, text=text)
        if anchor:
            cue.update(nonverbal=anchor, unclear=True)
        self.cues.append(cue)
        self.evidence[i] = dict(events={'Speech': speech, 'Male singing': song, 'Music': .02},
                                features=dict(rms_active_db=-28., f0_median_hz=pitch,
                                              tone_share=share, voiced_fraction=voiced, tone_run_s=tone))
        return cue

    def anchor(self, reason='singing_label'):
        return self.add(.2, .33, anchor=reason)

    def run_detector(self, bed=.01, extra=2.):
        bg = np.full((round(1000*(self.time+extra)), 2), bed, dtype='float32')
        protect_song_phrases(self.cues, self.evidence, background=bg, rate=1000)
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_fragmented_verse_with_low_music_on_vocals(self):
        self.add(.18, .12, duration=3.5, tone=1.2)
        self.anchor()
        self.add(.53, .01, gap=2)
        self.add(.44, .02, gap=1)
        self.add(.23, .12, duration=3, gap=1)
        self.add(.56, .02, gap=1)
        self.anchor('singing_held_note')
        self.add(.54, .005, pitch=225, duration=3)
        self.assertEqual(self.run_detector(extra=0), [0, 2, 3, 4, 5, 7])
        self.assertEqual(self.evidence[3]['reason'], 'singing_continuation')

    def test_sung_lead_in_does_not_take_nearby_dialogue(self):
        self.add(.54, text="何をしているの", voiced=.2)
        for s, v in ((.28,.05), (.42,.03), (.61,0), (.24,.03)):
            self.add(s, v)
        self.anchor()
        self.anchor('chant_monotone')
        self.add(.64, text="こんにちは")
        self.assertEqual(self.run_detector(), [1, 2, 3, 4])

    def test_single_anchor_and_music_do_not_extend(self):
        self.add(.2, .13, tone=1.1)
        self.anchor()
        self.add(.35, .07)
        self.assertEqual(self.run_detector(extra=0), [])

    def test_missing_evidence_speech_and_long_break_are_barriers(self):
        for barrier in ('missing', 'unknown_speech', 'speech', 'pause', 'choir', 'silent_bed'):
            with self.subTest(barrier=barrier):
                self.time = 0.
                self.cues.clear()
                self.evidence.clear()
                self.anchor()
                self.add(.25, .11)
                self.add(.75 if barrier == 'speech' else .53, .2 if barrier == 'choir' else .02,
                         gap=5 if barrier == 'pause' else .5)
                self.anchor()
                if barrier == 'missing':
                    self.evidence.pop(2)
                if barrier == 'unknown_speech':
                    self.evidence[2]['events'] = [['Mantra', .1]]
                self.assertEqual(self.run_detector(bed=0 if barrier == 'silent_bed' else .01), [])

    def test_tail_requires_pitch_and_window_edge(self):
        self.anchor()
        self.anchor()
        self.add(.5, .01, pitch=180)
        self.assertEqual(self.run_detector(extra=0), [])
        self.evidence[2]['features']['f0_median_hz'] = 220.
        self.assertEqual(self.run_detector(), [])

    def test_original_strong_music_bridge_with_ranked_events(self):
        self.anchor()
        self.add()
        self.evidence[1]['events'] = [['Music', .35], ['Speech', .15], ['Mantra', .08]]
        self.anchor()
        protect_song_phrases(self.cues, self.evidence)
        self.assertTrue(self.cues[1]['unclear'])

    def test_speech_between_sung_lines_even_with_loud_music(self):
        self.anchor()
        self.add(.22, .11)
        self.add(.56, .01, share=.25, tone=.1, text="Wait for me!")
        self.anchor()
        self.assertEqual(self.run_detector(), [])

    def test_non_dialogue_does_not_break_a_bridge(self):
        self.anchor()
        self.add(.2, .12)
        self.add(anchor='breath')
        self.anchor()
        self.assertEqual(self.run_detector(), [1])
        self.assertEqual(self.cues[2]['nonverbal'], 'breath')

    def test_same_voice_speaking_at_boundary(self):
        self.anchor()
        self.anchor()
        self.add(.5, .005, tone=.1, share=.1)
        self.assertEqual(self.run_detector(extra=0), [])

    def test_low_tone_share_dialogue_before_song(self):
        for _ in range(4):
            self.add(.41, .04, share=.2)
        self.anchor()
        self.anchor()
        self.assertEqual(self.run_detector(), [])

    def test_roll_in_from_clipped_anchor(self):
        self.add(.2, .32, gap=0, duration=3, anchor='singing_label')
        self.add(.46, .04, tone=.4, pitch=175)
        self.add(.2, .34, gap=12, anchor='singing_label')
        self.anchor()
        self.assertEqual(self.run_detector(), [1])

    def test_unaccompanied_chorus(self):
        self.add(.1, .12)
        self.anchor()
        self.anchor()
        self.add(.09, .0)
        self.add(.2, .11)
        self.add(.55, .03)
        self.assertEqual(self.run_detector(bed=0), [0, 3, 4])

    def test_held_notes_alone_are_not_a_song(self):
        self.anchor('singing_held_note')
        self.add(.2, .1)
        self.anchor('chant_monotone')
        self.assertEqual(self.run_detector(), [])

    def test_label_bridge_survives_extra_held_notes(self):
        self.anchor()
        self.anchor('singing_held_note')
        self.add(.15, .05)
        self.evidence[2]['events']['Music'] = .35
        self.anchor('singing_held_note')
        self.anchor()
        self.assertEqual(self.run_detector(bed=0), [2])

    def test_lead_in_cannot_bypass_spoken_interruption(self):
        self.anchor()
        self.add(.18, .12, tone=1.1)
        self.add(.56, .01, share=.45, tone=.18)
        self.anchor()
        self.anchor()
        self.assertNotIn(2, self.run_detector())

    def test_short_response_between_two_choruses(self):
        self.add(.09, .27, anchor='singing_label')
        self.add(.16, 0, share=0, tone=0, voiced=.03)
        self.add(.1, .25, anchor='singing_label')
        self.assertEqual(self.run_detector(bed=0), [1])

    def test_missing_features_do_not_imply_unvoiced_chorus(self):
        self.add(.09, .27, anchor='singing_label')
        self.add(.16, 0)
        self.evidence[1].pop('features')
        self.add(.1, .25, anchor='singing_label')
        self.assertEqual(self.run_detector(bed=0), [])

    def test_fading_verse_requires_repeated_singing(self):
        for _ in range(3):
            self.anchor()
        self.add(.31, .035, pitch=225, duration=3)
        self.assertEqual(self.run_detector(bed=.002), [3])

    def test_flat_speech_over_loud_music(self):
        self.anchor()
        self.add(.43, .065, tone=.1, share=.2)
        self.anchor()
        self.assertEqual(self.run_detector(), [])

    def test_ranked_music_labels_with_no_speech_in_top_results(self):
        self.anchor()
        self.add()
        self.evidence[1]['events'] = {'Singing': .08, 'Music': .3}
        self.anchor()
        self.assertEqual(self.run_detector(bed=0), [1])
        self.assertEqual(self.evidence[1]['song_rule'], 'music_labels')

    def test_phrase_check_does_not_include_anchors_or_pauses(self):
        self.anchor()
        self.add(.33, .1, duration=1.2)
        self.add(.61, .025, duration=3.2, share=.32, tone=.2, voiced=.2)
        self.add(.53, .01, gap=1.7, duration=1)
        self.add(.26, .13, duration=3.5)
        self.add(.52, .03, duration=1.4)
        self.anchor()
        batches = []

        def classify(spans):
            batches.append(spans)
            return [{'Speech': .24, 'Female singing': .4}, {'Speech': .2, 'Singing': .32}]

        protect_song_phrases(self.cues, self.evidence, background=np.full((20000, 2), .01),
                             rate=1000, phrase_events=classify)
        self.assertEqual(batches, [[[self.cues[1]['start'], self.cues[2]['end']],
                                    [self.cues[3]['start'], self.cues[5]['end']]]])
        for i in range(1, 6):
            self.assertEqual(self.evidence[i]['song_rule'], 'phrase_classifier')

    def test_phrase_check_cannot_override_speech_or_missing_result(self):
        self.anchor()
        self.add(.33, .11)
        self.add(.61, .03, duration=2., share=.32, tone=.2)
        self.anchor()
        for result in ([], [None], [{'Speech':.55, 'Singing':.3}]):
            protect_song_phrases(self.cues, self.evidence, background=np.full((10000, 2), .01),
                                 rate=1000, phrase_events=lambda spans: result)
            self.assertFalse(any(c.get('unclear') for c in self.cues[1:3]))

    def test_no_extra_inference_on_spoken_scene(self):
        for _ in range(6):
            self.add(.8, .0)
        protect_song_phrases(self.cues, self.evidence, phrase_events=self.fail)
