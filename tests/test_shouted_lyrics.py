"""Shouted lyrics need acoustic support and the original mix. Speech over music stays dubbed."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases

SONG = {'Music': .72, 'Rock music': .4, 'Speech': .08, 'Singing': .06}
TALK = {'Music': .6, 'Rock music': .3, 'Speech': .52, 'Singing': .03}


class ShoutedLyrics(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence, self.mix, self.batches = [], {}, {}, []
        self.time = 2.

    def add(self, duration, events, mix, *, gap=.4, **features):
        """mix: the labels of each equal piece of the cue in the original audio."""
        i = len(self.cues)
        start = self.time + gap
        self.time = start + duration
        self.cues.append(dict(id=i, start=start, end=self.time, text='слова песни', language='ru'))
        self.evidence[i] = dict(events=events, features=dict(dict(
            rms_active_db=-13.7, voiced_fraction=.407, f0_median_hz=326.5, pitch_range_semitones=24.27,
            longest_held_note_s=.24, tone_share=.176, tone_run_s=.35, jumps=round(7.3*duration)), **features))
        self.mix[i] = mix

    def shout(self, *mix, duration=8.24, speech=.56, **options):
        self.add(duration, {'Speech': speech, 'Music': .07, 'Singing': .02}, mix or (SONG,), **options)

    def fragment(self, *mix, **options):
        self.add(1., {'Speech': .39, 'Music': .29, 'Singing': .04}, mix or (SONG,), **options)

    def classify(self, spans, origin=0.):
        self.batches.append(spans)
        rows = []
        for a, b in spans:
            middle = origin + (a+b)/2
            cue = next(c for c in self.cues if c['start'] <= middle <= c['end'])
            mix = self.mix[cue['id']]
            rows.append(mix[int((middle-cue['start']) / (cue['end']-cue['start']) * len(mix))])
        return rows

    def kept(self, mix_events=None, bed=.1, origin=0.):
        background = np.full((round(1000*(self.time+1-origin)), 2), bed, dtype='float32')
        protect_song_phrases(self.cues, self.evidence, background=background, rate=1000, origin=origin,
                             mix_events=mix_events or (lambda spans: self.classify(spans, origin)))
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_shouted_line_and_its_short_continuation(self):
        self.shout()
        self.fragment()
        self.assertEqual(self.kept(), [0, 1])
        self.assertEqual(self.evidence[0]['song_rule'], 'shouted_lyrics_in_mix')
        self.assertTrue(self.cues[1]['unclear'])
        self.assertEqual(len(self.batches), 1)
        np.testing.assert_allclose(self.batches[0], [[2.4, 6.52], [6.52, 10.64], [11.04, 12.04]])

    def test_window_origin(self):
        self.shout()
        self.assertEqual(self.kept(origin=2.), [0])
        np.testing.assert_allclose(self.batches[0], [[.4, 4.52], [4.52, 8.64]])

    def test_yelled_dialogue_over_rock_is_dubbed(self):
        self.shout(TALK)
        self.fragment()
        self.assertEqual(self.kept(), [])
        self.assertFalse(any(c.get('unclear') for c in self.cues))
        self.assertEqual(self.evidence[0]['song_mix_scores'], [[.6, .52, .03]]*2)

    def test_dialogue_after_a_confirmed_lyric_is_dubbed(self):
        self.shout()
        self.fragment(TALK)
        self.fragment()
        self.shout(TALK)
        self.assertEqual(self.kept(), [0])

    def test_spoken_half_of_a_long_cue(self):
        for mix in ((SONG, TALK), (TALK, SONG)):
            with self.subTest(mix=mix):
                self.setUp()
                self.shout(*mix)
                self.assertEqual(self.kept(), [])

    def test_distant_fragment_is_not_connected(self):
        self.shout()
        self.fragment(gap=1.5)
        self.assertEqual(self.kept(), [0])

    def test_no_inference_without_acoustic_support(self):
        for change in (dict(speech=.7), dict(jumps=12), dict(pitch_range_semitones=9.), dict(rms_active_db=-30.),
                       dict(tone_run_s=.1), dict(voiced_fraction=.1), dict(duration=2.)):
            with self.subTest(change=change):
                self.setUp()
                self.shout(**change)
                self.fragment()
                self.assertEqual(self.kept(mix_events=self.fail), [])

    def test_no_inference_when_the_voice_is_well_above_the_music(self):
        self.shout()
        for bed in (0., .001, .03):
            with self.subTest(bed=bed):
                self.evidence[0].pop('song_bed_db', None)
                self.assertEqual(self.kept(mix_events=self.fail, bed=bed), [])

    def test_missing_or_weak_mix_evidence(self):
        self.shout()
        for rows in (None, [], [SONG], [None, None], [{}, {}], [SONG, None], [{'Music': .8}]*2,
                     [{'Music': .8, 'Rock music': .5, 'Drum': .02}]*2,
                     [{'Music': .35, 'Speech': .02, 'Singing': .1}]*2,
                     [{'Music': .7, 'Speech': .25, 'Singing': .06}]*2,
                     [{'Music': .7, 'Speech': .1, 'Singing': .01}]*2):
            with self.subTest(rows=rows):
                self.assertEqual(self.kept(mix_events=lambda spans: rows), [])

    def test_speech_below_the_returned_labels(self):
        self.shout({'Music': .8, 'Rock music': .5, 'Singing': .05, 'Drum': .02})
        self.assertEqual(self.kept(), [0])

    def test_one_bounded_batch(self):
        for _ in range(10):
            self.shout()
        self.assertEqual(self.kept(), list(range(6)))
        self.assertEqual([len(spans) for spans in self.batches], [12])

    def test_song_label_elsewhere_in_the_window(self):
        self.shout(gap=0)
        self.cues[0].update(unclear=True, nonverbal='singing_label')
        self.shout(gap=5)
        self.shout(TALK, gap=5)
        self.assertEqual(self.kept(), [1])


if __name__ == '__main__':
    unittest.main()
