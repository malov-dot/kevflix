"""Lyrics over a band whose beat cannot be measured need several agreeing cues. Dialogue stays dubbed."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases
from relay.chorus import chanted_words, spaced_words, steady_beat, struck_bed


def mix(music, speech, singing, rock):
    return {'Music': music, 'Speech': speech, 'Singing': singing, 'Rock music': rock}


LEAD = mix(.46, .31, .02, .01), mix(.52, .37, .02, .01)
NEAR = mix(.47, .2, .03, .05)
LAST = mix(.45, .15, .13, .03)
DIALOGUE = mix(.5, .46, .01, .03)
SPACED = [0, 1], [2], [6], [8, 9]


def drifting(seconds):
    """A band that slows down with every hit, so no beat repeats."""
    bed, at, gap = np.full(round(1000*seconds), .1), 0, 550
    while at < len(bed):
        bed[at:at+50] = .3
        at, gap = at+gap, gap+30
    return np.stack([bed, bed], axis=1).astype('float32')


def level(seconds):
    return np.full((round(1000*seconds), 2), .1, dtype='float32')


class LyricsOffBeat(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence, self.mix, self.batches, self.time = [], {}, {}, [], 2.

    def add(self, duration, events, *mix, gap=.4, words=()):
        i, start = len(self.cues), self.time + gap
        self.time = start + duration
        self.cues.append(dict(id=i, start=start, end=self.time, text='слова песни', language='ru',
                              words=[dict(text=t, start=start+at) for t, at in words]))
        self.evidence[i] = dict(events=events, features=dict(
            rms_active_db=-13.7, voiced_fraction=.407, f0_median_hz=326.5, pitch_range_semitones=24.27,
            longest_held_note_s=.24, tone_share=.176, tone_run_s=.35, jumps=round(7.3*duration)))
        self.mix[i] = mix

    def verse(self, lead=LEAD, near=NEAR, last=LAST, gap=1.7):
        self.add(8.24, {'Speech': .56, 'Music': .07, 'Singing': .02}, *lead)
        for row, pause in ((near, .4), (last, gap)):
            if row:
                self.add(1., {'Speech': .39, 'Music': .29, 'Singing': .04}, row, gap=pause)

    def refrain(self, *rows, beats=SPACED, step=.8):
        begin = self.time + 1
        for n, group in enumerate(beats):
            self.add((group[-1]-group[0])*step + .4, {'Speech': .36, 'Singing': .04, 'Music': .09},
                     rows[n] if n < len(rows) else NEAR, gap=begin + group[0]*step - self.time,
                     words=[('Эй!', (at-group[0])*step) for at in group])

    def classify(self, spans):
        self.batches.append(spans)
        rows = []
        for a, b in spans:
            cue = next(c for c in self.cues if c['start'] <= (a+b)/2 <= c['end'])
            mix = self.mix[cue['id']]
            rows.append(mix[int(((a+b)/2-cue['start']) / (cue['end']-cue['start']) * len(mix))])
        return rows

    def kept(self, bed=drifting, mix_events=None):
        protect_song_phrases(self.cues, self.evidence, background=bed(self.time+4), rate=1000,
                             mix_events=mix_events or self.classify)
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_drifting_band_has_attacks_but_no_beat(self):
        self.assertFalse(steady_beat(drifting(19), 1000, 0., 2.4, 10.64))
        self.assertTrue(struck_bed(drifting(19), 1000, 0., 2.4, 10.64))
        self.assertFalse(struck_bed(level(19), 1000, 0., 2.4, 10.64))
        self.assertFalse(struck_bed(None, 1000, 0., 2.4, 10.64))

    def test_uncertain_lead_before_two_lines_with_the_band(self):
        self.verse()
        self.assertEqual(self.kept(), [0, 1, 2])
        self.assertEqual(self.evidence[0]['song_rule'], 'lyrics_with_band')

    def test_same_lines_over_a_level_bed(self):
        self.verse()
        self.assertEqual(self.kept(bed=level), [])

    def test_any_missing_corroboration(self):
        for change in (dict(near=mix(.47, .2, .04, 0.)), dict(last=mix(.45, .15, .13, 0.)),
                       dict(last=mix(.45, .15, .04, .03)), dict(near=DIALOGUE), dict(last=DIALOGUE),
                       dict(last=None), dict(lead=(LEAD[0], DIALOGUE)), dict(gap=3.)):
            with self.subTest(change=change):
                self.setUp()
                self.verse(**change)
                self.assertEqual(self.kept(), [])

    def test_one_bounded_batch(self):
        for _ in range(5):
            self.verse()
        self.kept()
        self.assertEqual(len(self.batches), 1)
        self.assertLessEqual(len(self.batches[0]), 12)

    def test_word_repeated_with_rests(self):
        self.refrain()
        self.assertEqual(self.kept(), [0, 1, 2, 3])
        self.assertEqual(self.evidence[2]['song_rule'], 'spaced_refrain')

    def test_spaced_word_needs_music_in_every_cue(self):
        for rows in ((DIALOGUE,)*4, (NEAR, NEAR, DIALOGUE, NEAR), (NEAR, NEAR, NEAR, mix(.47, .2, .01, 0.))):
            with self.subTest(rows=rows):
                self.setUp()
                self.refrain(*rows)
                self.assertEqual(self.kept(), [])

    def test_no_inference_for_a_spaced_word_over_a_level_bed(self):
        self.refrain()
        self.assertEqual(self.kept(bed=level, mix_events=self.fail), [])

    def test_spacing(self):
        for beats, found in ((SPACED, [[0, 1, 2, 3]]),
                             (([0, 1.05], [2], [6.04], [7.98, 9]), [[0, 1, 2, 3]]),
                             (([0, 1], [2.4], [5.5], [7.1, 8.4]), []),
                             (([0, 1], [3], [6], [8, 10]), []),
                             (([0, 1, 2], [6, 7]), []),
                             (([0, 1], [2], [4]), [])):
            with self.subTest(beats=beats):
                self.setUp()
                self.refrain(beats=beats)
                self.assertEqual(list(spaced_words(self.cues)), found)
                self.assertEqual(list(chanted_words(self.cues)), [])

    def test_another_word_between_the_repeats(self):
        self.refrain()
        self.cues[1]['words'].append(dict(text='уходи', start=self.cues[1]['end']))
        self.assertEqual(list(spaced_words(self.cues)), [])


if __name__ == '__main__':
    unittest.main()
