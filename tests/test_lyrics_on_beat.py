"""Lyrics that score like speech over music need a beat and sung neighbours. Clear dialogue stays dubbed."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases
from relay.chorus import chanted_words, steady_beat


def mix(music, speech, singing, rock, punk):
    return {'Music': music, 'Speech': speech, 'Singing': singing, 'Rock music': rock, 'Punk rock': punk}


LEAD = mix(.48, .33, .02, .01, .01), mix(.50, .35, .02, .02, .02)
SHORT = mix(.44, .18, .03, .04, .02)
NEXT = mix(.425, .128, .103, .024, .016)
DIALOGUE = mix(.502, .462, .011, 0., 0.)
REPLY = mix(.496, .325, .022, .02, 0.)
CHANT = {'Music': .45, 'Speech': .26, 'Chant': .035, 'Rock and roll': .036}


def pulse(seconds, beat):
    """A level bed, with a hit on every beat."""
    n = np.arange(round(1000*seconds))
    bed = np.where(n % round(1000*beat) < 50, .3, .1) if beat else np.full(len(n), .1)
    return np.stack([bed, bed], axis=1).astype('float32')


class LyricsOnBeat(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence, self.mix, self.time = [], {}, {}, 2.

    def add(self, duration, events, *mix, gap=.4, words=()):
        i, start = len(self.cues), self.time + gap
        self.time = start + duration
        self.cues.append(dict(id=i, start=start, end=self.time, text='слова песни', language='ru',
                              words=[dict(text=t, start=start+at) for t, at in words]))
        self.evidence[i] = dict(events=events, features=dict(
            rms_active_db=-13.7, voiced_fraction=.407, f0_median_hz=326.5, pitch_range_semitones=24.27,
            longest_held_note_s=.24, tone_share=.176, tone_run_s=.35, jumps=round(7.3*duration)))
        self.mix[i] = mix

    def shout(self, *mix, duration=8.24, **options):
        self.add(duration, {'Speech': .56, 'Music': .07, 'Singing': .02}, *mix, **options)

    def short(self, mix, duration=1., **options):
        self.add(duration, {'Speech': .39, 'Music': .29, 'Singing': .04}, mix, **options)

    def dialogue(self):
        # The hardest case: isolated, these voices sound just like the singer.
        self.shout(DIALOGUE, duration=3.4)
        self.short(REPLY, duration=1.4)

    def chant(self, step, mix=CHANT, cues=2, count=4):
        for _ in range(cues):
            self.add(count*step-.1, {'Speech': .36, 'Singing': .04, 'Music': .09}, mix, gap=.1,
                     words=[('Хой!', n*step) for n in range(count)])

    def classify(self, spans):
        self.assertLessEqual(len(spans), 12)
        rows = []
        for a, b in spans:
            cue = next(c for c in self.cues if c['start'] <= (a+b)/2 <= c['end'])
            mix = self.mix[cue['id']]
            rows.append(mix[int(((a+b)/2-cue['start']) / (cue['end']-cue['start']) * len(mix))])
        return rows

    def kept(self, beat=.5, mix_events=None):
        protect_song_phrases(self.cues, self.evidence, background=pulse(self.time+4, beat), rate=1000,
                             mix_events=mix_events or self.classify)
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_uncertain_lead_with_two_sung_lines(self):
        self.shout(*LEAD)
        self.short(SHORT)
        self.short(NEXT)
        self.assertEqual(self.kept(), [0, 1, 2])
        self.assertEqual(self.evidence[0]['song_rule'], 'lyrics_on_beat')

    def test_same_labels_without_a_beat(self):
        self.shout(*LEAD)
        self.short(SHORT)
        self.short(NEXT)
        self.assertEqual(self.kept(beat=None), [])

    def test_clear_dialogue_over_the_same_song(self):
        self.dialogue()
        self.shout(*LEAD)
        self.short(SHORT)
        self.short(NEXT)
        self.dialogue()
        self.assertEqual(self.kept(), [2, 3, 4])

    def test_dialogue_alone_over_the_song(self):
        self.dialogue()
        self.dialogue()
        self.assertEqual(self.kept(), [])

    def test_one_sung_line_is_not_enough(self):
        self.shout(*LEAD)
        self.short(SHORT)
        self.assertEqual(self.kept(), [])

    def test_dialogue_separates_the_lead_from_the_song(self):
        self.shout(*LEAD)
        self.dialogue()
        self.short(SHORT)
        self.short(NEXT)
        self.assertEqual(self.kept(), [])

    def test_uncertain_lead_must_be_sustained_and_close(self):
        for options in (dict(duration=4.), dict(gap=2.)):
            with self.subTest(options=options):
                self.setUp()
                self.shout(*LEAD, duration=options.get('duration', 8.24))
                self.short(SHORT, gap=options.get('gap', .4))
                self.short(NEXT)
                self.assertEqual(self.kept(), [])

    def test_half_spoken_lead(self):
        self.shout(LEAD[0], DIALOGUE)
        self.short(SHORT)
        self.short(NEXT)
        self.assertEqual(self.kept(), [])

    def test_word_chanted_on_the_beat(self):
        self.chant(.5)
        self.assertEqual(self.kept(), [0, 1])
        self.assertEqual(self.evidence[1]['song_rule'], 'lyrics_on_beat')

    def test_repeated_word_in_dialogue(self):
        self.chant(.5, REPLY)
        self.assertEqual(self.kept(), [])

    def test_no_inference_for_a_repeat_off_the_beat(self):
        for step, beat, cues, count in ((.37, .5, 2, 4), (.5, None, 2, 4), (.5, .5, 1, 3)):
            with self.subTest(step=step, beat=beat, count=count):
                self.setUp()
                self.chant(step, cues=cues, count=count)
                self.time += 4
                self.assertEqual(self.kept(beat, mix_events=self.fail), [])

    def test_chant_cue_with_other_words_is_not_listed(self):
        self.chant(.5)
        self.cues[1]['words'].append(dict(text='уходи', start=self.time))
        self.assertEqual([run for run, _ in chanted_words(self.cues)], [[0]])

    def test_beat_and_its_period(self):
        bed = pulse(16, .5)
        self.assertTrue(steady_beat(bed, 1000, 0., 4., 12.))
        self.assertTrue(steady_beat(bed, 1000, 0., 4., 12., .5))
        self.assertFalse(steady_beat(bed, 1000, 0., 4., 12., .37))
        self.assertFalse(steady_beat(bed[:5000], 1000, 0., 0., 5.))
        noise = np.random.default_rng(5).normal(0, .1, (16000, 2)).astype('float32')
        self.assertFalse(steady_beat(noise, 1000, 0., 4., 12.))


if __name__ == '__main__':
    unittest.main()
