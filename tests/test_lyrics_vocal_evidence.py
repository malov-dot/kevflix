"""Music, a band and a beat never prove a singer. Without a vocal label or a usable mix check, the line is dubbed."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases
from relay.process import Cancelled
from relay.resource_budget import ResourceYield

SUNG = {'Music': .72, 'Rock music': .4, 'Speech': .08, 'Singing': .06}


class VocalEvidence(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence, self.mix, self.time = [], {}, {}, 2.

    def add(self, duration, events, mix, gap=.4, words=(), **features):
        i, start = len(self.cues), self.time + gap
        self.time = start + duration
        self.cues.append(dict(id=i, start=start, end=self.time, text='слова', language='ru',
                              words=[dict(text=t, start=start+at) for t, at in words]))
        self.evidence[i] = dict(events=events, features=dict(dict(
            rms_active_db=-13.7, voiced_fraction=.407, f0_median_hz=326.5, pitch_range_semitones=24.27,
            longest_held_note_s=.24, tone_share=.176, tone_run_s=.35, jumps=round(7.3*duration)), **features))
        self.mix[i] = mix

    def shout(self, mix):
        self.add(3.4, {'Speech': .56, 'Music': .07, 'Singing': .02}, mix)

    def argument(self, mix):
        self.shout(mix)
        self.shout(mix)

    def repeated_word(self, mix):
        self.add(1.9, {'Speech': .36, 'Singing': .04, 'Music': .09}, mix, words=[('Давай', n*.5) for n in range(4)])

    def called_name(self, mix):
        begin = self.time + 1
        for group in ([0, 1], [2], [6], [8, 9]):
            self.add((group[-1]-group[0])*.8 + .4, {'Speech': .36, 'Singing': .04, 'Music': .09}, mix,
                     gap=begin + group[0]*.8 - self.time, words=[('Анна!', (at-group[0])*.8) for at in group])

    def melodic_pair(self):
        for _ in range(2):
            self.add(1.2, {'Speech': .3, 'Singing': .02, 'Music': .05}, SUNG, tone_share=.4)

    def classify(self, spans):
        return [next(self.mix[c['id']] for c in self.cues if c['start'] <= (a+b)/2 <= c['end']) for a, b in spans]

    def kept(self, mix_events=None, origin=0., tail=4.):
        # A level bed with a hit every half second, on the film's clock.
        n = np.arange(round(1000*origin), round(1000*(self.time+tail)))
        bed = np.where(n % 500 < 50, .3, .1).astype('float32')
        protect_song_phrases(self.cues, self.evidence, background=np.stack([bed, bed], axis=1), rate=1000,
                             origin=origin, mix_events=mix_events or self.classify)
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_dialogue_over_rock_needs_a_singer_to_be_kept(self):
        for scene, mix, rule in (
                (self.argument, {'Music': .5, 'Speech': .28, 'Rock music': .03}, 'lyrics_on_beat'),
                (self.repeated_word, {'Music': .5, 'Speech': .2, 'Rock music': .05}, 'lyrics_on_beat'),
                (self.called_name, {'Music': .47, 'Speech': .2, 'Rock music': .05}, 'spaced_refrain'),
                (self.shout, {'Music': .8, 'Speech': .02, 'Rock music': .5, 'Shout': .04}, 'shouted_lyrics_in_mix')):
            for voice in (0., .029, .03):
                with self.subTest(scene=scene.__name__, voice=voice):
                    self.setUp()
                    scene(dict(mix, Singing=voice))
                    self.assertEqual(self.kept(), [c['id'] for c in self.cues] if voice >= .03 else [])
                    self.assertIn('song_mix_scores', self.evidence[0])      # the mix was asked
                    self.assertEqual(self.evidence[0].get('song_rule'), rule if voice >= .03 else None)

    def test_neighbour_without_a_usable_level(self):
        for level in (None, float('nan'), float('-inf'), 'absent'):
            with self.subTest(level=level):
                self.setUp()
                self.shout(SUNG)
                self.add(1., {'Speech': .39, 'Music': .29, 'Singing': .04}, SUNG, rms_active_db=level)
                if level == 'absent':
                    del self.evidence[1]['features']['rms_active_db']
                self.assertEqual(self.kept(), [0])

    def test_failed_mix_check_dubs_normally(self):
        for scene in (lambda: self.shout(SUNG), self.melodic_pair):
            for error in (RuntimeError, ValueError, TypeError, OSError, TimeoutError):
                with self.subTest(error=error.__name__):
                    self.setUp()
                    scene()

                    def broken(spans):
                        raise error('worker failed')
                    with self.assertLogs('relay.actor_pipeline', 'WARNING'):
                        self.assertEqual(self.kept(broken), [])
                    self.assertFalse(any(c.get('unclear') for c in self.cues))

    def test_cancellation_and_resource_holds_still_propagate(self):
        for base in (Cancelled, ResourceYield):
            class Stop(base):
                def __init__(self):
                    pass

            def stopped(spans):
                raise Stop()
            with self.subTest(base=base.__name__):
                self.setUp()
                self.shout(SUNG)
                with self.assertRaises(Stop):
                    self.kept(stopped)

    def test_out_of_range_scores_are_rejected(self):
        for scene, kept in ((lambda: self.shout(SUNG), [0]), (self.melodic_pair, [0, 1])):
            for change in ({}, {'Singing': 1.2}, {'Music': float('inf')}, {'Speech': -.1},
                           {'Speech': float('nan')}, {'Speech': None}):
                with self.subTest(kept=kept, change=change):
                    self.setUp()
                    scene()
                    self.assertEqual(self.kept(lambda spans: [dict(SUNG, **change)]*len(spans)),
                                     [] if change else kept)

    def test_cue_clipped_by_the_window_is_not_checked(self):
        for options in (dict(origin=3.), dict(tail=-1.)):
            with self.subTest(options=options):
                self.setUp()
                self.shout(SUNG)
                self.assertEqual(self.kept(self.fail, **options), [])


if __name__ == '__main__':
    unittest.main()
