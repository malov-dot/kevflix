"""Four or more soft or rapped lines in a row are one song only if the original mix says so for every line."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases

# Music, speech and singing in percent, measured in the original mix.
SONGS = (((45, 13, 4), (52, 6, 4), (52, 18, 2), (45, 8, 4)),
         ((46, 6, 3), (56, 9, 4), (48, 10, 4), (48, 8, 3)))
SONG = SONGS[1]
TALK = (48, 49, 0)


class SongChainInMix(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence, self.mix, self.batches, self.time = [], {}, {}, [], 2.

    def add(self, *mix, hint=True, duration=2., gap=.4):
        i, start = len(self.cues), self.time + gap
        self.time = start + duration
        self.cues.append(dict(id=i, start=start, end=self.time, text='слова песни', language='ru', words=[]))
        self.evidence[i] = dict(
            events={'Speech': .5, 'Music': .12, 'Singing': .04} if hint else {'Speech': .56, 'Music': .03},
            features=dict(rms_active_db=-13.7, voiced_fraction=.4, pitch_range_semitones=10.,
                          longest_held_note_s=.1, tone_share=.17, tone_run_s=.15, jumps=5))
        self.mix[i] = mix

    def song(self, lines=SONG, **options):
        for line in lines:
            self.add(line, **options)

    def classify(self, spans):
        self.batches.append(spans)
        rows = []
        for a, b in spans:
            cue = next(c for c in self.cues if c['start'] <= (a+b)/2 <= c['end'])
            mix = self.mix[cue['id']]
            part = int(((a+b)/2-cue['start']) / (cue['end']-cue['start']) * len(mix))
            rows.append(dict(zip(('Music', 'Speech', 'Singing'), (v/100 for v in mix[part]))))
        return rows

    def bed(self):
        return np.full((round(1000*(self.time+4)), 2), .1, dtype='float32')

    def kept(self, background=None, mix_events=None):
        protect_song_phrases(self.cues, self.evidence, background=self.bed() if background is None else background,
                             rate=1000, mix_events=mix_events or self.classify)
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_measured_songs_in_one_batch(self):
        for lines in SONGS:
            with self.subTest(lines=lines):
                self.setUp()
                self.song(lines)
                self.assertEqual(self.kept(), [0, 1, 2, 3])
                self.assertEqual(self.evidence[0]['song_rule'], 'song_chain_in_mix')
                self.assertEqual([len(spans) for spans in self.batches], [4])
                # The measurements include 250 ms on each side.
                np.testing.assert_allclose(self.batches[0][0], [self.cues[0]['start']-.25, self.cues[0]['end']+.25])

    def test_spoken_introduction_stays_dubbed(self):
        self.add(TALK, hint=False)
        self.song()
        self.add(TALK, hint=False)
        self.assertEqual(self.kept(), [1, 2, 3, 4])

    def test_one_spoken_line_rejects_the_chain(self):
        # Isolated, this speaker sounds just like the singer.
        for at in range(5):
            with self.subTest(at=at):
                self.setUp()
                self.song([*SONG[:at], TALK, *SONG[at:]])
                self.assertEqual(self.kept(), [])

    def test_half_spoken_line_rejects_the_chain(self):
        self.song()
        self.add(SONG[0], TALK, duration=7.)
        self.assertEqual(self.kept(), [])

    def test_every_line_is_within_the_measured_limits(self):
        for line in ((40, 8, 4), (48, 22, 4), (48, 8, 0)):
            with self.subTest(line=line):
                self.setUp()
                self.song([*SONG, line])
                self.assertEqual(self.kept(), [])

    def test_several_lines_must_be_clearly_sung(self):
        self.song([(48, 8, 2), (48, 8, 2), (48, 8, 4), (48, 8, 4)])
        self.assertEqual(self.kept(), [])

    def test_soft_line_between_hints_is_judged_too(self):
        self.song(SONG[:3])
        self.add(SONG[3], hint=False)
        self.add(SONG[0])
        self.assertEqual(self.kept(), [0, 1, 2, 3, 4])

    def test_no_batch_without_enough_hints(self):
        for hints in ((0, 0, 0, 0, 0), (1, 1, 0, 1, 1), (1, 1, 1), (0, 1, 1, 1, 0)):
            with self.subTest(hints=hints):
                self.setUp()
                for hint in hints:
                    self.add(SONG[0], hint=bool(hint))
                self.assertEqual(self.kept(mix_events=self.fail), [])

    def test_no_batch_without_continuous_music(self):
        self.song(gap=1.)
        self.assertEqual(self.kept(self.bed()*0, self.fail), [])
        stopped = self.bed()
        stopped[round(1000*self.cues[1]['end']):round(1000*self.cues[2]['start'])] = 0
        for cue in self.cues:
            self.evidence[cue['id']].pop('song_bed_db', None)
        self.assertEqual(self.kept(stopped, self.fail), [])

    def test_no_batch_across_a_long_rest(self):
        self.song(SONG[:2])
        self.song(SONG[2:], gap=3.)
        self.assertEqual(self.kept(mix_events=self.fail), [])

    def test_only_measured_lines_are_kept(self):
        for count, duration, kept in ((14, 2., 12), (8, 7., 6)):
            with self.subTest(duration=duration):
                self.setUp()
                self.song([SONG[1]]*count, duration=duration)
                self.assertEqual(self.kept(), list(range(kept)))
                self.assertEqual([len(spans) for spans in self.batches], [12])

    def test_failed_check_keeps_nothing(self):
        self.song()
        self.assertEqual(self.kept(mix_events=lambda spans: []), [])


if __name__ == '__main__':
    unittest.main()
