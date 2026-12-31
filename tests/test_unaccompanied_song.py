"""A solo singer without accompaniment stays original; nearby dialogue does not."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases

# Speech, Male singing, tone share, tone run, longest held note
SUNG = (.179, .107, .42, .70, .72)
WEAK = (.432, .008, .58, .45, .62)
AGAIN = (.202, .082, .70, .75, .38)
SPEECHLIKE = (.555, .006, .37, .5, .28)
STEADY = (.434, .011, .73, .4, .28)
REPLY = (.3, 0., 0., 0., 0.)
LABEL = (.089, .2, 1., .8, .74)
DIALOGUE = (.8, .005, .3, .15, .1)
SHOUT = (.5, .005, .5, .5, .74)


class UnaccompaniedSong(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence = [], {}
        self.time = 0.

    def add(self, row, *, duration=2., gap=.5, anchor=None):
        speech, song, share, run, held = row
        i = len(self.cues)
        start = self.time + gap
        self.time = start + duration
        cue = dict(id=i, start=start, end=self.time, text='слова', language='ru')
        if anchor:
            cue.update(nonverbal=anchor, unclear=True)
        self.cues.append(cue)
        self.evidence[i] = dict(events={'Speech': speech, 'Male singing': song, 'Music': .02},
                                features=dict(rms_active_db=-28., f0_median_hz=220., voiced_fraction=.6,
                                              tone_share=share, tone_run_s=run, longest_held_note_s=held))
        return cue

    def label(self):
        cue = self.add(LABEL, anchor='singing_label')
        self.evidence[cue['id']]['events']['Music'] = .199
        return cue

    def song(self, *, third=SPEECHLIKE, pause=3.):
        self.add(SUNG)
        self.add(WEAK)
        self.add(AGAIN, gap=pause)
        self.add(third)
        self.add(STEADY)
        self.add(REPLY, duration=.3)
        self.label()

    def kept(self):
        bed = np.zeros((round(1000*(self.time+2)), 2), dtype='float32')
        protect_song_phrases(self.cues, self.evidence, background=bed, rate=1000)
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_solo_verse_before_confirmed_label(self):
        self.song()
        self.assertEqual(self.kept(), [0, 1, 2, 3, 4])
        for i in range(5):
            self.assertTrue(self.cues[i]['unclear'])
            self.assertEqual(self.evidence[i]['song_rule'], 'melodic_chain')
        self.assertFalse(self.cues[5].get('unclear'))
        self.assertEqual(self.cues[6]['nonverbal'], 'singing_label')

    def test_solo_verse_after_confirmed_label(self):
        self.label()
        self.add(REPLY, duration=.3)
        for row in (STEADY, SPEECHLIKE, AGAIN, WEAK, SUNG):
            self.add(row)
        self.add(DIALOGUE)
        self.assertEqual(self.kept(), [2, 3, 4, 5, 6])

    def test_works_without_a_background_stem(self):
        self.song()
        protect_song_phrases(self.cues, self.evidence)
        self.assertEqual(self.evidence[0]['song_rule'], 'melodic_chain')

    def test_no_confirmed_label(self):
        for row in (SUNG, WEAK, AGAIN, SPEECHLIKE, STEADY):
            self.add(row)
        self.assertEqual(self.kept(), [])

    def test_held_note_is_not_a_confirmed_label(self):
        self.song()
        self.cues[6]['nonverbal'] = 'singing_held_note'
        self.assertEqual(self.kept(), [])

    def test_dialogue_breaks_the_chain(self):
        self.song(third=DIALOGUE)
        self.assertEqual(self.kept(), [])

    def test_dialogue_before_the_verse_is_dubbed(self):
        self.add(DIALOGUE)
        self.add(SHOUT)
        self.song()
        self.assertEqual(self.kept(), [2, 3, 4, 5, 6])

    def test_raised_voice_beside_a_song(self):
        self.add(SHOUT)
        self.label()
        self.add(SHOUT)
        self.assertEqual(self.kept(), [])

    def test_one_sung_line_is_not_a_recurrence(self):
        self.add(AGAIN)
        self.add(SPEECHLIKE)
        self.label()
        self.assertEqual(self.kept(), [])

    def test_long_run_of_speechlike_lines(self):
        self.add(SUNG)
        self.add(AGAIN)
        for _ in range(3):
            self.add(STEADY)
        self.label()
        self.assertEqual(self.kept(), [])

    def test_full_reply_is_not_skipped(self):
        self.song()
        self.cues[5]['start'] -= .45
        self.assertEqual(self.kept(), [])

    def test_long_pause_ends_the_song(self):
        self.song(pause=5.)
        self.assertEqual(self.kept(), [])

    def test_missing_evidence_is_a_barrier(self):
        for field in ('events', 'features'):
            with self.subTest(field=field):
                self.setUp()
                self.song()
                self.evidence[3].pop(field)
                self.assertEqual(self.kept(), [])


if __name__ == '__main__':
    unittest.main()
