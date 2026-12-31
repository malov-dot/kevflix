"""Repeated verses of a solo singer stay original; repeated speech does not."""
import unittest

from relay.actor_pipeline import protect_song_phrases

# Speech, Male singing, tone share, tone run
PLAIN = (.64, .005, .45, .45)
HELD = (.5, .005, .72, .8)
LABEL = (.2, .3, .7, .7)
RECORD = (.3, .13, .5, .3)
SPOKEN = (.85, .005, .25, .15)
OVER_CHOIR = (.55, .2, .7, .7)

A = 'amber lantern drifting'
A2 = 'amber candle drifting'
B = 'silver harbor sleeping'
C = 'gently carry every weary sailor toward another morning'
REMARK = 'no the second word is candle'
SENTENCE = 'we should leave before it rains'


class RecurrentVerse(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence = [], {}
        self.time = 0.

    def add(self, text, row, *, step=.5, gap=.5, label=False):
        speech, song, share, run = row
        i, start, words = len(self.cues), self.time + gap, text.split()
        self.time = start + step*len(words)
        cue = dict(id=i, start=start, end=self.time, text=text, language='ru',
                   words=[dict(text=w, start=start+step*n, end=start+step*(n+1)) for n,w in enumerate(words)])
        if label:
            cue.update(nonverbal='singing_label', unclear=True)
        self.cues.append(cue)
        # The held note is too short for melodic_chain, so only the new rule can act.
        self.evidence[i] = dict(events={'Speech': speech, 'Male singing': song, 'Music': .02},
                                features=dict(rms_active_db=-28., f0_median_hz=140., voiced_fraction=.6,
                                              tone_share=share, tone_run_s=run, longest_held_note_s=.2))
        return i

    def song(self, *, held=HELD, record=RECORD, remark=REMARK, label=True):
        self.add(A, held)
        self.add(B, PLAIN)
        self.add(C, LABEL if label else HELD, label=label)
        self.add(f'{A} {B}', PLAIN)
        self.add(remark, SPOKEN)
        self.add(A2, held)
        self.add(B, PLAIN)
        self.add(C, PLAIN)
        self.add(A2, record)
        self.add(B, record)

    SUNG = [0, 1, 3, 5, 6, 7, 8, 9]

    def kept(self):
        protect_song_phrases(self.cues, self.evidence)
        return [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation']

    def test_verse_recurs_around_a_spoken_correction(self):
        self.song()
        self.assertEqual(self.kept(), self.SUNG)
        for i in self.SUNG:
            self.assertTrue(self.cues[i]['unclear'])
            self.assertEqual(self.evidence[i]['song_rule'], 'recurrent_verse')
        self.assertFalse(self.cues[4].get('unclear'))
        self.assertEqual(self.cues[2]['nonverbal'], 'singing_label')

    def test_correction_quoting_the_whole_line(self):
        self.song(remark=A2)
        self.assertEqual(self.kept(), self.SUNG)

    def test_no_confirmed_label(self):
        self.song(label=False)
        self.assertEqual(self.kept(), [])

    def test_label_must_recur_itself(self):
        self.song(label=False)
        self.add('nobody ever hears this verse twice', LABEL, label=True)
        self.assertEqual(self.kept(), [])

    def test_no_held_notes(self):
        self.song(held=PLAIN, record=PLAIN)
        self.assertEqual(self.kept(), [])

    def test_one_repeated_line_is_not_a_verse(self):
        self.add(C, LABEL, label=True)
        for _ in range(3):
            self.add(C, HELD)
        self.assertEqual(self.kept(), [])

    def test_repeated_conversation_beside_a_song(self):
        self.song()
        for row in (SPOKEN, SPOKEN, PLAIN, PLAIN):
            self.add(SENTENCE, row)
        self.assertEqual(self.kept(), self.SUNG)

    def test_spoken_echo(self):
        self.song()
        self.add(f'{A} {B}', SPOKEN)
        self.assertEqual(self.kept(), self.SUNG)

    def test_fast_echo_with_a_steady_voice(self):
        self.song()
        self.add(f'{A} {B}', PLAIN, step=.2)
        self.assertEqual(self.kept(), self.SUNG)

    def test_quoted_lyric_inside_a_sentence(self):
        self.song()
        self.add('why does everyone always sing amber lantern drifting silver harbor', PLAIN)
        self.assertEqual(self.kept(), self.SUNG)

    def test_talking_over_the_song(self):
        self.song()
        self.add('please close that window before everyone gets cold', OVER_CHOIR)
        self.add(C, OVER_CHOIR)
        self.assertEqual(self.kept(), self.SUNG)

    def test_crowd_chant(self):
        slogan = 'forward together brothers'
        for label in (False, True):
            with self.subTest(label=label):
                self.setUp()
                self.add(slogan, LABEL if label else HELD, label=label)
                for _ in range(5):
                    self.add(slogan, HELD)
                self.assertEqual(self.kept(), [])

    def test_repeated_list_beside_a_label(self):
        self.add(C, LABEL, label=True)
        for _ in range(3):
            self.add('apples pears plums', HELD)
            self.add('cherries grapes melons lemons figs', HELD)
        self.assertEqual(self.kept(), [])

    def test_line_without_evidence_is_not_claimed(self):
        for field in ('events', 'features'):
            with self.subTest(field=field):
                self.setUp()
                self.song()
                self.evidence[6].pop(field)
                kept = self.kept()
                self.assertNotIn(6, kept)
                self.assertIn(7, kept)

    def test_words_without_timing(self):
        self.song()
        for cue in self.cues:
            for word in cue['words']:
                word['start'] = None
        self.assertEqual(self.kept(), [])


if __name__ == '__main__':
    unittest.main()
