"""A song whose isolated lines all sound like speech is found in the original mix, as one passage."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases

ORIGIN, RATE = 100., 1000
# Music, speech, singing and male singing in percent, per six seconds of the original mix.
SONG = dict(
    B=[(56,63,0,0), (46,58,0,0), (70,20,2,5), (58,8,2,1), (62,21,1,1), (59,54,0,0)],
    C=[(59,54,0,0), (56,54,1,3), (55,63,0,0), (54,51,0,1), (66,5,4,2), (59,11,2,0)],
    D=[(59,11,2,0), (61,52,0,0), (64,9,5,2), (65,51,0,1), (61,56,0,0), (56,29,1,0)],
    E=[(56,29,1,0), (59,40,0,0), (55,35,0,0), (54,18,1,0), (56,34,2,0), (61,32,1,1)])
CAFE = [(30,52,0,0), (33,50,0,0), (34,33,0,0), (69,50,0,0), (40,58,0,0), (62,64,0,0)]
TALK, SUNG = (59,54,0,0), (60,12,3,2)
LABELS = ('Music', 'Speech', 'Singing', 'Male singing')


class SungPassage(unittest.TestCase):
    def setUp(self):
        # Two lines in each of the six slices, so slice n holds lines 2n and 2n+1.
        self.batches = []
        self.cues = [dict(id=i, start=ORIGIN+3*i+.3, end=ORIGIN+3*i+2.7, text='line %d' % i, language='it',
                          speaker='A', words=[]) for i in range(12)]
        self.evidence = {i: dict(
            events={'Speech': .7, 'Music': .04, 'Singing': .01},
            features=dict(rms_active_db=-13.7, voiced_fraction=.4, pitch_range_semitones=10.,
                          longest_held_note_s=.2, tone_share=.45, tone_run_s=.2, jumps=5)) for i in range(12)}
        self.bed = np.full((36*RATE, 2), .1, dtype='float32')

    def plain(self, *indices):
        for i in indices:
            self.evidence[i]['features'].update(longest_held_note_s=.08, tone_share=.2)

    def kept(self, mix):
        def mix_events(spans):
            self.batches.append(spans)
            return [dict(zip(LABELS, (v/100 for v in mix[round(a/6)]))) for a,b in spans]
        protect_song_phrases(self.cues, self.evidence, background=self.bed, rate=RATE, origin=ORIGIN,
                             mix_events=mix if callable(mix) else mix_events)
        found = [i for i, row in self.evidence.items() if row.get('song_rule') == 'sung_passage_in_mix']
        self.assertEqual(found, [c['id'] for c in self.cues if c.get('nonverbal') == 'singing_continuation'])
        return found

    def test_measured_song(self):
        # Lines before the first and after the last singer stay dubbed.
        for name, lines in dict(B=range(4, 10), C=range(2, 12), D=range(12), E=range(12)).items():
            with self.subTest(window=name):
                self.setUp()
                self.assertEqual(self.kept(SONG[name]), list(lines))
                self.assertEqual(self.batches, [[[6.*n, 6.*n+6] for n in range(6)]])

    def test_talking_over_music(self):
        self.assertEqual(self.kept(CAFE), [])

    def test_score_without_a_singer(self):
        self.assertEqual(self.kept([(80,10,0,0)]*6), [])

    def test_trace_of_a_singer_is_not_enough(self):
        self.assertEqual(self.kept([(60,12,1,0)]*6), [])

    def test_too_few_confirmations(self):
        for mix in ([TALK, SUNG, TALK, TALK, TALK, TALK], [TALK, SUNG, SUNG, TALK, TALK, TALK],
                    [SUNG, TALK, TALK, TALK, TALK, SUNG]):
            with self.subTest(mix=mix):
                self.setUp()
                self.assertEqual(self.kept(mix), [])

    def test_plain_speech_is_never_measured(self):
        self.plain(*range(12))
        self.assertEqual(self.kept(self.fail), [])

    def test_music_must_not_stop(self):
        for n in (2, 5):
            self.bed[6*n*RATE:(6*n+3)*RATE] = 0
        self.assertEqual(self.kept(self.fail), [])

    def test_talk_around_the_song(self):
        self.plain(0, 1, 2, 3, 10, 11)
        self.assertEqual(self.kept([TALK, TALK, SUNG, SUNG, SUNG, TALK]), list(range(4, 10)))

    def test_remarks_inside_the_song(self):
        # Slice 1 sounds like speech: another voice or a line without a tone is dubbed.
        self.cues[2]['speaker'] = 'B'
        self.plain(3)
        self.assertEqual(self.kept(SONG['D']), [0, 1, *range(4, 12)])

    def test_line_without_a_tone_needs_singing_on_both_sides(self):
        self.plain(4, 6)
        self.assertEqual(self.kept(SONG['B']), [5, 6, 7, 8, 9])

    def test_uncertain_line_is_left_alone(self):
        self.cues[6]['unclear'] = True
        self.assertEqual(self.kept(SONG['E']), [i for i in range(12) if i != 6])
        self.assertNotIn('nonverbal', self.cues[6])

    def test_failed_mix_check_dubs_normally(self):
        def broken(spans):
            raise RuntimeError('no model')
        for check in (broken, lambda spans: [], lambda spans: [None]*len(spans)):
            self.setUp()
            self.assertEqual(self.kept(check), [])


if __name__ == '__main__':
    unittest.main()
