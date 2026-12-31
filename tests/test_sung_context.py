"""Doubtful lines the mix left open are heard once more, in a slice with the confirmed singing around them."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases
from relay.sung_passage import bridge_lines, context_spans

ORIGIN, RATE, LENGTH = 100., 1000, 36
LABEL, MORE = 'singing_label', 'singing_continuation'
# Verdict, duration, gap before, tone share, longest note, speech and singing of the isolated voice.
SONG = [(LABEL, 1.9, 0., .55, .58, .044, .1),
        (None, 1.7, 2.1, .32, .5, .231, .069),
        (None, 2.3, 1.9, .41, .78, .162, .023),
        (None, .4, .5, .71, .18, .086, .129),
        (LABEL, .8, 1., 1., .44, .092, .155),
        (None, 2.6, 1.8, .59, .22, .439, 0.),
        (MORE, .5, 1.4, .88, .1, .155, .098),
        (MORE, 1., 1.2, .78, .22, .045, .068),
        (None, 2.4, 1.1, .72, .32, .553, 0.),
        (MORE, 2.4, 1.2, .68, .2, .207, .072)]
# Music, speech and singing of the original mix. The two open lines were measured, the slices are made up.
OPEN = [(.370, .295, .006), (.449, .341, .021)]
SUNG = (.6, .2, .04)


class SungContext(unittest.TestCase):
    def setUp(self):
        self.batches, self.cues, self.evidence = [], [], {}
        end = ORIGIN
        for i, (verdict, duration, gap, share, note, speech, singing) in enumerate(SONG):
            start, end = end+gap, end+gap+duration
            self.cues.append(dict(id=i, start=start, end=end, text='line %d' % i, language='it', speaker=None,
                                  words=[], **(dict(unclear=True, nonverbal=verdict) if verdict else {})))
            self.evidence[i] = dict(
                events={'Speech': speech, 'Music': .04, 'Singing': singing},
                features=dict(rms_active_db=-13.7, voiced_fraction=.4, pitch_range_semitones=10., f0_median_hz=220.,
                              longest_held_note_s=note, tone_share=share, tone_run_s=.15, jumps=5))

    def kept(self, alone, together):
        """Undecided lines kept as singing. The first batch hears each line `alone`; None is a failed check."""
        undecided = [i for i, c in enumerate(self.cues) if not c.get('unclear')]
        answers = [alone, together]

        def mix_events(spans):
            self.batches.append(spans)
            rows = answers[len(self.batches)-1]
            if rows is None:
                raise RuntimeError('no model')
            return [dict(zip(('Music', 'Speech', 'Singing'), row)) for row in rows]
        protect_song_phrases(self.cues, self.evidence, background=np.full((LENGTH*RATE, 2), .001, dtype='float32'),
                             rate=RATE, origin=ORIGIN, mix_events=mix_events)
        return [i for i in undecided if self.cues[i].get('nonverbal') == MORE]

    def selected(self, scores=None, length=LENGTH):
        """The slices to hear, once lines 1 to 3 are confirmed as held notes."""
        for i in (1, 2, 3):
            if self.cues[i].get('spoken') is None:
                self.cues[i].update(unclear=True, nonverbal=MORE)
        scores = scores or dict(zip((5, 8), OPEN))
        for i, row in scores.items():
            self.evidence[i]['song_bridge_scores'] = list(row)
        return context_spans(self.cues, self.evidence, list(scores), ORIGIN, length)

    def shift(self, first, seconds):
        for cue in self.cues[first:]:
            cue['start'] += seconds
            cue['end'] += seconds

    def test_open_lines_inside_a_song(self):
        self.assertEqual(self.kept(OPEN, [SUNG, SUNG]), [1, 2, 3, 5, 8])
        self.assertEqual([len(spans) for spans in self.batches], [2, 2])
        for i, (start, end) in zip((5, 8), self.batches[1]):
            self.assertAlmostEqual(end-start, 6)
            self.assertLessEqual(start, self.cues[i]['start']-ORIGIN)
            self.assertGreaterEqual(end, self.cues[i]['end']-ORIGIN)
            self.assertEqual(self.evidence[i]['song_rule'], 'line_within_song_in_mix')

    def test_each_slice_must_be_sung(self):
        for name, row in dict(speech=(.6, .4, .04), close=(.5, .35, .04), faint=(.45, .2, .04),
                              trace=(.6, .2, .01)).items():
            with self.subTest(slice=name):
                self.setUp()
                self.assertEqual(self.kept(OPEN, [row, SUNG]), [1, 2, 3, 8])

    def test_failed_second_check_dubs_normally(self):
        for together in (None, []):
            with self.subTest(together=together):
                self.setUp()
                self.assertEqual(self.kept(OPEN, together), [1, 2, 3])

    def test_line_that_sounds_spoken_is_not_heard_again(self):
        for row in ((.30, .52, .02), (.48, .49, .01), (.69, .30, 0.), (.6, .4, .05)):
            with self.subTest(alone=row):
                self.setUp()
                self.assertEqual(self.kept([row, row], None), [1, 2, 3])
                self.assertEqual(len(self.batches), 1)

    def test_selection(self):
        self.assertEqual(list(self.selected()), [5, 8])

    def test_spoken_line_ends_the_passage(self):
        # Too little singing is left after it to support line 8.
        self.assertEqual(list(self.selected({5: (.4, .5, .02), 8: OPEN[1]})), [])
        self.setUp()
        self.cues[3]['spoken'] = True
        self.assertEqual(list(self.selected()), [])

    def test_inferred_singing_alone_is_not_enough(self):
        for i in (0, 4):
            self.cues[i]['nonverbal'] = MORE
        self.assertEqual(list(self.selected()), [])

    def test_two_open_lines_in_a_row_are_dubbed(self):
        del self.cues[7]['unclear'], self.cues[7]['nonverbal']
        self.assertEqual(list(self.selected({5: OPEN[0], 7: OPEN[1], 8: OPEN[1]})), [5])

    def test_line_must_fill_a_third_to_two_thirds_of_its_slice(self):
        self.cues[5]['end'] -= .7
        self.assertEqual(list(self.selected()), [8])
        self.setUp()
        self.shift(9, 2)
        self.cues[8]['end'] += 1.9
        self.assertEqual(list(self.selected()), [5])

    def test_long_rest_ends_the_passage(self):
        self.shift(5, 3)
        self.assertEqual(list(self.selected()), [])

    def test_slice_stays_inside_the_passage_and_the_audio(self):
        # Without line 9's last part the slice moves back, but still holds the whole line.
        start, end = self.selected(length=25)[8]
        self.assertAlmostEqual(start, 19)
        self.assertAlmostEqual(end, 25)
        self.setUp()
        self.assertEqual(list(self.selected(length=24)), [5])

    def test_dialogue_at_the_edges_is_left_alone(self):
        # As melodic as line 8, but no singing follows. The slice of line 8 must not reach it either.
        self.cues[9]['end'] = 126.
        self.cues.append(dict(self.cues[8], id=10, start=126.2, end=128.6))
        self.evidence[10] = dict(self.evidence[8])
        spans = self.selected()
        self.assertEqual(bridge_lines(self.cues, self.evidence), ([], [5, 8]))
        self.assertEqual(list(spans), [5, 8])
        self.assertAlmostEqual(spans[8][1], 26)


if __name__ == '__main__':
    unittest.main()
