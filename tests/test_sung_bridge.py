"""Undecided lines enclosed by confirmed singing: held notes are kept, doubtful ones need a singer in the mix."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases
from relay.sung_passage import bridge_lines

ORIGIN, RATE = 100., 1000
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
SUNG = dict(Music=.6, Speech=.1, Singing=.05)


class SungBridge(unittest.TestCase):
    def setUp(self):
        self.batches, self.cues, self.evidence = [], [], {}
        end = ORIGIN
        for i, (verdict, duration, gap, share, note, speech, singing) in enumerate(SONG):
            start, end = end+gap, end+gap+duration
            self.cues.append(dict(id=i, start=start, end=end, text='line %d' % i, language='it', speaker='S%d' % i,
                                  words=[], **(dict(unclear=True, nonverbal=verdict) if verdict else {})))
            self.evidence[i] = dict(
                events={'Speech': speech, 'Music': .04, 'Singing': singing},
                features=dict(rms_active_db=-13.7, voiced_fraction=.4, pitch_range_semitones=10., f0_median_hz=220.,
                              longest_held_note_s=note, tone_share=share, tone_run_s=.15, jumps=5))
        self.bed = np.full((36*RATE, 2), .001, dtype='float32')     # too faint for any rule about accompaniment

    def spoken(self, i):
        self.evidence[i]['events'].update(Speech=.8, Singing=0.)
        self.evidence[i]['features'].update(longest_held_note_s=.08, tone_share=.2)

    def kept(self, mix):
        """Undecided lines kept as singing. `mix` has the labels of each measured line, or is the check itself."""
        undecided = [i for i, c in enumerate(self.cues) if not c.get('unclear')]

        def mix_events(spans):
            self.batches.append(spans)
            return mix
        protect_song_phrases(self.cues, self.evidence, background=self.bed, rate=RATE, origin=ORIGIN,
                             mix_events=mix if callable(mix) else mix_events)
        return [i for i in undecided if self.cues[i].get('nonverbal') == MORE]

    def test_measured_song(self):
        self.assertEqual(self.kept([SUNG, SUNG]), [1, 2, 3, 5, 8])
        # One batch with the two doubtful lines, each on its own audio.
        self.assertEqual(self.batches, [[[self.cues[i]['start']-ORIGIN, self.cues[i]['end']-ORIGIN] for i in (5, 8)]])
        self.assertEqual({i: self.evidence[i]['song_rule'] for i in (1, 2, 3, 5, 8)},
                         {**dict.fromkeys((1, 2, 3), 'held_note_between_singing'),
                          **dict.fromkeys((5, 8), 'line_between_singing_in_mix')})

    def test_doubtful_line_needs_its_own_singer(self):
        for name, row in dict(no_singer=dict(Music=.6, Speech=.1, Singing=0.), speech=dict(Music=.6, Speech=.4, Singing=.05),
                              no_music=dict(Music=.3, Speech=.1, Singing=.05), choir=dict(Music=.6, Speech=.1, Choir=.3),
                              unusable=None).items():
            with self.subTest(mix=name):
                self.setUp()
                self.assertEqual(self.kept([row, SUNG]), [1, 2, 3, 8])

    def test_failed_mix_check_keeps_only_held_notes(self):
        def broken(spans):
            raise RuntimeError('no model')
        for check in (broken, lambda spans: []):
            self.setUp()
            self.assertEqual(self.kept(check), [1, 2, 3])

    def test_spoken_dialogue_is_never_measured(self):
        for i in (5, 8):
            self.spoken(i)
        self.assertEqual(self.kept(self.fail), [1, 2, 3])

    def test_selection(self):
        self.assertEqual(bridge_lines(self.cues, self.evidence), ([1, 2, 3], [5, 8]))

    def test_short_clear_speech_ends_the_stretch(self):
        self.spoken(3)
        self.assertEqual(bridge_lines(self.cues, self.evidence), ([], [5, 8]))

    def test_short_doubtful_line_is_dubbed(self):
        self.cues[5]['start'] = self.cues[5]['end']-.8
        self.cues[4]['end'] += 1.5      # keeps the rest between them short enough
        self.assertEqual(bridge_lines(self.cues, self.evidence), ([1, 2, 3], [8]))

    def test_inferred_singing_does_not_confirm_a_held_note(self):
        self.cues[0]['nonverbal'] = MORE
        self.assertEqual(bridge_lines(self.cues, self.evidence), ([], [1, 2, 5, 8]))

    def test_singing_on_one_side_is_not_enough(self):
        for i in (0, 9):
            del self.cues[i]['unclear'], self.cues[i]['nonverbal']
        self.assertEqual(bridge_lines(self.cues, self.evidence), ([], [5]))

    def test_long_rest_and_overlap(self):
        for shift in (3., -1.2):
            with self.subTest(shift=shift):
                self.setUp()
                for cue in self.cues[4:]:
                    cue['start'] += shift
                    cue['end'] += shift
                self.assertEqual(bridge_lines(self.cues, self.evidence), ([], [5, 8]))

    def test_uncertain_or_chanted_line_ends_the_stretch(self):
        for verdict in (None, 'chant_monotone'):
            with self.subTest(verdict=verdict):
                self.setUp()
                self.cues[2].update(unclear=True, nonverbal=verdict)
                self.assertEqual(bridge_lines(self.cues, self.evidence), ([], [5, 8]))


if __name__ == '__main__':
    unittest.main()
