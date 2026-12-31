"""Off the beat, a faint singer counts only beside a clear one, with the band, and with some singer in every piece."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases


def mix(music, speech, singing, rock):
    return {'Music': music, 'Speech': speech, 'Singing': singing, 'Rock music': rock}


LEAD = mix(.47, .33, .012, .01), mix(.55, .39, .008, 0.)
NEAR = mix(.48, .21, .023, .06)
LAST = mix(.46, .14, .12, .05)


def drifting(seconds):
    """A band that slows down with every hit, so no beat repeats."""
    bed, at, gap = np.full(round(1000*seconds), .1), 0, 550
    while at < len(bed):
        bed[at:at+50] = .3
        at, gap = at+gap, gap+30
    return np.stack([bed, bed], axis=1).astype('float32')


def steady(seconds):
    bed = np.where(np.arange(round(1000*seconds)) % 500 < 50, .3, .1)
    return np.stack([bed, bed], axis=1).astype('float32')


def level(seconds):
    return np.full((round(1000*seconds), 2), .1, dtype='float32')


class LyricsFaintSinger(unittest.TestCase):
    def kept(self, lead=LEAD, near=NEAR, last=LAST, bed=drifting):
        """Kept cue ids and their rules, for a long uncertain line followed by two short ones."""
        cues, evidence, rows, time = [], {}, {}, 2.
        for i, (gap, duration, events, mixes) in enumerate((
                (.4, 8.24, {'Speech': .56, 'Music': .07, 'Singing': .02}, lead),
                (.4, 1., {'Speech': .39, 'Music': .29, 'Singing': .04}, (near,)),
                (1.7, 1., {'Speech': .39, 'Music': .29, 'Singing': .04}, (last,)))):
            start = time + gap
            time = start + duration
            cues.append(dict(id=i, start=start, end=time, text='слова песни', language='ru', words=[]))
            evidence[i] = dict(events=events, features=dict(
                rms_active_db=-13.7, voiced_fraction=.407, f0_median_hz=326.5, pitch_range_semitones=24.27,
                longest_held_note_s=.24, tone_share=.176, tone_run_s=.35, jumps=round(7.3*duration)))
            rows[i] = mixes

        def classify(spans):
            found = []
            for a, b in spans:
                c = next(c for c in cues if c['start'] <= (a+b)/2 <= c['end'])
                mixes = rows[c['id']]
                found.append(mixes[int(((a+b)/2-c['start']) / (c['end']-c['start']) * len(mixes))])
            return found
        protect_song_phrases(cues, evidence, background=bed(time+4), rate=1000, mix_events=classify)
        return {c['id']: evidence[c['id']]['song_rule'] for c in cues if c.get('nonverbal') == 'singing_continuation'}

    def assert_dubbed(self, *changes):
        for change in changes:
            with self.subTest(change=change):
                self.assertEqual(self.kept(**change), {})

    def test_clear_singer_supports_a_faint_one(self):
        self.assertEqual(self.kept(), dict.fromkeys(range(3), 'lyrics_with_band'))

    def test_every_piece_needs_a_singer(self):
        silent = mix(.47, .33, 0., .01)
        self.assert_dubbed(dict(lead=(silent, LEAD[1])), dict(lead=(LEAD[0], silent)),
                           dict(near=mix(.48, .21, 0., .06)), dict(last=mix(.46, .14, 0., .05)))

    def test_band_or_a_louder_neighbour_never_replaces_a_singer(self):
        self.assert_dubbed(dict(lead=(mix(.47, .33, 0., .6),)*2), dict(near=mix(.48, .21, .015, .6)),
                           dict(near=mix(.48, .21, .015, .06), last=mix(.46, .14, .6, .05)))

    def test_last_line_must_be_clearly_sung(self):
        self.assert_dubbed(dict(near=mix(.48, .21, .06, .06), last=mix(.46, .14, .07, .05)))

    def test_two_weak_lines_do_not_add_up(self):
        self.assert_dubbed(dict(near=mix(.48, .21, .021, .06), last=mix(.46, .14, .085, .05)))

    def test_both_lines_need_the_band_and_music_well_above_speech(self):
        self.assert_dubbed(dict(near=mix(.48, .21, .023, .01)), dict(last=mix(.46, .14, .12, .01)),
                           dict(near=mix(.44, .29, .023, .06)), dict(last=mix(.44, .29, .12, .05)),
                           dict(near=mix(.6, .32, .023, .06)), dict(last=mix(.38, .1, .12, .05)))

    def test_no_attacks_in_the_bed(self):
        self.assert_dubbed(dict(bed=level))

    def test_faint_singer_on_a_steady_beat_is_still_not_a_lyric(self):
        self.assert_dubbed(dict(bed=steady))
        self.assertEqual(self.kept(near=mix(.48, .21, .04, .06), bed=steady),
                         dict.fromkeys(range(3), 'lyrics_on_beat'))


if __name__ == '__main__':
    unittest.main()
