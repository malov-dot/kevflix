"""The whole accompanied stretch around melodic lines is measured, and the mix alone confirms a song."""
import unittest

from relay.sung_passage import MAX_SLICES, passage_slices, sung_lines

ORIGIN, VOICE = 100., -14.
LOUD = (-17, -13)       # lower quintile and median of the accompaniment, relative to the voice
# Music, speech and singer in thousandths, per six seconds of the original mix.
LATE_SONG = [(593,538,0), (558,542,27), (551,634,0), (539,511,8), (663,48,35), (589,109,23)]
SPARSE_SONG = [(550,292,6), (550,395,5), (550,353,0), (550,179,7), (550,335,24), (550,319,6)]


def passage(starts, melodic, seconds=2.4, speaker='A'):
    cues = [dict(id=i, start=ORIGIN+a, end=ORIGIN+a+seconds, speaker=speaker) for i, a in enumerate(starts)]
    evidence = {i: dict(features=dict(rms_active_db=VOICE, tone_share=.45 if i in melodic else .2,
                                      longest_held_note_s=.2 if i in melodic else .08))
                for i in range(len(cues))}
    return cues, evidence


def pairs(count, melodic, **options):
    # Two lines in each slice, so slice n holds lines 2n and 2n+1.
    return passage([3*i+.3 for i in range(count)], melodic, **options)


def sparse():
    # One line in each of the first five slices; no three slices in a row hold three melodic ones.
    return passage([1, 8, 14, 20, 26], (0, 3, 4), seconds=3.)


def selected(song, bed):
    def levels(start, end):
        return tuple(VOICE+v for v in bed[round((start-ORIGIN)/6)])
    return [round(a/6) for a, b in passage_slices(*song, levels, ORIGIN, 6.*len(bed))]


def kept(song, mix):
    heard = [{'Music': m/1000, 'Speech': s/1000, 'Singing': v/1000} for m, s, v in mix]
    return sung_lines(*song, [[6.*n, 6.*n+6] for n in range(len(mix))], heard, ORIGIN)


class Selection(unittest.TestCase):
    def test_quiet_moments_do_not_end_the_music(self):
        bed = [(-27,-15), (-23,-13), (-26.8,-17), (-21,-9), (-16,-9), (-31,-16)]
        self.assertEqual(selected(pairs(12, range(2, 11)), bed), list(range(6)))

    def test_whole_accompanied_stretch_is_measured(self):
        self.assertEqual(selected(pairs(12, range(6, 12)), [LOUD]*6), list(range(6)))

    def test_melodic_lines_far_apart(self):
        self.assertEqual(selected(sparse(), [LOUD]*6), list(range(6)))

    def test_mostly_plain_lines_are_not_measured(self):
        self.assertEqual(selected(pairs(12, (0, 5, 10)), [LOUD]*6), [])

    def test_silence_or_a_faint_bed_ends_the_music(self):
        for gap in ((-60,-13), (-30,-25)):
            with self.subTest(gap=gap):
                self.assertEqual(selected(pairs(12, range(12)), [LOUD, LOUD, gap]*2), [])

    def test_limit_keeps_the_slices_around_the_song(self):
        found = selected(pairs(40, range(28, 36)), [LOUD]*20)
        self.assertEqual(len(found), MAX_SLICES)
        self.assertLessEqual(set(range(13, 19)), set(found))


class Decision(unittest.TestCase):
    def test_three_melodic_lines_with_a_singer(self):
        self.assertEqual(kept(sparse(), SPARSE_SONG), [0, 3, 4])

    def test_three_melodic_lines_without_a_singer(self):
        self.assertEqual(kept(sparse(), [(m, s, 0) for m, s, _ in SPARSE_SONG]), [])

    def test_three_melodic_lines_that_sound_like_speech(self):
        self.assertEqual(kept(sparse(), [(m, 500, v) for m, _, v in SPARSE_SONG]), [])

    def test_known_singer_is_followed_into_speech_like_slices(self):
        self.assertEqual(kept(pairs(12, range(12)), LATE_SONG), list(range(2, 12)))

    def test_unknown_speakers_are_not_the_same_voice(self):
        for speaker in (None, '', 'unknown'):
            with self.subTest(speaker=speaker):
                self.assertEqual(kept(pairs(12, range(12), speaker=speaker), LATE_SONG), [8, 9, 10, 11])


if __name__ == '__main__':
    unittest.main()
