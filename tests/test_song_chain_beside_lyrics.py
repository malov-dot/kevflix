"""Three hinted lines directly beside confirmed lyrics may include one faint line, within stricter mix limits."""
import copy
import itertools
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases

# Music and singing of the isolated voice.
HINT, SOFT = (.15, .03), (.12, .005)
# Music, speech and singing in the original mix.
MEASURED = ((.514, .094, .057), (.568, .056, .018), (.519, .092, .032))
STRONG, FAINT, TALK = (.5, .08, .04), (.5, .08, .018), (.48, .49, 0.)
LYRIC, CHANT = 'singing_continuation', 'chant_monotone'
TEXTS = ('тихий вечер', 'белый снег', 'дальний берег', 'старый дом', 'синий лес', 'новый день', 'быстрый ветер', 'долгий путь')


class SongChainBesideLyrics(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence, self.mix, self.batches, self.time = [], {}, [], [], 2.

    def add(self, mix, stem=HINT, *, nonverbal=None, duration=2., gap=.4):
        i, start = len(self.cues), self.time + gap
        self.time = start + duration
        cue = dict(id=i, start=start, end=self.time, text=TEXTS[i % len(TEXTS)], language='ru', words=[])
        if nonverbal:
            cue.update(unclear=True, nonverbal=nonverbal)
        self.cues.append(cue)
        self.evidence[i] = dict(
            events={'Speech': .5, 'Music': stem[0], 'Singing': stem[1]},
            features=dict(rms_active_db=-13.7, voiced_fraction=.4, pitch_range_semitones=10.,
                          longest_held_note_s=.1, tone_share=.17, tone_run_s=.15, jumps=5))
        self.mix.append(mix)

    def lines(self, mixes=MEASURED, **options):
        for mix in mixes:
            self.add(mix, **options)

    def confirmed(self, *kinds, **options):
        # A confirmed line is never measured, so its mix would fail the check.
        for kind in kinds:
            self.add(TALK, nonverbal=kind, **options)

    def classify(self, spans):
        self.batches.append(spans)
        rows = []
        for a, b in spans:
            cue = next(c for c in self.cues if c['start'] <= (a+b)/2 <= c['end'])
            rows.append(dict(zip(('Music', 'Speech', 'Singing'), self.mix[cue['id']])))
        return rows

    def bed(self):
        return np.full((round(1000*(self.time+4)), 2), .1, dtype='float32')

    def kept(self, background=None, mix_events=None):
        before = copy.deepcopy(self.cues)
        protect_song_phrases(self.cues, self.evidence, background=self.bed() if background is None else background,
                             rate=1000, mix_events=mix_events or self.classify)
        for old, new in zip(before, self.cues):
            if old.get('unclear'):
                self.assertEqual(new, old)
        return [i for i, row in self.evidence.items() if row.get('song_rule') == 'song_chain_in_mix']

    def test_measured_lines_before_confirmed_singing(self):
        self.lines()
        self.confirmed(LYRIC, CHANT, 'singing_label', LYRIC, 'singing_label')
        self.assertEqual(self.kept(), [0, 1, 2])
        self.assertEqual([len(spans) for spans in self.batches], [3])

    def test_either_side_and_any_faint_line(self):
        for before, mixes in itertools.product((False, True), itertools.permutations(MEASURED)):
            with self.subTest(before=before, mixes=mixes):
                self.setUp()
                if before:
                    self.confirmed(LYRIC, LYRIC)
                self.lines(mixes)
                if not before:
                    self.confirmed(LYRIC, LYRIC)
                self.assertEqual(self.kept(), [2, 3, 4] if before else [0, 1, 2])

    def test_limits_apply_to_every_line(self):
        self.lines([(.48, .12, .025), (.48, .12, .015), (.48, .12, .025)])
        self.confirmed(LYRIC, LYRIC)
        self.assertEqual(self.kept(), [0, 1, 2])
        for bad in ((.47, .08, .04), (.5, .13, .04), (.5, .08, .014), TALK):
            for at in (0, 2):
                with self.subTest(bad=bad, at=at):
                    self.setUp()
                    mixes = [STRONG, FAINT, STRONG]
                    mixes[at] = bad
                    self.lines(mixes)
                    self.confirmed(LYRIC, LYRIC)
                    self.assertEqual(self.kept(), [])

    def test_two_faint_lines_reject(self):
        self.lines([FAINT, STRONG, FAINT])
        self.confirmed(LYRIC, LYRIC)
        self.assertEqual(self.kept(), [])

    def test_one_long_line_does_not_outvote_two_faint_ones(self):
        self.add(STRONG, duration=20.)
        self.lines([FAINT, FAINT])
        self.confirmed(LYRIC, LYRIC)
        self.assertEqual(self.kept(), [])
        self.assertEqual([len(spans) for spans in self.batches], [6])

    def test_several_lyrics_must_be_confirmed(self):
        for kinds in ((LYRIC,), (CHANT,)*5, (CHANT, LYRIC, CHANT)):
            with self.subTest(kinds=kinds):
                self.setUp()
                self.lines()
                self.confirmed(*kinds)
                self.assertEqual(self.kept(), [])

    def test_one_lyric_on_each_side_is_not_enough(self):
        self.confirmed(LYRIC)
        self.lines()
        self.confirmed(LYRIC)
        self.assertEqual(self.kept(), [])

    def test_second_lyric_after_a_long_rest_does_not_count(self):
        self.lines()
        self.confirmed(LYRIC)
        self.confirmed(LYRIC, gap=3.)
        self.assertEqual(self.kept(), [])

    def test_lines_must_adjoin_the_lyrics(self):
        self.lines()
        self.confirmed(LYRIC, gap=3.)
        self.confirmed(LYRIC)
        self.assertEqual(self.kept(mix_events=self.fail), [])

    def test_music_must_continue_into_the_lyrics(self):
        self.lines()
        self.confirmed(LYRIC, LYRIC)
        stopped = self.bed()
        stopped[round(1000*self.cues[2]['end']):round(1000*self.cues[3]['start'])] = 0
        self.assertEqual(self.kept(stopped, self.fail), [])

    def test_every_line_needs_its_own_hint(self):
        # Without a third hint, only the ordinary limits apply.
        for faint, kept in ((FAINT, []), (STRONG, [0, 1, 2])):
            with self.subTest(faint=faint):
                self.setUp()
                self.add(STRONG)
                self.add(faint, SOFT)
                self.add(STRONG)
                self.confirmed(LYRIC, LYRIC)
                self.assertEqual(self.kept(), kept)

    def test_other_lengths_keep_the_ordinary_rule(self):
        for mixes in ((STRONG, FAINT), (STRONG, FAINT, FAINT, STRONG), (STRONG, FAINT, STRONG, FAINT, STRONG)):
            with self.subTest(lines=len(mixes)):
                self.setUp()
                self.lines(mixes)
                self.confirmed(LYRIC, LYRIC)
                self.assertEqual(self.kept(), [])

    def test_all_three_lines_must_fit_in_the_batch(self):
        self.lines([STRONG]*10)
        self.add(MEASURED[0], gap=3.)
        self.lines(MEASURED[1:])
        self.confirmed(LYRIC, LYRIC)
        self.assertEqual(self.kept(), list(range(10)))
        self.assertEqual([len(spans) for spans in self.batches], [12])
        self.assertEqual(self.evidence[12]['song_chain_skipped'], 'no_room')


if __name__ == '__main__':
    unittest.main()
