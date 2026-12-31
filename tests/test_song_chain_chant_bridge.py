"""A confirmed chant may lead over one longer rest to the second lyric. Two distant lyrics alone may not."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases

# Music, speech and singing in the original mix.
MEASURED = ((.514, .094, .057), (.568, .056, .018), (.519, .092, .032))
TALK = (.48, .49, 0.)
LYRIC, CHANT, LABEL = 'singing_continuation', 'chant_monotone', 'singing_label'
TEXTS = ('тихий вечер', 'белый снег', 'дальний берег', 'старый дом', 'синий лес', 'новый день', 'быстрый ветер', 'долгий путь')
# The rest before each confirmed line, and its kind (None: not confirmed).
PATTERN = ((.4, LYRIC), (3., CHANT), (.5, LABEL))


class SongChainChantBridge(unittest.TestCase):
    def build(self, after=PATTERN, *, reverse=False):
        rows = [(.4, None, mix) for mix in MEASURED] + [(gap, kind, TALK) for gap, kind in after]
        if reverse:
            # Mirror the order in time, so each rest now follows its line.
            gaps = [.4] + [gap for gap, _, _ in rows[:0:-1]]
            rows = [(gap, kind, mix) for gap, (_, kind, mix) in zip(gaps, rows[::-1])]
        self.cues, self.evidence, self.mix, end = [], {}, [], 2.
        for i, (gap, kind, mix) in enumerate(rows):
            start, end = end + gap, end + gap + 2
            cue = dict(id=i, start=start, end=end, text=TEXTS[i], language='ru', words=[])
            if kind:
                cue.update(unclear=True, nonverbal=kind)
            self.cues.append(cue)
            self.evidence[i] = dict(
                events={'Speech': .5, 'Music': .15, 'Singing': .03},
                features=dict(rms_active_db=-13.7, voiced_fraction=.4, pitch_range_semitones=10.,
                              longest_held_note_s=.1, tone_share=.17, tone_run_s=.15, jumps=5))
            self.mix.append(mix)
        self.bed = np.full((round(1000*(end+4)), 2), .1, dtype='float32')

    def classify(self, spans):
        rows = []
        for a, b in spans:
            cue = next(c for c in self.cues if c['start'] <= (a+b)/2 <= c['end'])
            rows.append(dict(zip(('Music', 'Speech', 'Singing'), self.mix[cue['id']])))
        return rows

    def kept(self):
        protect_song_phrases(self.cues, self.evidence, background=self.bed, rate=1000, mix_events=self.classify)
        return [i for i, row in self.evidence.items() if row.get('song_rule') == 'song_chain_in_mix']

    def test_chant_bridges_the_rest_on_either_side(self):
        for reverse, kept in ((False, [0, 1, 2]), (True, [3, 4, 5])):
            with self.subTest(reverse=reverse):
                self.build(reverse=reverse)
                self.assertEqual(self.kept(), kept)

    def test_incomplete_bridge_rejects(self):
        for after in (((.4, LYRIC), (3., LABEL)),                             # two distant lyrics
                      ((.4, LYRIC), (3., LABEL), (.5, LABEL)),                # no chant
                      ((.4, LYRIC), (3., CHANT)),                             # no singing beyond the chant
                      ((.4, LYRIC), (3., CHANT), (.5, CHANT)),
                      ((.4, CHANT), (3., CHANT), (.5, LABEL)),                # no lyric before the rest
                      ((.4, LYRIC), (3.6, CHANT), (.5, LABEL)),               # rest too long
                      ((.4, LYRIC), (3., CHANT), (2.6, LABEL)),               # second long rest
                      ((3., LYRIC), (.5, CHANT), (.5, LABEL))):               # not adjoining the lines
            for reverse in (False, True):
                with self.subTest(after=after, reverse=reverse):
                    self.build(after, reverse=reverse)
                    self.assertEqual(self.kept(), [])

    def test_unconfirmed_neighbor_rejects(self):
        for after in (((.4, LYRIC), (.4, None), (.4, CHANT), (.5, LABEL)),
                      ((.4, LYRIC), (3., CHANT), (.1, None), (.1, LABEL))):
            for reverse in (False, True):
                with self.subTest(after=after, reverse=reverse):
                    self.build(after, reverse=reverse)
                    self.assertEqual(self.kept(), [])

    def test_music_must_continue_all_the_way(self):
        for left in (2, 3, 4):
            with self.subTest(rest_after=left):
                self.build()
                self.bed[round(1000*self.cues[left]['end']):round(1000*self.cues[left+1]['start'])] = 0
                self.assertEqual(self.kept(), [])
        for silent in (3, 4, 5):
            with self.subTest(silent=silent):
                self.build()
                self.bed[round(1000*self.cues[silent]['start']):round(1000*self.cues[silent]['end'])] = 0
                self.assertEqual(self.kept(), [])

    def test_every_line_is_still_judged_in_the_mix(self):
        self.build()
        self.mix[1] = TALK
        self.assertEqual(self.kept(), [])


if __name__ == '__main__':
    unittest.main()
