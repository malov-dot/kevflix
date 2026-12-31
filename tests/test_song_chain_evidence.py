"""Confirmed singing and soft lines help to select lines for the mix check. They never replace it."""
import copy
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases

# Music and singing of the isolated voice.
HINT, SOFT, FAINT, SILENT = (.15, .03), (.12, .005), (.02, .005), (.04, 0.)
# Music, speech and singing in the original mix.
SONG, TALK, NO_SINGER = (.5, .08, .04), (.48, .49, 0.), (.5, .08, 0.)
TEXTS = ('тихий вечер', 'белый снег', 'дальний берег', 'старый дом', 'синий лес', 'новый день', 'быстрый ветер', 'долгий путь')


class SongChainEvidence(unittest.TestCase):
    def setUp(self):
        self.cues, self.evidence, self.mix, self.batches, self.time = [], {}, [], [], 2.

    def add(self, stem, mix=SONG, *, nonverbal=None, unclear=False, gap=.4):
        i, start = len(self.cues), self.time + gap
        self.time = start + 2
        cue = dict(id=i, start=start, end=self.time, text=TEXTS[i % len(TEXTS)], language='ru', words=[])
        if nonverbal or unclear:
            cue.update(unclear=True, nonverbal=nonverbal)
        self.cues.append(cue)
        self.evidence[i] = dict(
            events={'Speech': .5, 'Music': stem[0], 'Singing': stem[1]},
            features=dict(rms_active_db=-13.7, voiced_fraction=.4, pitch_range_semitones=10.,
                          longest_held_note_s=.1, tone_share=.17, tone_run_s=.15, jumps=5))
        self.mix.append(mix)

    def sung(self, stem=HINT, nonverbal='singing_continuation'):
        # A confirmed line is never measured, so its mix would fail the check.
        self.add(stem, TALK, nonverbal=nonverbal)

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
                self.assertNotIn('song_rule', self.evidence[new['id']])
        return [i for i, row in self.evidence.items() if row.get('song_rule') == 'song_chain_in_mix']

    def skipped(self):
        return {i: row['song_chain_skipped'] for i, row in self.evidence.items() if 'song_chain_skipped' in row}

    def scattered(self, mixes=(SONG,)*4):
        self.sung()
        for stem, mix in zip((FAINT, HINT, SILENT, HINT), mixes):
            self.add(stem, mix)

    def test_scattered_hints_after_confirmed_singing(self):
        self.scattered()
        self.assertEqual(self.kept(), [1, 2, 3, 4])
        self.assertEqual([len(spans) for spans in self.batches], [4])
        np.testing.assert_allclose(self.batches[0][0], [self.cues[1]['start']-.25, self.cues[1]['end']+.25])
        self.assertEqual(self.skipped(), {})

    def test_scattered_hints_alone_are_not_checked(self):
        for stem in (HINT, FAINT, HINT, SILENT, HINT):
            self.add(stem)
        self.assertEqual(self.kept(mix_events=self.fail), [])
        self.assertEqual(self.skipped(), dict.fromkeys((0, 2, 4), 'too_few_hints'))

    def test_soft_neighbor_completes_three_hints(self):
        for soft_at in (0, 3):
            with self.subTest(soft_at=soft_at):
                self.setUp()
                for i in range(4):
                    self.add(SOFT if i == soft_at else HINT)
                self.assertEqual(self.kept(), [0, 1, 2, 3])

    def test_neighbor_without_a_singer_does_not_count(self):
        for _ in range(3):
            self.add(HINT)
        self.add((.15, 0.))
        self.assertEqual(self.kept(mix_events=self.fail), [])
        self.assertEqual(self.skipped(), dict.fromkeys(range(3), 'too_short'))

    def test_lines_before_mixed_confirmed_singing(self):
        for _ in range(3):
            self.add(HINT)
        for kind in ('singing_continuation', 'chant_monotone', 'singing_label', 'singing_continuation', 'singing_label'):
            self.sung(nonverbal=kind)
        self.assertEqual(self.kept(), [0, 1, 2])
        self.assertEqual([len(spans) for spans in self.batches], [3])

    def test_speech_or_no_singer_in_the_mix_rejects(self):
        for bad in (TALK, NO_SINGER):
            for at in range(4):
                with self.subTest(bad=bad, at=at):
                    self.setUp()
                    self.scattered([bad if i == at else SONG for i in range(4)])
                    self.assertEqual(self.kept(), [])
                    self.assertEqual(len(self.batches), 1)

    def test_other_unclear_line_breaks_the_run(self):
        self.sung()
        self.add(HINT)
        self.add(HINT, unclear=True)
        self.add(HINT)
        self.add(HINT)
        self.assertEqual(self.kept(mix_events=self.fail), [])

    def test_two_lines_without_evidence_break_the_run(self):
        self.sung()
        for stem in (HINT, FAINT, FAINT, HINT, HINT):
            self.add(stem)
        self.assertEqual(self.kept(mix_events=self.fail), [])

    def test_music_must_not_stop(self):
        self.scattered()
        stopped = self.bed()
        stopped[round(1000*self.cues[2]['end']):round(1000*self.cues[3]['start'])] = 0
        self.assertEqual(self.kept(stopped, self.fail), [])
        self.assertEqual(self.skipped(), dict.fromkeys((2, 4), 'accompaniment'))

    def test_full_chain_keeps_its_room_in_the_batch(self):
        self.sung()
        self.sung()
        self.add(HINT)
        self.add(HINT)
        for i in range(12):
            self.add(HINT, gap=.4 if i else 3.)
        self.assertEqual(self.kept(), list(range(4, 16)))
        self.assertEqual([len(spans) for spans in self.batches], [12])
        self.assertEqual(self.skipped(), dict.fromkeys((2, 3), 'no_room'))


if __name__ == '__main__':
    unittest.main()
