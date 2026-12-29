"""Rapid dialogue should not leak into another line through a borrowed sample."""
import copy
import unittest

from relay import borrowed_reference as refs


class BorrowedDialogue(unittest.TestCase):
    def setUp(self):
        def cue(key, start, end, pitch, span=None):
            return dict(id=key, start=start, end=end, local_speaker='A', raw='one',
                        f0_median_hz=pitch, line_reference=dict(source_interval=span))
        self.reply = cue('reply', 1., 1.8, 210.)
        self.near = cue('near', 7., 7.72, None, [6.9, 7.9])
        self.clean = cue('clean', 9., 9.999, 255., [8.9995, 9.9995])
        # Protected or untranslated dialogue can still be present in the audio.
        self.neighbors = [self.reply, self.near, self.clean,
                          cue('before', 6., 7., 300.), cue('after', 7.88, 9., 320.),
                          cue('next', 9.999, 11., 140.)]

    def choose(self, *, strict=True, youtube=True, eligible=lambda c: True, turns=()):
        picks = refs.choose_reference_donors(
            [self.reply, self.near, self.clean], {'reply'}, eligible, turns,
            strict=strict, raw_label=lambda c, _: c['raw'],
            neighbor_cues=self.neighbors if youtube else ())
        return picks.get('reply', {}).get('donor')

    def test_strict_youtube_prefers_uncontaminated_sample(self):
        original = copy.deepcopy(self.neighbors)
        self.assertIs(self.choose(), self.clean)
        self.assertEqual(self.neighbors, original)
        self.assertIs(self.choose(strict=False), self.near)
        self.assertIs(self.choose(youtube=False), self.near)

    def test_do_not_lend_a_sole_mixed_sample_or_admit_new_voices(self):
        self.assertIsNone(self.choose(eligible=lambda c: c is self.near))
        self.assertIsNone(self.choose(eligible=lambda c: False))
        self.near['f0_median_hz'] = self.clean['f0_median_hz'] = 360.
        self.assertIsNone(self.choose())

    def test_brief_edge_contact_is_not_a_forced_refusal(self):
        self.neighbors[3]['end'] = 6.94  # 40 ms left pad, 20 ms right pad
        self.assertIs(self.choose(eligible=lambda c: c is self.near), self.near)
        self.assertIs(self.choose(), self.clean)
        self.neighbors[3]['end'] = 6.95
        self.assertIsNone(self.choose(eligible=lambda c: c is self.near))
        self.clean['line_reference']['source_interval'] = [8.98, 9.98]
        self.assertIs(self.choose(), self.clean)

    def test_foreign_raw_turn_in_padding_needs_no_transcribed_cue(self):
        self.neighbors = [self.reply, self.near, self.clean]
        solo = dict(start=6., end=11., speaker='one')
        turn = dict(start=6.92, end=6.93, speaker='two')
        self.assertIs(self.choose(turns=[solo]), self.near)
        self.assertIs(self.choose(turns=[solo, turn]), self.clean)
        self.assertIsNone(self.choose(turns=[solo, turn], eligible=lambda c: c is self.near))
        self.assertIs(self.choose(turns=[solo, turn], youtube=False), self.near)
        self.assertIsNone(self.choose(turns=[solo, turn, dict(turn, start=9.5, end=9.6)]))

    def test_recheck_after_a_different_matching_path(self):
        self.assertTrue(refs.contaminated_reference(self.near, self.neighbors, []))
        self.assertFalse(refs.contaminated_reference(self.clean, self.neighbors, []))
        self.clean.update(words=[dict(start=9., end=9.999)])
        turns = [dict(start=9., end=10., speaker='one'), dict(start=10., end=11., speaker='two')]
        self.assertFalse(refs.contaminated_reference(self.clean, self.neighbors, turns))
        self.clean['line_reference']['source_interval'] = [10., 11.]
        self.assertTrue(refs.contaminated_reference(self.clean, [], turns))

    def test_preserve_identity_pitch_and_sample_checks(self):
        for change in [dict(local_speaker=None), dict(local_speaker='B'), dict(raw='two'),
                       dict(film_speaker='other'), dict(voice_source=dict(bank_ident='other')),
                       dict(voice_source=dict(line_reason='merged_label')), dict(overlap_relaxed=True),
                       dict(unclear=True), dict(f0_median_hz=None), dict(f0_median_hz=360.),
                       dict(line_reference=None), dict(line_reference=dict(source_interval=[8.9, 9.9]))]:
            with self.subTest(change=change):
                original = self.clean.copy()
                self.clean.update(change)
                self.assertIsNone(self.choose())
                self.clean.clear()
                self.clean.update(original)

    def test_avoid_worse_pitch_or_losing_adjacency(self):
        self.near['f0_median_hz'] = 215.
        self.assertIsNone(self.choose())
        self.clean['f0_median_hz'] = 212.
        self.assertIs(self.choose(), self.clean)
        self.reply.update(start=4.8, end=5.5)
        self.assertIsNone(self.choose())

    def test_no_change_if_original_reference_clean_or_missing(self):
        self.near['line_reference'] = dict(source_interval=[7., 7.72])
        self.assertIs(self.choose(), self.near)
        self.near.pop('line_reference')
        self.assertIs(self.choose(), self.near)
