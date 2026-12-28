import copy
import unittest

from relay import dialogue_units as units


def cue(key, start, end, text, label):
    return dict(id=key, basis='audio', start=start, end=end, text=text, speaker=label,
                language='es', probability=.9,
                words=[dict(start=start, end=end, text=' ' + text, probability=.9)])


class ReplySplitTest(unittest.TestCase):
    def setUp(self):
        self.lead = cue('a', 2., 4.77, 'Cuánto cuesta', 'DIART_D000')
        self.reply = cue('b', 5.64, 6.14, 'Veinte.', None)
        self.turns = [dict(start=1.84, end=4.67, speaker='DIART_D000'),
                      dict(start=5.47, end=5.92, speaker='DIART_D000')]

    def group(self, *others):
        return units.group_units(
            [self.lead, self.reply, *others], [], self.turns,
            origin=0., end=12., render_start=1., render_end=10., fragment_seconds=1.5,
            issues=[dict(kind='speaker_unresolved', cue='b')])

    def test_separate_onsets_keep_unresolved_identity_words_and_issue(self):
        before = copy.deepcopy([self.lead, self.reply])
        (first, second), issues = self.group()
        self.assertEqual([self.lead, self.reply], before)
        self.assertEqual([first['text'], second['text']], ['Cuánto cuesta', 'Veinte.'])
        self.assertEqual(first['end'], 4.77)
        self.assertTrue(second['isolated_reply'])
        self.assertIsNone(second['speaker'])
        self.assertEqual(second['words'], self.reply['words'])
        self.assertEqual(issues, [dict(kind='speaker_unresolved', cue=second['id'])])
        slack = units.silence_slack(first, raw_turns=self.turns, all_cues=[first, second], analysis_end=12.)
        self.assertAlmostEqual(slack['allowed_end'], 5.47 - .15)

    def test_repeated_raw_label_still_separates_and_remaps_issues(self):
        self.reply.update(speaker=self.lead['speaker'], text='42.')
        self.reply['words'][0]['text'] = ' 42.'
        self.turns.reverse()
        (first, second), issues = self.group()
        self.assertTrue(second['isolated_reply'])
        self.assertEqual(second['source_cue_ids'], ['b'])
        self.assertEqual(second['words'][0], dict(self.reply['words'][0], source_cue_id='b'))
        self.assertEqual(issues, [dict(kind='speaker_unresolved', cue=second['id'], member_cue_id='b')])

    def test_does_not_attach_reply_to_the_next_turn(self):
        self.turns.append(dict(start=6.5, end=8.8, speaker='DIART_D000'))
        third = cue('c', 6.5, 8.8, 'Muy bien.', 'DIART_D000')
        grouped, _ = self.group(third)
        self.assertEqual([c['start'] for c in grouped], [2., 5.64, 6.5])

    def test_word_gap_alone_does_not_split(self):
        self.turns = [dict(start=1.84, end=6.14, speaker='DIART_D000')]
        self.assertEqual(len(self.group()[0]), 1)

    def test_two_turns_without_a_clear_pause_still_join(self):
        self.turns[0]['end'] = 5.08
        self.assertEqual(len(self.group()[0]), 1)
        self.turns[0]['end'] = 4.67
        self.lead['end'] = self.lead['words'][0]['end'] = 4.84
        self.assertEqual(len(self.group()[0]), 1)

    def test_same_pitch_sentence_continuation_stays_together(self):
        self.lead.update(f0_median_hz=175., text='Voy a')
        self.reply.update(f0_median_hz=178., text='casa.')
        self.assertEqual(len(self.group()[0]), 1)

    def test_open_sentence_matching_pitch_keeps_numbers_and_names(self):
        self.lead['f0_median_hz'] = 175.
        for tail in ('42.', 'Madrid.'):
            with self.subTest(tail=tail):
                self.reply = cue('b', 5.64, 6.14, tail, None)
                self.reply['f0_median_hz'] = 178.
                self.assertEqual(len(self.group()[0]), 1)

    def test_missing_pitch_keeps_lowercase_continuation(self):
        self.lead['f0_median_hz'] = 175.
        self.reply = cue('b', 5.64, 6.14, 'mañana.', None)
        self.assertEqual(len(self.group()[0]), 1)

    def test_open_sentence_missing_reply_pitch_still_separates_number(self):
        self.lead['f0_median_hz'] = 175.
        self.reply = cue('b', 5.64, 6.14, '42.', None)
        (_, second), _ = self.group()
        self.assertTrue(second['isolated_reply'])
        self.assertIsNone(second['speaker'])
        self.assertEqual(second['words'], self.reply['words'])

    def test_finished_sentence_can_have_a_same_pitch_answer(self):
        self.lead = cue('a', 2., 4.77, '¿Cuánto cuesta?', 'DIART_D000')
        self.lead['f0_median_hz'] = self.reply['f0_median_hz'] = 175.
        (_, second), _ = self.group()
        self.assertTrue(second['isolated_reply'])

    def test_original_protections_survive(self):
        for flag in ('overlapped', 'turn_overlap', 'singing', 'unclear'):
            with self.subTest(flag=flag):
                self.reply[flag] = True
                (_, second), issues = self.group()
                self.assertTrue(second[flag])
                self.assertNotIn('isolated_reply', second)
                self.assertEqual(issues[0]['cue'], second['id'])
                del self.reply[flag]

    def test_english_and_unknown_sources_keep_existing_fragment_policy(self):
        for language in ('en', 'und', None):
            with self.subTest(language=language):
                self.lead['language'] = self.reply['language'] = language
                self.assertEqual(len(self.group()[0]), 1)
