"""CPU-only checks for carrying one agreed scene voice through a monologue."""
import copy
import unittest

from relay.borrowed_reference import borrowed_voice
from relay.scene_consensus import RUN_MATCH_LIMIT, extend_scene_voice


class SceneVoiceRun(unittest.TestCase):
    def setUp(self):
        # Seven lines of one speaker. Lines 2 and 5 already borrow line 3.
        self.cues = [self.line(str(i+1), 2.6*i) for i in range(7)]
        self.decisions = {
            'A': dict(decision='speaker-1', reason='bound_existing', best=.804, margin=.163),
            'KNOWN::speaker-1': dict(decision='speaker-1', reason='known_ok', best=1., margin=None)}
        self.turns = [dict(start=0., end=18., speaker='S0')]
        self.voices = {c['speaker']: dict(line_reference=dict(cue_id=c['id'])) for c in self.cues}
        self.evidence = {c['id']: dict(events=dict(Speech=.8), features=dict(rms_active_db=-24.)) for c in self.cues}
        self.hz = dict(zip('1234567', (105, 118, 98, 110, 108, 90, 101)))
        self.scores = {'1': (.549, .60, .60), '4': (.618, .577, .535),
                       '6': (.629, .711, .774), '7': (.654, .687, .663)}
        self.picks = {key: dict(donor=self.cue('3'), same_raw_label=True, gap_seconds=.4, pitch_mismatch=False,
                                label_relation='scene', adjacent=True, borrower_local_speaker='A',
                                donor_local_speaker='A') for key in '25'}
        self.compared = []
        self.spare = lambda: True

    @staticmethod
    def line(key, start):
        return dict(id=key, start=start, end=start+2.2, language='ru', local_speaker='A', speaker='line-'+key,
                    line_reference=dict(cue_id=key, source_interval=[start, start+2.2]),
                    voice_source=dict(mode='line-own', local_speaker='A', bank_ident='speaker-1',
                                      bind_reason='bound_existing'))

    def cue(self, key):
        return next(c for c in self.cues if c['id'] == key)

    def relabel(self, key, label, reason):
        self.cue(key)['local_speaker'] = label
        self.cue(key)['voice_source'].update(local_speaker=label, bind_reason=reason)

    def similarity(self, cue, other):
        self.compared.append(cue['id'])
        return self.scores[cue['id']]['325'.index(other['id'])]

    def extend(self):
        return extend_scene_voice(self.cues, self.cues, self.turns, self.voices, self.picks, self.decisions,
                                  self.evidence, lambda c: self.hz[c['id']], self.similarity, lambda: self.spare())

    def test_uniform_monologue_keeps_one_reference(self):
        before = copy.deepcopy(self.picks)
        result = self.extend()
        self.assertEqual(set(result), set('467'))
        self.assertEqual({p['donor']['id'] for p in self.picks.values()}, {'3'})
        self.assertEqual({k: self.picks[k] for k in '25'}, before)
        self.assertEqual(result['6']['peer_cosines'], {'2': .711, '5': .774})
        # The audit names exactly the added loans and their actual donor.
        self.assertEqual({k: self.picks[k]['donor']['id'] for k in result}, {k: v['donor'] for k, v in result.items()})
        self.assertEqual(set(self.picks), set('25') | set(result))
        # Line 1 is too far from the donor and keeps its own choice.
        self.assertNotIn('1', self.picks)

    def test_saved_sample_match_is_never_added_and_ends_the_run(self):
        # Line 6 matches well, but opens with another speaker's brief answer.
        self.relabel('6', 'KNOWN::speaker-1', 'known_ok')
        self.assertEqual(set(self.extend()), {'4'})
        self.assertEqual(set(self.picks), set('245'))
        self.assertFalse({'6', '7'} & set(self.compared))

    def test_saved_sample_match_before_a_loan_removes_its_support(self):
        self.relabel('4', 'KNOWN::speaker-1', 'known_ok')
        self.assertEqual(self.extend(), {})
        self.assertEqual(self.compared, [])

    def test_another_window_label_of_the_same_actor_ends_the_run(self):
        self.decisions['B'] = dict(self.decisions['A'])
        self.relabel('6', 'B', 'bound_existing')
        self.assertEqual(set(self.extend()), {'4'})

    def test_each_added_line_passes_borrow_admission(self):
        added = self.extend()
        rows = {c['id']: c for c in self.cues}
        for key in added:
            with self.subTest(key=key):
                cue, pick = self.cue(key), self.picks[key]
                self.assertEqual(pick['label_relation'], 'scene')
                self.assertEqual((pick['borrower_local_speaker'], pick['donor_local_speaker']), ('A', 'A'))
                cue['speaker'] = 'line-3'
                cue['voice_source'].update(mode='borrowed-reference', donor_cue_id='3', same_raw_label=True,
                                           pitch_mismatch=False, label_relation='scene')
                self.assertIs(borrowed_voice(cue, self.voices, rows), self.voices['line-3'])
                self.assertIsNone(borrowed_voice(dict(cue, local_speaker='KNOWN::speaker-1'), self.voices, rows))
                for change in (dict(bank_ident='speaker-2'), dict(same_raw_label=False), dict(pitch_mismatch=True)):
                    altered = dict(cue, voice_source=dict(cue['voice_source'], **change))
                    self.assertIsNone(borrowed_voice(altered, self.voices, rows))

    def test_contaminated_donor_or_loan_is_never_evidence(self):
        for key, stop in (('3', 7.9), ('5', 13.1)):
            with self.subTest(key=key):
                self.setUp()
                self.cue(key)['line_reference']['source_interval'][1] = stop
                self.assertEqual(self.extend(), {})
                self.assertEqual(self.compared, [])
        self.setUp()
        self.turns.append(dict(start=5.3, end=5.5, speaker='S1'))
        self.assertEqual(self.extend(), {})
        self.assertEqual(self.compared, [])

    def test_every_timbre_match_is_needed(self):
        for scores in ((.599, .8, .8), (.8, .519, .8), (.8, .8, None), (.60, .54, .54), (float('nan'), .8, .8)):
            with self.subTest(scores=scores):
                self.setUp()
                self.scores['7'] = scores
                self.assertEqual(set(self.extend()), set('46'))
                self.assertIn('7', self.compared)

    def test_two_independent_loans_are_needed_before_any_probe(self):
        del self.picks['5']
        self.assertEqual(self.extend(), {})
        self.assertEqual(self.compared, [])

    def test_mixed_or_changed_delivery_is_not_probed(self):
        for flag in ('overlapped', 'overlap_relaxed', 'overlap_intervals', 'separate_reply', 'singing', 'unclear'):
            with self.subTest(flag=flag):
                self.setUp()
                self.cue('7')[flag] = True
                self.assertEqual(set(self.extend()), set('46'))
                self.assertNotIn('7', self.compared)
        for row in (dict(events=dict(Speech=.8, Whispering=.1)), dict(events=dict(Speech=.8, Yell=.1)),
                    dict(events=dict(Speech=.2)), dict(features=dict(rms_active_db=-31.)), dict(reason='sigh')):
            with self.subTest(row=row):
                self.setUp()
                self.evidence['7'].update(row)
                self.assertEqual(set(self.extend()), set('46'))
                self.assertNotIn('7', self.compared)

    def test_sample_reaching_into_another_line_is_not_probed(self):
        self.cue('7')['line_reference']['source_interval'][0] = 15.1
        self.assertEqual(set(self.extend()), set('46'))
        self.assertNotIn('7', self.compared)

    def test_register_must_fit_the_donor(self):
        self.hz['7'] = 120
        self.assertEqual(set(self.extend()), set('46'))
        self.assertNotIn('7', self.compared)

    def test_rival_or_long_pause_ends_the_run(self):
        self.turns.append(dict(start=12.7, end=12.9, speaker='S1'))
        self.assertEqual(set(self.extend()), {'4'})
        self.setUp()
        for key in '67':
            self.cue(key)['start'] += 3
            self.cue(key)['end'] += 3
        self.turns[0]['end'] = 21.
        self.assertEqual(set(self.extend()), {'4'})
        self.setUp()
        self.cue('6')['voice_source']['bank_ident'] = 'speaker-2'
        self.assertEqual(set(self.extend()), {'4'})

    def test_weak_binding_never_extends(self):
        for change in (dict(best=.749), dict(margin=.149), dict(reason='ambiguous'), dict(reason='known_ok'),
                       dict(decision='speaker-2')):
            with self.subTest(change=change):
                self.setUp()
                self.decisions['A'].update(change)
                self.assertEqual(self.extend(), {})
                self.assertEqual(self.compared, [])

    def test_probing_stops_without_spare_time_and_at_the_limit(self):
        self.spare = lambda: False
        self.assertEqual(self.extend(), {})
        self.assertEqual(self.compared, [])
        self.setUp()
        for i in range(7, 16):
            cue = self.line(str(i+1), 2.6*i)
            self.cues.append(cue)
            self.voices[cue['speaker']] = {}
            self.evidence[cue['id']] = self.evidence['3']
            self.hz[cue['id']] = 98
            self.scores[cue['id']] = (.4, .4, .4)
        self.turns[0]['end'] = 45.
        self.assertEqual(set(self.extend()), set('467'))
        self.assertEqual(len(set(self.compared)), RUN_MATCH_LIMIT)


if __name__ == '__main__':
    unittest.main()
