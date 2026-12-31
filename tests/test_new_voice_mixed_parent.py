"""CPU-only checks for a new actor's clean opening clause of an utterance that another speaker ends."""
import unittest

from relay.movie_voices import _split_events, parent_events
from relay.scene_consensus import NEW_VOICE_SPLIT_GUARD_SECONDS, continue_new_voice


class NewVoiceMixedParent(unittest.TestCase):
    def setUp(self):
        # Line 2 is the first clause. S1 speaks only near the end of the parent.
        words = [dict(word=w, start=a, end=b) for w, a, b in
                 (('Сегодня', 14.08, 15.), ('в', 15.1, 15.3), ('программе', 15.4, 18.58),
                  ('новости', 18.8, 20.), ('спасибо', 21.1, 22.))]
        self.parent = dict(id='p', start=14.08, end=22., speaker='A', basis='audio', language='ru', probability=.9,
                           text='Сегодня в программе новости спасибо', words=words)
        self.cues = [self.line('1', 10., 14.), self.line('2', 14.08, 18.58), self.line('3', 18.8, 22.)]
        self.cues[1].update(split_parent='p', split_reason='window_clause', words=words[:3])
        self.cues[2].update(split_parent='p', split_reason='window_clause', words=words[3:])
        self.turns = [dict(start=9.5, end=20.5, speaker='S0'), dict(start=21., end=24., speaker='S1')]
        self.evidence = {'1': dict(events=dict(Speech=.8)), 'p': dict(events=dict(Speech=.66))}
        self.decision = dict(decision='speaker-1', reason='new_identity')
        self.report = dict(dialogue_raw_cues=[self.parent],
                           speaker_binding_evidence=dict(local_decisions=dict(A=self.decision)))
        self.score = (.75, .75)
        self.compared = []

    @staticmethod
    def line(key, start, end):
        return dict(id=key, start=start, end=end, language='ru', probability=.9, basis='audio',
                    text='Добрый вечер, дорогие друзья', local_speaker='A', speaker='line-'+key,
                    line_reference=dict(cue_id=key, source_interval=[start, end]),
                    voice_source=dict(mode='line-own', local_speaker='A', bank_ident='speaker-1',
                                      bind_reason='new_identity', line_reason='every_line_own'))

    def similarity(self, cue, donor):
        self.compared.append((cue['id'], donor['id']))
        return self.score[cue['line_reference']['source_interval'] != [cue['start'], cue['end']]]

    def run_scene(self):
        voices = {c['speaker']: dict(line_reference=dict(cue_id=c['id'])) for c in self.cues}
        return continue_new_voice(self.cues, self.cues, self.turns, voices, set(), self.evidence, self.report,
                                  lambda c: dict(hz=262., db=-20., clipped=False), self.similarity)

    def assert_not_compared(self):
        self.assertEqual(self.run_scene(), ({}, {}))
        self.assertEqual(self.compared, [])

    def test_other_speaker_beyond_the_guard_does_not_block_the_clause(self):
        picks, audit = self.run_scene()
        self.assertEqual(set(picks), {'2'})
        self.assertIs(picks['2']['donor'], self.cues[0])
        self.assertEqual(audit['2']['event_parent'], 'p')
        self.assertTrue(audit['2']['parent_prefix_only'])
        self.assertEqual(self.compared, [('2', '1')]*2)

    def test_one_turn_must_cover_the_passage_and_its_guards(self):
        for turns in ([(9.5, 19., 'S0'), (19., 24., 'S1')],                       # change inside the guard
                      [(9.5, 19., 'S0'), (21., 24., 'S1')],                       # nobody confirmed in the guard
                      [(9.5, 20.5, 'S0'), (19., 19.2, 'S1'), (21., 24., 'S1')],   # brief cross-talk after the split
                      [(9.5, 20.5, 'S0'), (18.3, 18.5, 'S1'), (21., 24., 'S1')],  # and before it
                      [(9.5, 20.5, 'S0'), (14.02, 14.06, 'S1'), (21., 24., 'S1')],
                      [(9.5, 14.02, 'S0'), (14.06, 20.5, 'S0'), (21., 24., 'S1')],
                      [(9.98, 20.5, 'S0'), (21., 24., 'S1')]):
            with self.subTest(turns=turns):
                self.setUp()
                self.turns = [dict(start=a, end=b, speaker=s) for a, b, s in turns]
                self.assert_not_compared()

    def test_binding_must_name_the_bank_actor(self):
        for cue in self.cues:
            cue['voice_source']['bank_ident'] = 'speaker-2'
        self.assert_not_compared()
        for decision in ('speaker-2', None):
            with self.subTest(decision=decision):
                self.setUp()
                self.decision['decision'] = decision
                self.assert_not_compared()

    def test_acoustic_miss_is_not_lent(self):
        for score in ((.699, .8), (.8, .699), (None, .8), (.8, None), (float('nan'), .8)):
            with self.subTest(score=score):
                self.setUp()
                self.score = score
                self.assertEqual(self.run_scene(), ({}, {}))
                self.assertTrue(self.compared)

    def test_parent_can_still_exclude_the_clause(self):
        for change in (dict(events=None), dict(events=dict(Speech=.4)), dict(reason='sigh'),
                       dict(events=dict(Speech=.66, Shout=.04)), dict(events=dict(Speech=.66, Music=.4))):
            with self.subTest(change=change):
                self.setUp()
                self.evidence['p'].update(change)
                self.assert_not_compared()
        for change in (dict(probability=.69), dict(overlapped=True), dict(speaker='B'), dict(start=13.9)):
            with self.subTest(change=change):
                self.setUp()
                self.parent.update(change)
                self.assert_not_compared()

    def test_failed_guard_keeps_the_earlier_passage(self):
        self.cues.insert(0, self.line('0', 5.9, 9.9))
        self.evidence['0'] = dict(events=dict(Speech=.7))
        self.turns = [dict(start=5.4, end=19., speaker='S0'), dict(start=19., end=24., speaker='S1')]
        picks, _ = self.run_scene()
        self.assertEqual(len(picks), 1)
        self.assertEqual(set(picks) | {p['donor']['id'] for p in picks.values()}, {'0', '1'})

    def test_only_an_opening_clause_may_use_the_guard(self):
        self.turns = [dict(start=9.5, end=25., speaker='S0')]
        args = self.evidence, self.turns, self.report, 'S0'
        self.assertTrue(parent_events(self.cues[2], *args))
        self.assertIsNone(parent_events(self.cues[2], *args, prefix_guard=NEW_VOICE_SPLIT_GUARD_SECONDS))

    def test_other_uses_still_need_a_solo_parent(self):
        cue = self.cues[1]
        self.assertIsNone(parent_events(cue, self.evidence, self.turns, self.report, 'S0'))
        self.decision['reason'] = cue['voice_source']['bind_reason'] = 'bound_existing'
        self.assertIsNone(_split_events(cue, self.evidence, self.turns, self.report, 'speaker-1', 'S0'))
        solo = [dict(start=9.5, end=25., speaker='S0')]
        self.assertTrue(_split_events(cue, self.evidence, solo, self.report, 'speaker-1', 'S0'))


if __name__ == '__main__':
    unittest.main()
