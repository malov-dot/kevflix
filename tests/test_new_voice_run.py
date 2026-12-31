"""CPU-only checks for one reference through a new actor's uninterrupted passage."""
import unittest

from relay.borrowed_reference import borrowed_voice
from relay.scene_consensus import NEW_VOICE_LINE_LIMIT, continue_new_voice


class NewVoiceRun(unittest.TestCase):
    def setUp(self):
        # Line 2 is the first clause of a longer utterance cut at a boundary.
        words = [dict(word=w, start=a, end=b) for w, a, b in
                 (('Сегодня', 14.08, 15.), ('в', 15.1, 15.3), ('программе', 15.4, 18.58), ('новости', 18.8, 20.))]
        self.parent = dict(id='p', start=14.08, end=20., speaker='A', basis='audio', language='ru', probability=.9,
                           text='Сегодня в программе новости', words=words)
        self.cues = [self.line('1', 10., 14.), self.line('2', 14.08, 18.58)]
        self.cues[0]['source_cue_ids'] = ['1']
        self.cues[1].update(split_parent='p', split_reason='window_clause', words=words[:3])
        self.turns = [dict(start=9.5, end=21., speaker='S0')]
        self.voices = {c['speaker']: dict(line_reference=dict(cue_id=c['id'])) for c in self.cues}
        self.evidence = {'1': dict(events=dict(Speech=.8)), 'p': dict(events=dict(Speech=.8))}
        self.report = dict(dialogue_raw_cues=[self.parent], speaker_binding_evidence=dict(
            local_decisions=dict(A=dict(decision='speaker-1', reason='new_identity'))))
        self.sound = {'1': dict(hz=266.7, db=-20., clipped=False), '2': dict(hz=258.1, db=-21., clipped=False)}
        self.scores = {'1': (.717, .731), '2': (.717, .731)}
        self.lending = set()
        self.compared = []

    @staticmethod
    def line(key, start, end):
        return dict(id=key, start=start, end=end, language='ru', probability=.9, basis='audio',
                    text='Добрый вечер, дорогие друзья', local_speaker='A', speaker='line-'+key,
                    line_reference=dict(cue_id=key, source_interval=[start, end]),
                    voice_source=dict(mode='line-own', local_speaker='A', bank_ident='speaker-1',
                                      bind_reason='new_identity', line_reason='every_line_own'))

    def add(self, key, start, end):
        cue = self.line(key, start, end)
        self.cues.append(cue)
        self.voices[cue['speaker']] = dict(line_reference=dict(cue_id=key))
        self.evidence[key] = dict(events=dict(Speech=.8))
        self.sound[key] = dict(hz=262., db=-20., clipped=False)
        self.scores[key] = (.75, .75)
        self.turns[0]['end'] = max(self.turns[0]['end'], end+1)
        return cue

    def direct(self):
        """Line 2 as an ordinary utterance with its own events."""
        for key in ('split_parent', 'split_reason', 'words'):
            del self.cues[1][key]
        self.evidence['2'] = dict(events=dict(Speech=.8))

    def similarity(self, cue, donor):
        self.compared.append((cue['id'], donor['id']))
        trimmed = [c['line_reference']['source_interval'] != [c['start'], c['end']] for c in (cue, donor)]
        self.assertEqual(trimmed[0], trimmed[1])
        return self.scores[cue['id']][trimmed[0]]

    def run_scene(self):
        return continue_new_voice(self.cues, self.cues, self.turns, self.voices, self.lending, self.evidence,
                                  self.report, lambda c: self.sound[c['id']], self.similarity)

    def loans(self):
        return {key: pick['donor']['id'] for key, pick in self.run_scene()[0].items()}

    def assert_not_compared(self):
        self.assertEqual(self.run_scene(), ({}, {}))
        self.assertEqual(self.compared, [])

    def test_split_line_reuses_the_reference_beside_it(self):
        picks, audit = self.run_scene()
        self.assertEqual(set(picks), {'2'})
        self.assertIs(picks['2']['donor'], self.cues[0])
        self.assertEqual(audit['2'], dict(donor='1', source_hz=258.1, donor_hz=266.7, cosine=.717,
                                          trimmed_cosine=.731, event_parent='p', lines=2))
        self.assertEqual(self.compared, [('2', '1')]*2)

    def test_loan_passes_the_existing_scene_admission(self):
        pick = self.run_scene()[0]['2']
        cue = self.cues[1]
        cue['speaker'] = 'line-1'
        cue['voice_source'].update(mode='borrowed-reference', donor_cue_id='1',
                                   **{k: pick[k] for k in ('same_raw_label', 'pitch_mismatch', 'label_relation')})
        rows = {c['id']: c for c in self.cues}
        self.assertIs(borrowed_voice(cue, self.voices, rows), self.voices['line-1'])
        cue['voice_source']['bank_ident'] = 'speaker-2'
        self.assertIsNone(borrowed_voice(cue, self.voices, rows))

    def test_cleaner_line_lends(self):
        self.direct()
        self.evidence['1']['events']['Speech'] = .6
        self.assertEqual(self.loans(), {'1': '2'})

    def test_existing_lender_never_borrows(self):
        self.lending = {'2'}
        self.assert_not_compared()
        self.direct()
        self.assertEqual(self.loans(), {'1': '2'})

    def test_split_line_alone_never_lends(self):
        self.cues[0].update(split_parent='p', split_reason='window_clause')
        self.assert_not_compared()

    def test_one_disputed_line_rejects_the_passage(self):
        self.add('3', 18.7, 22.7)
        self.assertEqual(self.loans(), {'2': '1', '3': '1'})
        self.scores['3'] = (.69, .75)
        self.assertEqual(self.loans(), {})

    def test_whole_and_trimmed_matches_are_both_needed(self):
        for scores in ((.699, .8), (.8, .699), (None, .8), (.8, None), (float('nan'), .8), (.8, float('nan'))):
            with self.subTest(scores=scores):
                self.scores['2'] = scores
                self.assertEqual(self.loans(), {})

    def test_unclear_or_mixed_line_is_not_compared(self):
        changes = [{k: True} for k in ('unclear', 'overlapped', 'turn_overlap', 'overlap_relaxed', 'overlap_intervals',
                                       'singing', 'nonverbal', 'isolated_reply', 'separate_reply', 'caption_fallback')]
        changes += [dict(probability=.69), dict(language='en'), dict(text=''), dict(text='Он сказал: «Добрый вечер»'),
                    dict(text='— Добрый вечер. — Здравствуйте.'), dict(local_speaker='B'), dict(source_cue_ids=['1', 'x']), dict(speaker='speaker-1')]
        for index in (0, 1):
            for change in changes:
                with self.subTest(line=index+1, change=change):
                    self.setUp()
                    self.cues[index].update(change)
                    self.assert_not_compared()

    def test_only_an_undisputed_new_identity_is_continued(self):
        for change in (dict(bind_reason='ambiguous'), dict(bind_reason='bound_existing'), dict(bank_ident=None),
                       dict(bank_ident='speaker-2'), dict(line_reason='merged_label'), dict(mode='bank')):
            with self.subTest(change=change):
                self.setUp()
                self.cues[1]['voice_source'].update(change)
                self.assert_not_compared()
        self.setUp()
        self.report['speaker_binding_evidence']['local_decisions']['A']['reason'] = 'ambiguous'
        self.assert_not_compared()
        self.setUp()
        self.cues[0]['film_speaker'], self.cues[1]['film_speaker'] = 'F1', 'F2'
        self.assert_not_compared()

    def test_parent_events_must_be_present_and_clean(self):
        for change in (dict(events=None), dict(events=dict(Speech=.4)), dict(reason='sigh'),
                       dict(events=dict(Speech=.8, Shout=.04))):
            with self.subTest(change=change):
                self.setUp()
                self.evidence['p'].update(change)
                self.assert_not_compared()
        for change in (dict(id='other'), dict(speaker='B'), dict(overlapped=True), dict(end=18.), dict(words=[])):
            with self.subTest(change=change):
                self.setUp()
                self.parent.update(change)
                self.assert_not_compared()
        self.setUp()
        del self.evidence['1']
        self.assert_not_compared()

    def test_discontinuity_ends_the_passage(self):
        self.direct()
        for change in (dict(start=14.6, end=19.1), dict(start=14.08, end=17.)):
            with self.subTest(change=change):
                self.cues[1].update(change)
                self.cues[1]['line_reference']['source_interval'] = [change['start'], change['end']]
                self.assert_not_compared()
        self.setUp()
        self.turns.append(dict(start=14.02, end=14.06, speaker='S1'))
        self.assert_not_compared()
        self.setUp()
        self.cues.append(dict(id='x', start=14.01, end=14.07))
        self.assert_not_compared()

    def test_reference_must_be_exactly_the_line(self):
        for span in ([14.2, 18.58], [14.08, 18.4], [14., 18.58], None):
            with self.subTest(span=span):
                self.cues[1]['line_reference']['source_interval'] = span
                self.assert_not_compared()

    def test_sound_must_agree_before_any_embedding(self):
        for change in (dict(hz=300.), dict(hz=None), dict(db=-27.), dict(clipped=True)):
            with self.subTest(change=change):
                self.setUp()
                self.sound['2'].update(change)
                self.assert_not_compared()
        self.sound['2'] = None
        self.assert_not_compared()

    def test_comparisons_are_bounded(self):
        for i in range(2, NEW_VOICE_LINE_LIMIT):
            self.add(str(i+1), 18.7+4.1*(i-2), 22.7+4.1*(i-2))
        self.assertEqual(len(self.loans()), NEW_VOICE_LINE_LIMIT-1)
        self.assertEqual(len(self.compared), 2*(NEW_VOICE_LINE_LIMIT-1))
        self.compared = []
        i = NEW_VOICE_LINE_LIMIT
        self.add(str(i+1), 18.7+4.1*(i-2), 22.7+4.1*(i-2))
        self.assert_not_compared()


if __name__ == '__main__':
    unittest.main()
