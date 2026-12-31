"""A short reply whose label pick failed is compared once more over its whole turn."""
import unittest
from unittest import mock

from relay import borrowed_reference
from relay.borrowed_reference import borrowed_voice, check_reply_donors, choose_reference_donors


def line(key, start, end, label, hz, **extra):
    return dict(dict(id=key, start=start, end=end, words=[dict(start=start, end=end, text='x')], language='ru',
                     probability=.9, local_speaker=label, speaker='line-'+key, f0_median_hz=hz,
                     voice_source=dict(mode='line-own', line_reason='known_ok')), **extra)


class ShortReplyTurnProbe(unittest.TestCase):
    def setUp(self):
        self.other = line('other', 7., 9., 'B', 110., line_reference=dict(cue_id='other', source_interval=[7., 9.]))
        self.hello = line('hello', 10., 10.6, 'A', 150.)
        self.reply = line('reply', 11.2, 13.2, 'A', 155.,
                          line_reference=dict(cue_id='reply', source_interval=[11.2, 13.2]))
        self.cues = [self.other, self.hello, self.reply]
        self.turns = [dict(start=7., end=9., speaker='r2'), dict(start=9.9, end=10.8, speaker='r1'),
                      dict(start=11.2, end=13.2, speaker='r1')]
        self.refused = {'hello': 'reference_too_short'}
        self.scores = dict(clipped=.5, whole=.7, other=.2)

    def check(self, matched, *, neighbors=None, probed=None):
        """probed: whether the whole turn may be compared at all (default: only when it matches)."""
        usable = lambda c: c['id'] not in self.refused
        picks = choose_reference_donors(self.cues, set(self.refused), usable, self.turns, strict=True)
        self.assertEqual(picks['hello']['donor']['id'], 'reply')
        self.calls = []
        def similarity(cue, donor):
            whole = (cue['start'], cue['end']) == (9.9, 10.8)
            self.calls.append((whole, donor['id']))
            return self.scores['other' if donor['id'] == 'other' else 'whole' if whole else 'clipped']
        decision = check_reply_donors(self.cues, picks, self.turns, self.refused, set(), {}, similarity, usable,
                                      neighbors=self.cues if neighbors is None else neighbors)['hello']
        self.assertEqual('hello' in picks, matched)
        self.assertEqual(decision['result'], 'matched' if matched else 'original')
        self.assertEqual(any(whole for whole, _ in self.calls), matched if probed is None else probed)
        return picks.get('hello'), decision

    def test_whole_turn_match_is_admitted_with_bounded_comparisons(self):
        pick, decision = self.check(True)
        self.assertEqual(self.calls, [(False, 'reply'), (True, 'reply'), (True, 'other')])
        self.assertEqual(decision['probe_span'], [9.9, 10.8])
        self.assertEqual(decision['similarities'], {'reply': .5})
        self.hello['voice_source'].update(mode='borrowed-reference', donor_cue_id='reply',
            same_raw_label=pick['same_raw_label'], pitch_mismatch=pick['pitch_mismatch'],
            label_relation=pick['label_relation'])
        self.hello['speaker'] = 'line-reply'
        voice = dict(line_reference=self.reply['line_reference'])
        self.assertIs(borrowed_voice(self.hello, {'line-reply': voice}, {c['id']: c for c in self.cues}), voice)

    def test_clipped_match_needs_no_second_comparison(self):
        self.scores['clipped'] = .7
        self.check(True, probed=False)

    def test_labels_and_pitch_never_replace_a_voice_match(self):
        for score in (.639, None, float('nan')):
            with self.subTest(score=score):
                self.scores['whole'] = score
                self.check(False, probed=True)

    def test_nearby_voice_must_be_clearly_different(self):
        for score in (.6, None):
            with self.subTest(score=score):
                self.scores['other'] = score
                self.check(False, probed=True)

    def test_unsafe_reply_is_not_probed(self):
        for change in (dict(overlap_intervals=[[10., 10.1]]), dict(singing=True), dict(local_speaker=None),
                       dict(probability=.5), dict(language='en'), dict(voice_source=dict(line_reason='merged_label'))):
            with self.subTest(change=change):
                saved = dict(self.hello)
                self.hello.update(change)
                self.check(False)
                self.hello.clear()
                self.hello.update(saved)
        self.refused['hello'] = 'reference_not_one_raw_speaker'
        self.check(False)

    def test_second_voice_at_the_edge_of_the_turn_is_not_probed(self):
        self.turns.append(dict(start=10.7, end=10.9, speaker='r2'))
        self.check(False)

    def test_donor_must_be_a_clean_full_reply(self):
        intruder = line('intruder', 12.5, 12.8, 'B', 110.)
        self.check(False, neighbors=self.cues+[intruder])
        self.reply['voice_source']['line_reason'] = 'merged_label'
        self.check(False)
        self.reply['voice_source']['line_reason'] = 'known_ok'
        self.reply['line_reference']['source_interval'] = [11.2, 12.4]
        self.check(False)

    def test_distant_donor_is_not_probed(self):
        self.reply.update(start=13., end=15., words=[dict(start=13., end=15., text='x')],
                          line_reference=dict(cue_id='reply', source_interval=[13., 15.]))
        self.turns[-1] = dict(start=13., end=15., speaker='r1')
        self.check(False)

    def test_window_limit_and_callers_without_neighbors(self):
        self.check(False, neighbors=())
        with mock.patch.object(borrowed_reference, 'REPLY_PROBE_LIMIT', 0):
            self.check(False)


if __name__ == '__main__':
    unittest.main()
