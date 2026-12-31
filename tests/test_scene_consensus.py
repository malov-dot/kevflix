"""CPU-only checks for selecting and reusing a three-line scene reference."""
import unittest

import numpy as np

from relay.scene_consensus import confirmed_group, frozen_match, verify_trimmed


class SceneConsensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rate = 16000
        cls.speech = (.05*np.sin(np.arange(13*cls.rate)*2*np.pi*150/cls.rate))[:, None]

    def setUp(self):
        self.known = {
            'actor': dict(embedding_space='movie', embedding=[1., 0., 0.]),
            'rival': dict(embedding_space='movie', embedding=[0., 0., 1.]),
        }
        self.cues = [
            dict(id=key, start=t, end=t+2.5, speech_start=t, speech_end=t+2.5,
                 voice_source=dict(local_speaker='A', bank_ident='actor', mode='line-own',
                                   bind_reason='new_identity'))
            for key, t in zip('abcd', (11., 14., 17., 20.))]
        self.items = [(c, dict(hz=150., db=-24.), dict(Speech=.85), 'A') for c in self.cues[:3]]
        self.turns = [dict(start=10., end=23., speaker='A')]
        self.span = (20.1, 22.4)
        self.vectors = {'a':[1., 0., 0.], 'b':[1., .05, 0.], 'c':[1., -.2, 0.],
                        'd':[1., .1, 0.], 'solo':[1., .12, 0.]}

    def probe(self, cue):
        if (cue['start'], cue['end']) == self.span:
            self.assertEqual((cue['speech_start'], cue['speech_end']), self.span)
            return self.vectors['solo']
        return self.vectors[cue['id']]

    def group(self):
        return confirmed_group(self.items, 'actor', self.known, self.probe, 3., 8.,
                               self.speech, self.rate, 10., self.cues, self.turns)

    def trimmed(self, **events):
        return verify_trimmed(self.cues[3], self.span, 'actor', {'Speech': .85, **events},
                              self.cues[:2], self.known, self.probe)

    def assert_rejected(self):
        self.assertIsNone(self.group())
        self.assertFalse(self.trimmed())

    def test_best_matching_pair_needs_the_third_line(self):
        a, b, features, raw, verified = self.group()
        self.assertEqual({a['id'], b['id']}, {'a', 'b'})
        self.assertEqual((features['hz'], raw, verified), (150., 'A', {'a', 'b', 'c'}))
        self.items.pop()
        self.assertIsNone(self.group())

    def test_missing_or_malformed_actor_embedding(self):
        self.known['actor'].pop('embedding')
        self.assert_rejected()
        for bad in (None, [], [1., 0.], [0., 0., 0.], [float('nan'), 0., 0.],
                    [1., float('inf'), 0.], ['bad', 0., 0.], [[1., 0., 0.]]):
            with self.subTest(anchor=bad):
                self.known['actor']['embedding'] = bad
                self.assert_rejected()

    def test_comparable_rival_required(self):
        del self.known['rival']
        self.assert_rejected()
        for bad in ([0., 1.], [0., 0., 0.], [float('nan'), 0., 1.]):
            with self.subTest(rival=bad):
                self.known['rival'] = dict(embedding_space='movie', embedding=bad)
                self.assert_rejected()

    def test_embedding_spaces_cannot_be_mixed_or_omitted(self):
        self.known['rival'].update(reference_vectors=[[0., 0., 1.]], reference_vectors_space='old')
        self.assert_rejected()
        self.known['rival'].pop('reference_vectors')
        self.known['rival']['embedding_space'] = 'other'
        self.assert_rejected()
        self.known['rival'].pop('embedding_space')
        self.known['actor'].pop('embedding_space')
        self.assert_rejected()

    def test_close_rival_centroid_or_reference_vetoes(self):
        self.known['rival']['embedding'] = [1., .02, 0.]
        self.assert_rejected()
        self.known['rival'].update(embedding=[0., 0., 1.], reference_vectors=[[1., .02, 0.]],
                                   reference_vectors_space='movie')
        self.assert_rejected()

    def test_invalid_probe_cannot_supply_a_donor(self):
        for bad in (None, [float('nan'), 0., 0.], [0., 0., 1.]):
            with self.subTest(vector=bad):
                self.vectors['a'] = bad
                self.assert_rejected()

    def test_split_reply_and_overlap_cannot_vote_or_reuse(self):
        for flag in ('split_parent', 'separate_reply', 'isolated_reply', 'overlapped',
                     'overlap_relaxed', 'turn_overlap', 'overlap_intervals'):
            with self.subTest(flag=flag):
                self.cues[2][flag] = self.cues[3][flag] = True
                self.assert_rejected()
                del self.cues[2][flag], self.cues[3][flag]

    def test_other_speaker_in_padding_blocks_the_trio(self):
        self.turns.append(dict(start=13.52, end=13.55, speaker='B'))
        self.assertIsNone(self.group())

    def test_trimmed_requires_a_proper_subspan_and_two_donors(self):
        self.assertFalse(verify_trimmed(self.cues[3], self.span, 'actor', dict(Speech=.9),
                                        self.cues[:1], self.known, self.probe))
        for span in (None, (20.,), (20., 22.5), (19.9, 22.4), (20.1, 22.6), (22., 21.)):
            with self.subTest(span=span):
                self.span = span
                self.assertFalse(self.trimmed())

    def test_trimmed_requires_whole_clip_and_independent_solo_probe(self):
        self.assertTrue(self.trimmed())
        self.assertEqual((self.cues[3]['start'], self.cues[3]['end']), (20., 22.5))
        self.assertFalse(self.trimmed(Speech=.25))
        self.assertFalse(self.trimmed(Whispering=.1))
        self.assertFalse(self.trimmed(Speech=float('nan')))
        for key in ('d', 'solo'):
            original = self.vectors[key]
            for bad in (None, [float('nan'), 0., 0.], [0., 0., 1.], [.8, -.6, 0.]):
                with self.subTest(key=key, vector=bad):
                    self.vectors[key] = bad
                    self.assertFalse(self.trimmed())
            self.vectors[key] = original


class FrozenMatch(unittest.TestCase):
    @staticmethod
    def vector(score):
        """Unit vector with this exact cosine against the horizontal probe."""
        return [score, (1.-score**2)**.5]

    def setUp(self):
        self.cue = dict(start=12., end=14.)
        self.decision = dict(decision='actor', reason='bound_existing', best=.82, margin=.47)
        self.intervals = [[1., 3.], [5., 7.]]
        self.parts = [dict(index=i, interval=span.copy()) for i,span in enumerate(self.intervals, 1)]
        self.refs = [self.vector(s) for s in (.67, .56, .75, 1.)]
        self.actor = dict(embedding_space='movie', embedding=self.vector(.85),
                          voice=dict(source_intervals=self.intervals, reference_sha256='a'*64),
                          reference_vectors_space='movie', reference_vectors_sha256='a'*64,
                          reference_vectors=self.refs, reference_vectors_components=self.parts)
        self.known = dict(actor=self.actor, rival=dict(embedding_space='movie', embedding=self.vector(.2)))

    def match(self):
        return frozen_match(self.cue, 'actor', [2., 0.], self.known, self.decision)

    def test_scores_use_the_full_reference_and_both_original_donors(self):
        self.assertEqual(self.match(), dict(identity=.85, margin=.65, reference=.67,
                                            donor_scores=[.56, .75], donor_intervals=self.intervals))
        # An excellent extra sliding window must never replace a weak donor.
        for index, score in enumerate((.619, .549, .549)):
            with self.subTest(index=index):
                original = self.refs[index]
                self.refs[index] = self.vector(score)
                self.assertIsNone(self.match())
                self.refs[index] = original
        self.actor['embedding'] = self.vector(.699)
        self.assertIsNone(self.match())

    def test_missing_or_misindexed_components(self):
        for parts in (None, self.parts[:1], self.parts[::-1], [None, self.parts[1]],
                      [self.parts[0], dict(index=2, interval=[5., 7.01])],
                      [self.parts[0], dict(index=3, interval=[5., 7.])]):
            with self.subTest(parts=parts):
                self.actor['reference_vectors_components'] = parts
                self.assertIsNone(self.match())

    def test_reference_digest_and_space_must_match(self):
        self.actor['reference_vectors_sha256'] = 'b'*64
        self.assertIsNone(self.match())
        self.actor['reference_vectors_sha256'] = self.actor['voice']['reference_sha256'] = None
        self.assertIsNone(self.match())
        self.actor['reference_vectors_sha256'] = self.actor['voice']['reference_sha256'] = 'a'*64
        self.actor['reference_vectors_space'] = 'other'
        self.assertIsNone(self.match())

    def test_reject_invalid_or_missing_donor_vectors(self):
        for bad in (None, [0.,0.], [1.,0.,0.], [float('nan'),0.]):
            with self.subTest(vector=bad):
                self.refs[2] = bad
                self.assertIsNone(self.match())
        self.actor['reference_vectors'] = self.refs[:2]
        self.assertIsNone(self.match())

    def test_donors_must_be_disjoint_and_precede_the_probe(self):
        for span in ([2.99, 5.], [5., 5.], [11., 12.01], [12., 14.], [15., 17.]):
            with self.subTest(span=span):
                self.intervals[1] = self.parts[1]['interval'] = span
                self.assertIsNone(self.match())

    def test_strongest_rival_must_lose_to_actor_and_both_donors(self):
        self.known['other'] = dict(embedding_space='movie', embedding=self.vector(.32))
        self.assertIsNone(self.match())  # actor margin .53, weaker donor margin only .24
        self.refs[1] = self.vector(.8)
        self.assertIsNotNone(self.match())
        self.known['other']['embedding'] = self.vector(.46)
        self.assertIsNone(self.match())  # both donors win, actor margin only .39

    def test_requires_rival_embedding_but_no_second_frozen_voice(self):
        rival = self.known.pop('rival')
        self.assertIsNone(self.match())
        self.known['rival'] = dict(rival, embedding_space='other')
        self.assertIsNone(self.match())
        self.known['rival'] = dict(rival, reference_vectors=[self.vector(.05)],
                                   reference_vectors_space='movie')
        self.assertIsNone(self.match())

    def test_unreliable_binding_or_disputed_clip_cannot_reuse(self):
        for change in (dict(best=.779), dict(margin=.399), dict(decision='rival'),
                       dict(reason='known_ok')):
            with self.subTest(change=change):
                original = self.decision
                self.decision = dict(original, **change)
                self.assertIsNone(self.match())
                self.decision = original
        for change in (dict(end=12.89), dict(separate_reply=True), dict(split_parent='parent')):
            with self.subTest(change=change):
                original = self.cue
                self.cue = dict(original, **change)
                self.assertIsNone(self.match())
                self.cue = original
