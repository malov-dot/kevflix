"""Consecutive lines keep a frozen voice only on acoustic agreement."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from relay import movie_voices

RATE = 16000
DIRECT = [.8, 0., .3, .52]      # matches the frozen sample on its own
MODERATE = [.8, 0., .08, .594]  # same actor, just below the general floor


class ContinuedRun(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/'voice.wav'
        self.samples = .1*np.sin(np.arange(RATE*20)*.047)
        sf.write(path, self.samples[:RATE*3], RATE)
        self.actor = 'speaker-001'
        self.row = dict(voice=dict(reference=str(path), reference_sha256='digest', source_intervals=[[0, 3]]),
                        reference_vectors_sha256='digest', reference_vectors_version=4,
                        embedding_space='native', reference_vectors_space='native',
                        embedding=[1., 0., 0., 0.], reference_vectors=[[.6, 0., .8, 0.]]*3)
        self.known = {self.actor: self.row,
                      'speaker-002': dict(embedding_space='native', embedding=[0., 1., 0., 0.])}
        self.bind = {'A': dict(reason='bound_existing', decision=self.actor, best=.80, margin=.3)}
        self.turns = [dict(start=7., end=19., speaker='A')]
        self.cues, self.vectors, self.hz, self.evidence = [], {}, {}, {}
        self.extra = []
        self.reference_hz = 100.
        self.add('one', 8., 10.2, DIRECT, 105.)
        self.add('line', 11., 13., MODERATE, 104.)
        self.add('two', 13.8, 16.2, DIRECT, 106.)

    def add(self, ident, start, end, vector, hz):
        """Every line has its own length, so the pitch stub can recognise it."""
        self.cues.append(dict(id=ident, start=start, end=end, basis='audio', language='ru', probability=.95,
                              speaker='line-'+ident, local_speaker='A',
                              voice_source=dict(mode='line-own', bank_ident=self.actor, local_speaker='A',
                                                bind_reason='bound_existing')))
        self.vectors[ident] = vector
        self.hz[ident] = hz
        self.evidence[ident] = dict(events={'Speech': .85})

    def cue(self, ident):
        return next(c for c in self.cues if c['id'] == ident)

    def run_lines(self, consensus=True):
        cues = copy.deepcopy(self.cues)
        lengths = {round(c['end']*RATE)-round(c['start']*RATE): self.hz[c['id']] for c in cues}
        lengths[RATE*3] = self.reference_hz
        self.report = dict(speaker_binding_evidence=dict(local_decisions=self.bind), speaker_evidence=[])
        self.calls = []

        def probe(c):
            self.calls.append(c['id'])
            return self.vectors[c['id']]
        bank = SimpleNamespace(known=self.known, voice=lambda key: self.known[key]['voice'])
        cuts = movie_voices.assign(cues, bank, self.evidence, self.turns, self.samples, RATE, 0.,
                                   lambda x, sr: lengths[len(x)], probe, self.report, 3., 8.,
                                   all_cues=cues+self.extra, consensus=consensus)
        self.assertFalse(cuts)
        return {c['id']: c for c in cues}

    def check(self, *accepted, **options):
        result = self.run_lines(**options)
        self.assertEqual({k for k, c in result.items() if c['speaker'] == self.actor}, set(accepted))
        for key, c in result.items():
            if key not in accepted:
                self.assertEqual(c['speaker'], 'line-'+key)
                self.assertEqual(c['voice_source']['mode'], 'line-own')
        return result

    def test_matching_run_keeps_the_frozen_voice_without_extra_inference(self):
        self.check('one', 'two', consensus=False)
        result = self.check('one', 'line', 'two')
        self.assertEqual(self.calls, ['one', 'line', 'two'])
        self.assertEqual(result['line']['voice_source']['reference_pitch'], 100.)
        proof = self.report['movie_voices']['line']['confirmed_base']
        self.assertEqual(proof['corroboration'], 'matched_run')
        self.assertEqual(proof['matched_cue_ids'], ['one', 'two'])

    def test_two_speakers_with_one_label_stay_separate(self):
        self.vectors['line'] = [.7, .6, .15, .35]    # close to a known rival
        self.check('one', 'two')
        self.vectors['line'] = [.3, 0., .5, .81]     # an actor missing from the bank
        self.check('one', 'two')

    def test_one_disputed_line_discredits_the_shared_label(self):
        self.add('other', 17., 18.8, [.3, 0., .5, .81], 104.)
        self.check('one', 'two')
        self.vectors['other'] = MODERATE
        self.check('one', 'line', 'two', 'other')

    def test_label_and_recovered_lines_are_not_evidence(self):
        self.vectors['two'] = MODERATE
        self.check('one')
        self.vectors['one'] = MODERATE
        self.check()

    def test_rival_is_required(self):
        self.known.pop('speaker-002')
        self.check('one', 'two')

    def test_stale_bank_cannot_extend_a_voice(self):
        for key, value in (('reference_vectors_sha256', 'changed'), ('reference_vectors_space', 'old'),
                           ('reference_vectors_version', 3)):
            with self.subTest(key):
                saved, self.row[key] = self.row[key], value
                self.check('one', 'two')
                self.row[key] = saved
        self.row['voice']['source_intervals'] = [[8., 11.]]
        self.check('one', 'two')

    def test_reply_or_other_voice_ends_the_run(self):
        self.cue('line')['separate_reply'] = True
        self.check('one', 'two')
        self.cue('line').pop('separate_reply')
        self.extra = [dict(id='reply', start=10.3, end=10.9)]
        self.check('one', 'two')
        self.extra = []
        self.turns.append(dict(start=10.4, end=10.7, speaker='B'))
        self.check('one', 'two')

    def test_short_line_needs_a_stronger_sample_match(self):
        self.cue('line').update(end=12.3)
        self.cue('two').update(start=13.1, end=15.5)
        self.check('one', 'two')
        self.vectors['line'] = [.8, 0., .18, .572]
        self.check('one', 'line', 'two')

    def test_high_voice_is_never_forced_onto_a_low_sample(self):
        for hz in (126., 170., 210., None):
            with self.subTest(hz):
                self.hz['line'] = hz
                self.check('one', 'two')

    def test_genuine_high_voice_keeps_its_own_high_sample(self):
        self.reference_hz = 220.
        self.hz.update(one=225., line=230., two=218.)
        result = self.check('one', 'line', 'two')
        self.assertEqual(result['line']['voice_source']['reference_pitch'], 220.)

    def test_acting_is_not_flattened(self):
        for label in ('Shout', 'Whispering', 'Yell', 'Bellow', 'Screaming'):
            with self.subTest(label):
                self.evidence['line'] = dict(events={'Speech': .85, label: .05})
                self.check('one', 'two')


if __name__ == '__main__':
    unittest.main()
