"""A missing short reply must survive both adjacent removal pads."""
import unittest

import numpy as np

from relay import cinematic, kept_speech
from relay.speech_activity import merge_intervals


class IsolatedTurns(unittest.TestCase):
    rate = 16000
    origin = 10.

    def setUp(self):
        self.stem = np.full((self.rate*4,2), .12, dtype=np.float32)
        self.generated = np.zeros_like(self.stem)
        self.generated[self.samples(10.5,11.9)] = .1
        self.generated[self.samples(12.3,13.5)] = .1
        self.turns = [dict(start=10.5,end=12.,speaker='A'),dict(start=12.,end=12.25,speaker='B'),
                      dict(start=12.25,end=13.5,speaker='A')]
        self.placed = [(self.turns[0].copy(),dict(start=10.5,end=11.9)),
                       (self.turns[2].copy(),dict(start=12.3,end=13.5))]
        padded = [span for cue,_ in self.placed for span in
                  cinematic.take_removal_intervals(self.stem,cue,self.origin,self.rate)]
        self.intervals,_,_ = kept_speech.carve(padded,[(c['start'],c['end']) for c,_ in self.placed],
            self.turns,stem=self.stem,origin=self.origin,rate=self.rate)

    def samples(self,a,b):
        return slice(round((a-self.origin)*self.rate),round((b-self.origin)*self.rate))

    def holes(self,committed=(),end=14.):
        return kept_speech.isolated_turns(self.intervals,self.placed,committed,self.turns,10.,end,
            stem=self.stem,generated=self.generated,rate=self.rate,origin=self.origin)

    def test_short_interjection_survives_but_neither_dub_changes(self):
        def mix(spans):
            mask = cinematic.activity_replacement_envelope(len(self.stem),self.rate,self.origin,
                                                          merge_intervals(spans))
            return cinematic.replace_dialogue(self.stem,self.stem,self.generated,mask)[0]
        before = mix(self.intervals)
        holes = self.holes()
        self.assertEqual(holes,[(12.01,12.24)])
        after = mix(kept_speech.subtract(self.intervals,holes))
        core = self.samples(12.01,12.24)
        np.testing.assert_array_equal(before[core],0.)
        np.testing.assert_array_equal(after[core],self.stem[core])
        for a,b in [(10.,12.),(12.25,14.)]:
            np.testing.assert_array_equal(after[self.samples(a,b)],before[self.samples(a,b)])

    def test_source_claim_or_english_take_always_wins(self):
        self.assertFalse(self.holes([dict(start=12.15,end=12.2)]))
        self.assertFalse(self.holes([dict(start=13.,end=14.,source_start=12.1,source_end=12.2)]))
        self.assertFalse(self.holes([dict(start=13.,end=14.,authorized_audio_spans=[[12.,12.2]])]))
        self.placed[0][1]['end']=12.05
        self.assertFalse(self.holes())
        self.placed[0][1]['end']=11.9
        self.generated[self.samples(12.15,12.16),1]=.05
        self.assertFalse(self.holes())
        self.generated[:]=0
        self.placed[0][0]['end']=12.08
        self.assertFalse(self.holes())

    def test_reject_ambiguous_or_absent_evidence(self):
        self.assertFalse(self.holes(end=12.2))
        for label in (None,'','A'):
            self.turns[1]['speaker']=label
            self.assertFalse(self.holes())
        self.turns[1]['speaker']='B'
        self.turns.append(dict(start=10.,end=12.1,speaker='C'))
        self.assertFalse(self.holes())
        self.turns.pop()
        self.stem[self.samples(12.,12.25)]=0
        self.assertFalse(self.holes())

    def test_reject_unbracketed_or_already_preserved_turn(self):
        self.placed.pop()
        self.assertFalse(self.holes())
        carried=dict(start=12.3,end=13.5,source_start=12.25,source_end=13.5)
        self.assertTrue(self.holes([carried]))
        self.intervals=[(10.5,12.),(12.25,13.5)]
        self.assertFalse(self.holes([carried]))
