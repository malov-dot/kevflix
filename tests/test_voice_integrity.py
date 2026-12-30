"""Offline CPU tests of voice selection and original-audio protection."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from relay import actor_pipeline as ap, actor_beta_hook as beta
from relay.voice_integrity import VoiceCheck, defect, narrow, profile


class VoiceIntegrity(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rate = 16000
        t = np.arange(self.rate*2)/self.rate
        self.speech = sum(.1*np.sin(2*np.pi*hz*t) for hz in (200,400,800,1600,5200))
        self.phone = sosfilt(butter(5, [500,2550], btype='bandpass', fs=self.rate, output='sos'), self.speech)
        self.clean = self.write('base',self.speech)
        self.bad = self.write('thin', self.phone)
        self.cue = dict(id='a',language='ru',start=0.,end=2.)
        self.receipt = dict(engine='VoxCPM2/audio.cpp', voice=dict(reference=self.clean),
                            requested_text='Come with me', seconds=2.)
        self.guard = VoiceCheck('ru')

    def write(self, name, samples):
        path = self.root / (name+'.wav')
        sf.write(path, samples, self.rate)
        return str(path)

    def test_severe_band_loss_but_not_quieter_or_higher(self):
        p = profile(self.speech,self.rate)
        q = profile(self.phone,self.rate)
        self.assertTrue(narrow(q))
        self.assertEqual(defect(p,q),'bandwidth_loss')
        self.assertIsNone(defect(q,q))
        self.assertIsNone(defect(p,profile(self.speech*.1,self.rate)))
        self.assertIsNone(defect(p,profile(self.speech[::2],self.rate)))
        self.assertIsNone(profile(np.zeros(self.rate),self.rate))
        self.assertIsNone(profile(self.speech[:6400],self.rate))

    def test_harmonic_loss_needs_a_voiced_reference(self):
        p = profile(self.speech,self.rate)
        q = profile(np.random.default_rng(42).normal(0,.1,self.rate),self.rate)
        self.assertEqual(defect(p,q),'lost_voicing')
        self.assertIsNone(defect(q,q))

        thin = dict(p, low=-23,regular=.59,weak=.40,strong=.70)
        self.assertEqual(defect(p,thin),'thin_irregular_voice')
        self.assertIsNone(defect(p,dict(thin,weak=.1)))
        self.assertIsNone(defect(p,dict(thin,strong=p['strong'])))

    def test_register_outlier_requires_reliable_non_octave_evidence(self):
        p = profile(self.speech,self.rate)
        self.assertAlmostEqual(p['pitch'],200,delta=4)
        for hz in (148,295):
            self.assertEqual(defect(p,dict(p,pitch=hz)),'register_shift')
        for hz in (None,100,185,207,225):
            self.assertIsNone(defect(p,dict(p,pitch=hz)))
        self.assertIsNone(defect(dict(p,regular=.58),dict(p,pitch=145)))

    def test_large_register_change_needs_independent_spectral_evidence(self):
        p = profile(self.speech,self.rate)
        ref = dict(p,pitch=145,fundamental=150)
        up = dict(p,pitch=285,fundamental=275)
        self.assertEqual(defect(ref,up),'register_shift')
        self.assertIsNone(defect(ref,dict(up,fundamental=None)))

    def test_exclusions_and_missing_evidence(self):
        for extra in (dict(language='en'),dict(singing=True),dict(turn_overlap=True),
                      dict(voice_source={'delivery':'whisper'}),dict(voice_source={'delivery':'yell'})):
            self.assertIsNone(self.guard.issue(dict(self.cue,**extra),self.bad,self.receipt))
        for extra in (dict(canonical_id='prior'),dict(engine='other'),dict(voice={}),
                      dict(voice=dict(reference=str(self.root/'missing')))):
            self.assertIsNone(self.guard.issue(self.cue,self.bad,dict(self.receipt,**extra)))
        self.assertEqual(self.guard.issue(dict(self.cue,language='es'),self.bad,self.receipt),'bandwidth_loss')

    def choose(self, first, second):
        render = Mock(return_value=(second, self.receipt))
        def judge(path, receipt):
            return dict(error=0., readback='Come with me',
                        voice_issue=self.guard.issue(self.cue,path,receipt))
        result = ap.choose_take(first,self.receipt,2.2,render=render,fit=lambda *t:t,
                                check=judge,seeds=(7,))
        return result, render.call_count

    def test_same_words_clean_retry_and_no_extra_work_on_good_audio(self):
        (path, receipt), calls = self.choose(self.bad,self.clean)
        self.assertEqual((path,calls),(self.clean,1))
        self.assertEqual(receipt['seed_retry']['attempts'][0]['voice_issue'],'bandwidth_loss')
        self.assertEqual(self.choose(self.clean,self.bad)[1],0)

    def test_cannot_trade_tone_for_corrupt_words_or_missing_ending(self):
        for change in (dict(critical=True),dict(readback='Come'),dict(error=.7),
                       dict(readback=None),dict(voice_unmeasured=True)):
            def judge(path, receipt):
                result = dict(error=0.,readback='Come with me')
                if path == self.clean:
                    result.update(change)
                else:
                    result.update(voice_issue='lost_voicing')
                return result
            path, receipt = ap.choose_take(self.bad,self.receipt,2.2,
                render=lambda seed:(self.clean,self.receipt),fit=lambda *t:t,check=judge,seeds=(7,))
            self.assertTrue(receipt['voice_retry_unsafe'])
            self.assertFalse(receipt['seed_retry']['accepted'])
            self.assertEqual(path,self.bad)

    def test_bad_alternate_does_not_force_good_primary_to_original(self):
        path,receipt = ap.choose_take(self.clean,self.receipt,1.99,
            render=lambda seed:(self.bad,dict(self.receipt,seconds=1.9)),fit=lambda *t:t,
            check=lambda p,r:dict(error=0.,readback='Come with me',
                                  voice_issue=self.guard.issue(self.cue,p,r)),seeds=(7,))
        self.assertEqual(path,self.clean)
        self.assertNotIn('voice_retry_unsafe',receipt)

    def test_optional_filter_can_be_undone_before_readback(self):
        original = self.clean,dict(self.receipt,sha256='before')
        filtered = self.bad,dict(self.receipt,sha256='after')
        path,receipt = self.guard.preserve(self.cue,original,filtered)
        self.assertTrue(receipt['voice_filter_bypassed'])
        self.assertEqual((path,receipt['sha256']),(self.clean,'before'))
        self.assertEqual(self.guard.preserve(self.cue,filtered,original),original)

    def test_deep_speech_and_spectral_loss(self):
        t = np.arange(self.rate*2)/self.rate
        bass = sum(.1*np.sin(2*np.pi*80*h*t) for h in range(1,12))
        ref = profile(bass,self.rate)
        self.assertGreater(ref['regular'],.90)
        weak = dict(ref, regular=.49, weak=.45, high=ref['high']-10)
        self.assertEqual(defect(ref,weak),'irregular_spectral_loss')
        self.assertIsNone(defect(ref,dict(weak,high=ref['high'])))

    def test_two_bad_takes_protect_original_and_leave_next_line_alone(self):
        (path, receipt), calls = self.choose(self.bad,self.bad)
        self.assertEqual(calls,1)
        cues = [self.cue,dict(self.cue,id='b',start=2.1,end=4.)]
        lines = [dict(receipt,audio=path,cue='a'),dict(self.receipt,audio=self.clean,cue='b')]
        report = dict(beta_runtime_fallback={})
        self.guard.protect(cues,lines,report['beta_runtime_fallback'])
        kept, takes, spans = beta.after_takes({'actor_beta':{'enabled':True}},report,cues,lines,cues)
        self.assertEqual(kept,[cues[1]])
        self.assertEqual(takes,[lines[1]])
        self.assertEqual(spans,[(0.,2.)])
        self.assertEqual(report['beta_runtime_fallback'],{'a':['voice_quality:bandwidth_loss']})
