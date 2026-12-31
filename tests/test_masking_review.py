"""Bass can dominate RMS without masking consonants. Verify fast rechecks."""
import unittest
import numpy as np
from relay import actor_pipeline as ap, hymt


class Masking(unittest.TestCase):
    def mix(self, *, masker=70, actual=1., signal=1100, review=True, high=0.):
        rate=48000
        t=np.arange(rate)/rate
        tone=lambda hz: np.sin(2*np.pi*t*hz)
        bed=(.3*tone(masker)+high*tone(1600))[:,None]
        v=.06*tone(signal)
        takes=[dict(samples=v, left=0, gain=1., pan=[1.], start=1., end=2.,
                    take_id='take', kind='generated', gating=True)]
        return ap.rendered_audibility(bed+actual*v[:,None],bed,1.,rate,1.,2.,takes,
                                        speech_review=review)['take']

    def test_bass_only(self):
        self.assertFalse(self.mix(review=False)['audible'])
        row=self.mix()
        self.assertTrue(row['audible'])
        self.assertFalse(row['full_band_heard_over_mix'])
        self.assertEqual(row['masking_basis'],'300-6500Hz')
        self.assertTrue(row['speech_band_review']['audible'])
        self.assertLess(row['voiced_heard_fraction'],.8)

    def test_real_masking_or_loss_stays_blocked(self):
        for kw in [dict(actual=0.),dict(actual=.25),dict(signal=50),
                   dict(masker=950),dict(high=.18)]:
            with self.subTest(kw=kw):
                self.assertFalse(self.mix(**kw)['audible'])

    def test_recipient(self):
        for verb in ('даЙ','предлагаю','покажи','принёс','дам','дал'):
            self.assertIn('recipient',hymt.message(verb+' ему книгу.', 'ru'))
        self.assertNotIn('recipient',hymt.message('Вот мой дом.', 'ru'))

    def choose(self, first, second, soft):
        words="She gave him the keys."
        receipt=dict(requested_text=words,seconds=1.75)
        return ap.choose_take('first',receipt,2.,render=lambda seed:('second',dict(receipt)),
            fit=lambda p,r:(p,r),seeds=(7,),repair_failed_voice=True,
            check=lambda p,r:dict(readback=first if p=='first' else second,
                error=0. if (first if p=='first' else second)==words else .2,
                review_voicing=soft and p=='first'))[0]

    def test_readback(self):
        complete='She gave him the keys.'
        missing='Gave him the keys.'
        self.assertEqual('second',self.choose(missing,complete,False))
        self.assertEqual('second',self.choose(complete,complete,True))
        self.assertEqual('first',self.choose(complete,missing,True))
