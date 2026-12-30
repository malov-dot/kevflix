import math
import unittest
from unittest.mock import Mock

from relay import actor_pipeline as ap


class PitchSelection(unittest.TestCase):
    def choose(self, *, seconds=2.08, factor=1.04, span=2., error=0., critical=False,
               tail=True, source=242., first=308., retry=246., text='We need to be home by six'):
        # Both seeds exceed the word-rate preference, so the normal retry
        # policy renders the second take even without pitch comparison.
        render = Mock(return_value=('retry', dict(seconds=seconds, requested_text=text,
            fit=dict(applied=True, before_seconds=seconds*factor, factor=factor))))
        def check(path, receipt):
            if path == 'first':
                return dict(error=0., critical=False, readback=text)
            return dict(error=error, critical=critical, readback=text if tail else text.rsplit(' ', 1)[0])
        def distance(path):
            hz = first if path == 'first' else retry
            return abs(12*math.log2(hz/source)) if hz else None
        result = ap.choose_take('first', dict(seconds=2., requested_text=text), 2.5,
            render=render, fit=lambda *take:take, check=check, seeds=(7,),
            line_span=span, shorten_first=True, pitch_distance=distance)
        self.assertLessEqual(render.call_count, 1)
        return result

    def test_preferred_tempo_fit_can_win_for_same_words_and_similar_end(self):
        path, receipt = self.choose()
        self.assertEqual(path, 'retry')
        self.assertEqual(receipt['seed_retry']['chosen_seed'], 7)
        self.assertFalse(receipt['seed_retry']['accepted'])
        self.assertEqual(receipt['seconds'], 2.08)

    def test_new_comparison_preserves_timing_and_readback(self):
        for case in (dict(seconds=2.16), dict(seconds=1.82), dict(span=None),
                     dict(factor=1.07), dict(error=.1), dict(critical=True), dict(tail=False)):
            with self.subTest(case=case):
                self.assertEqual(self.choose(**case)[0], 'first')

    def test_high_source_uncertain_pitch_and_octaves(self):
        for case in (dict(source=312.), dict(retry=None), dict(first=121.), dict(retry=298.)):
            with self.subTest(case=case):
                self.assertEqual(self.choose(**case)[0], 'first')

    def test_accepted_single_take_never_requests_pitch_retry(self):
        path, receipt = self.choose(text='Back by six')
        self.assertEqual(path, 'first')
        self.assertNotIn('seed_retry', receipt)
