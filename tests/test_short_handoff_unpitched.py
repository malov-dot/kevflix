"""CPU-only checks for a very short handoff whose pitch cannot be measured."""
from unittest import TestCase
from unittest.mock import Mock

from relay import russian_corrections as corrections

BASE = 100.
EDGE = -8.834
WINDOW = (BASE+EDGE, 130., 140.)
# Similarities measured with the real speaker model.
MEASURED = {('first', 'second'): -.015, ('before', 'after'): .534, ('before', 'first'): .057,
            ('before', 'second'): .420, ('first', 'after'): .073, ('second', 'after'): .436}


def turn(speaker, start, end):
    return dict(speaker=speaker, start=BASE+start, end=BASE+end)


def line(shift=0., name='cue', **fields):
    """Synthetic wording on measured timing."""
    words = [dict(text=text, start=BASE+shift+a, end=BASE+shift+b, probability=.9, source_cue_id=name)
             for text, a, b in (('Осторожно', 0., .88), ('там', .88, 1.039), ('скользко', 1.039, 1.739))]
    start, end = words[0]['start'], words[-1]['end']
    return dict(dict(id=name, start=start, end=end, text='Осторожно там скользко', words=words, language='ru',
                     basis='audio', speaker=None, source_cue_ids=[name], source_intervals=[[start, end]],
                     dialogue_unit=dict(basis='transcript-utterance', member_cue_ids=[name]),
                     overlap_intervals=[]), **fields)


def measured_turns(shift=0.):
    return [turn(speaker, shift+a, shift+b) for speaker, a, b in (
        ('B', EDGE, -3.392), ('A', .174, .658), ('B', .658, 1.491), ('B', 1.891, 2.758))]


def voices(scores, period=1000.):
    """Answer by which audio is compared, so the order of the checks is free."""
    def part(x):
        x = (x-BASE+10) % period-10
        return 'before' if x < -1 else 'first' if x < .7 else 'second' if x < 1.8 else 'after'
    return Mock(side_effect=lambda left, a, b, right: scores[part(left), part(b)])


class UnpitchedShortHandoff(TestCase):
    def setUp(self):
        self.cue = line()
        self.turns = measured_turns()

    def split(self, cue=None, turns=None, hz=(None, None), others=(), window=WINDOW, **options):
        self.compare = voices({**MEASURED, **options.get('scores', {})})
        pitch = lambda a, b: hz[0] if b <= BASE+.7 else hz[1]
        return corrections.split_exchanges([*others, cue or self.cue], [], (), 95., window=window, revision=1,
                                           compare=self.compare, turns=self.turns if turns is None else turns,
                                           pitch=pitch)

    def assert_intact(self, cue=None, compared=0, **options):
        cue = cue or self.cue
        self.assertEqual(self.split(cue, **options), [*options.get('others', ()), cue])
        if compared is not None:
            self.assertEqual(self.compare.call_count, compared)

    def test_second_voice_on_both_sides_confirms_the_handoff(self):
        first, second = self.split()
        self.assertEqual([first['text'], second['text']], ['Осторожно', 'там скользко'])
        self.assertEqual(first['words']+second['words'], self.cue['words'])
        self.assertEqual((first['split_reason'], second['split_reason']), ('speaker_change',)*2)
        # The long earlier turn contributes only its last three seconds.
        one, two, before, after = (.174, .658), (.88, 1.491), (-6.392, -3.392), (1.891, 2.758)
        expected = sorted(x+y for x, y in ((one, two), (before, after), (before, one), (before, two),
                                           (one, after), (two, after)))
        heard = sorted(call.args for call in self.compare.call_args_list)
        self.assertEqual(len(heard), len(expected))
        for spans, offsets in zip(heard, expected):
            for value, offset in zip(spans, offsets):
                self.assertAlmostEqual(value, BASE+offset, places=6)

    def test_later_turn_contributes_only_its_first_three_seconds(self):
        self.assertEqual(len(self.split(turns=[*self.turns[:-1], turn('B', 1.891, 7.)])), 2)
        ends = [call.args[3] for call in self.compare.call_args_list if call.args[2] > BASE+1.8]
        self.assertEqual(len(ends), 3)
        for end in ends:
            self.assertAlmostEqual(end, BASE+4.891, places=6)

    def test_every_comparison_is_required(self):
        for pair, weak in {('first', 'second'): .10, ('before', 'after'): .49, ('before', 'first'): .10,
                           ('before', 'second'): .39, ('first', 'after'): .10, ('second', 'after'): .39}.items():
            for score in (weak, None, float('nan')):
                with self.subTest(pair=pair, score=score):
                    self.assert_intact(scores={pair: score}, compared=None)
                    self.assertGreater(self.compare.call_count, 0)

    def test_second_side_must_be_substantially_closer(self):
        # Each value is acceptable alone, but not the difference between them.
        self.assert_intact(scores={('before', 'first'): .09, ('before', 'second'): .41}, compared=None)
        self.assert_intact(scores={('first', 'after'): .09, ('second', 'after'): .41}, compared=None)

    def test_partial_or_unusable_pitch_is_never_compared(self):
        for hz in ((None, 130), (120, None), (200, 130), (120, 165), (0, 0), (500, 500)):
            with self.subTest(hz=hz):
                self.assert_intact(hz=hz)

    def test_measured_pitch_keeps_the_stricter_match(self):
        self.assert_intact(hz=(120, 130), compared=3)

    def test_both_sides_need_a_clean_turn_of_the_second_voice(self):
        before, a, b, after = self.turns
        for name, turns in dict(
                no_earlier=[a, b, after], no_later=[before, a, b],
                other_earlier=[dict(before, speaker='C'), a, b, after],
                other_later=[before, a, b, dict(after, speaker='A')],
                far_earlier=[turn('B', EDGE, -5.5), a, b, after], brief_later=[before, a, b, turn('B', 1.891, 2.5)],
                shared_earlier=[before, turn('A', -4., -3.7), a, b, after],
                shared_later=[before, a, b, after, turn('A', 2., 2.3)]).items():
            with self.subTest(name):
                self.assert_intact(turns=turns)
        for field in (dict(singing=True), dict(overlapped=True), dict(overlap_intervals=[[95., 95.2]])):
            with self.subTest(field=field):
                self.assert_intact(others=[line(shift=-6., name='earlier', **field)])

    def test_earlier_turn_may_touch_the_analysis_edge(self):
        # Rounding can place the turn just before the audio it was found in.
        self.assertEqual(len(self.split(window=(BASE+EDGE+.01, 130., 140.))), 2)
        self.assert_intact(window=(BASE+EDGE+1, 130., 140.))
        # Audio before the analysis is never compared.
        short = [turn('B', -4.4, -3.392), *self.turns[1:]]
        self.assertEqual(len(self.split(turns=short, window=(BASE-4.37, 130., 140.))), 2)
        self.assertAlmostEqual(min(call.args[0] for call in self.compare.call_args_list), BASE-4.37, places=6)

    def test_overlap_and_protected_cues_are_never_compared(self):
        weak = line()
        weak['words'][1]['probability'] = .5
        for name, cue in dict(weak=weak, shared=line(overlap_intervals=[[100.6, 100.7]]),
                              overlapped=line(overlapped=True), turn_overlap=line(turn_overlap=True),
                              already_split=line(split_parent='x')).items():
            with self.subTest(name):
                self.assert_intact(cue)
        before, a, _, after = self.turns
        self.assert_intact(turns=[before, a, turn('B', .5, 1.491), after])

    def test_busy_window_shares_the_existing_limit(self):
        cues = [line(shift=12.*i, name='cue%d' % i) for i in range(4)]
        turns = [t for i in range(4) for t in measured_turns(12.*i)]
        compare = voices(MEASURED, period=12.)
        rows = corrections.split_exchanges(cues, [], (), 95., window=(BASE+EDGE, 190., 200.), revision=1,
                                           compare=compare, turns=turns, pitch=lambda a, b: None)
        # Six comparisons each: the third line runs out and stays whole.
        self.assertEqual([row.get('split_parent') for row in rows], ['cue0', 'cue0', 'cue1', 'cue1', None, None])
        self.assertEqual(rows[4:], cues[2:])
        self.assertEqual(compare.call_count, 16)
