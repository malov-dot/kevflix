"""CPU-only checks for two voices that ASR joined in a line of two or three words."""
import copy
from itertools import cycle
from unittest import TestCase
from unittest.mock import Mock

from relay import russian_corrections as corrections

BASE = 100.
WINDOW = (90., 130., 140.)
TIMES = ((0., .88), (.88, 1.039), (1.039, 1.739))


def turn(speaker, start, end):
    return dict(speaker=speaker, start=BASE+start, end=BASE+end)


def line(texts=('Осторожно', 'там', 'скользко'), times=TIMES, shift=0., name='cue'):
    """Synthetic wording on measured timing."""
    words = [dict(text=text, start=BASE+shift+a, end=BASE+shift+b, probability=.9, source_cue_id=name)
             for text, (a, b) in zip(texts, times)]
    start, end = words[0]['start'], words[-1]['end']
    return dict(id=name, start=start, end=end, text=' '.join(texts), words=words, language='ru', basis='audio',
                speaker=None, source_cue_ids=[name], source_intervals=[[start, end]],
                dialogue_unit=dict(basis='transcript-utterance', member_cue_ids=[name]), overlap_intervals=[])


def measured_turns(shift=0.):
    return [turn(speaker, shift+a, shift+b) for speaker, a, b in (
        ('B', -4.077, -3.218), ('B', -.026, .074), ('A', .174, .658), ('B', .658, 1.491), ('B', 1.891, 2.758))]


class ShortHandoff(TestCase):
    def setUp(self):
        self.cue = line()
        self.turns = measured_turns()

    def split(self, cue=None, turns=None, scores=(.05, .08, .62), hz=(120, 130), others=(), issues=None,
              committed=(), window=WINDOW):
        self.compare = Mock(side_effect=scores)
        pitch = lambda a, b: hz[0] if b <= BASE+.7 else hz[1]
        return corrections.split_exchanges([*others, cue or self.cue], [] if issues is None else issues, committed, 95.,
                                           window=window, revision=1, compare=self.compare,
                                           turns=self.turns if turns is None else turns, pitch=pitch)

    def assert_intact(self, cue=None, compared=0, **options):
        cue = cue or self.cue
        self.assertEqual(self.split(cue, **options), [*options.get('others', ()), cue])
        self.assertEqual(self.compare.call_count, compared)

    def assert_spans(self, *spans):
        self.assertEqual(self.compare.call_count, len(spans))
        for call, span in zip(self.compare.call_args_list, spans):
            for value, offset in zip(call.args, span):
                self.assertAlmostEqual(value, BASE+offset, places=6)

    def test_two_voices_are_separated_with_exact_words(self):
        first, second = self.split()
        self.assertEqual([first['text'], second['text']], ['Осторожно', 'там скользко'])
        self.assertEqual(first['words']+second['words'], self.cue['words'])
        self.assertEqual((first['start'], first['end']), (BASE, BASE+.88))
        self.assertEqual((second['start'], second['end']), (BASE+.88, BASE+1.739))
        for row in (first, second):
            self.assertEqual((row['split_parent'], row['split_reason']), ('cue', 'speaker_change'))
            self.assertTrue(row['separate_reply'])
            self.assertIsNone(row['speaker'])
            self.assertNotIn('line_reference', row)
        self.assert_spans((.174, .658, .88, 1.491), (.174, .658, 1.891, 2.758), (.88, 1.491, 1.891, 2.758))

    def test_earlier_turn_can_confirm_the_second_voice(self):
        self.assertEqual(len(self.split(turns=self.turns[:-1])), 2)
        self.assert_spans((.174, .658, .88, 1.491), (-4.077, -3.218, .174, .658), (-4.077, -3.218, .88, 1.491))

    def test_stray_frames_are_optional(self):
        self.assertEqual(len(self.split(turns=[self.turns[0], *self.turns[2:]])), 2)

    def test_inconclusive_voices_stay_together(self):
        for scores in ((.10,), (None,), (float('nan'),), (.05, .16), (.05, None), (.05, .08, .49), (.05, .08, None)):
            with self.subTest(scores=scores):
                self.assert_intact(scores=scores, compared=len(scores))

    def test_pitch_jump_or_unmeasured_pitch_is_never_compared(self):
        for hz in ((200, 130), (120, 165), (None, 130), (120, None)):
            with self.subTest(hz=hz):
                self.assert_intact(hz=hz)

    def test_nearby_turn_must_be_clean(self):
        inside = self.turns[1:4]
        for name, extra in dict(
                none=[], far=[turn('B', -7., -6.)], brief=[turn('B', 1.891, 2.5)], other=[turn('C', 1.891, 2.758)],
                shared=[turn('B', 1.891, 2.758), turn('A', 2., 2.3)]).items():
            with self.subTest(name):
                self.assert_intact(turns=inside+extra)
        # The analysis ends before the nearby turn does.
        self.assert_intact(turns=self.turns[1:], window=(90., 102., 102.5))
        sung = dict(line(('Ла',), ((1.891, 2.758),), name='next'), singing=True)
        self.assert_intact(turns=self.turns[1:], others=[sung])

    def test_unsuitable_turns_are_never_compared(self):
        before, stray, a, b, after = self.turns
        for name, turns in dict(
                none=[], same_label=[before, stray, dict(a, speaker='B'), b, after],
                unlabelled=[before, stray, dict(a, speaker=None), b, after],
                brief=[before, stray, turn('A', .3, .658), b, after],
                third=[before, stray, a, turn('B', .658, 1.2), turn('C', 1.2, 1.6), after],
                stray_inside=[before, a, turn('C', .6, .69), b, after],
                late_change=[before, stray, turn('A', .174, 1.2), turn('B', 1.2, 1.7), after],
                early_change=[before, stray, turn('A', .1, .56), turn('B', .56, 1.491), after]).items():
            with self.subTest(name):
                self.assert_intact(turns=turns)

    def test_protected_cues_are_never_compared(self):
        def changed(**fields):
            return dict(copy.deepcopy(self.cue), **fields)
        weak = changed()
        weak['words'][1]['probability'] = .5
        for name, cue in dict(
                weak=weak, sung=changed(singing=True), nonverbal=changed(nonverbal='singing_label'),
                overlapped=changed(overlapped=True), shared=changed(overlap_intervals=[[100.6, 100.7]]),
                already_split=changed(split_parent='x'), assembled=changed(source_cue_ids=['cue', 'x']),
                other_language=changed(language='uk'), one_word=line(('Осторожно',), ((0., 1.739),)),
                four_words=line(('Осторожно', 'там', 'очень', 'скользко'), (*TIMES[:2], (1.039, 1.3), (1.3, 1.739)))
                ).items():
            with self.subTest(name):
                self.assert_intact(cue)
        self.assert_intact(issues=[dict(kind='overlapping_dialogue', cue='cue')])
        self.assert_intact(window=None)
        self.assert_intact(others=[line(('Да',), ((1.5, 2.),), name='next')])
        take = dict(id='take', start=BASE, end=BASE+1.7, source_start=BASE, source_end=BASE+1.739,
                    source_text=self.cue['text'], language='ru')
        self.assert_intact(committed=[take])

    def test_busy_window_keeps_the_existing_limit(self):
        cues = [line(shift=8.*i, name='cue%d' % i) for i in range(7)]
        turns = [t for i in range(7) for t in measured_turns(8.*i)]
        compare = Mock(side_effect=cycle((.05, .08, .3)))
        rows = corrections.split_exchanges(cues, [], (), 95., window=(90., 200., 210.), revision=1, compare=compare,
                                           turns=turns, pitch=lambda a, b: 120)
        self.assertEqual(rows, cues)
        self.assertEqual(compare.call_count, 16)
