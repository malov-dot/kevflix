"""CPU-only checks for a short question that ASR joined to another person's statement."""
import copy
from unittest import TestCase
from unittest.mock import Mock

from relay import russian_corrections as corrections

BASE = 100.
WINDOW = (90., 130., 140.)
STATEMENT = ('Поезд', 'уже', 'ушёл', 'на', 'север,')


def turn(speaker, start, end):
    return dict(speaker=speaker, start=BASE+start, end=BASE+end)


def line(statement=STATEMENT, question=('а', 'на', 'чём?')):
    """Synthetic wording on measured timing. The cue begins before its first word."""
    words = []
    for texts, start, end in ((statement, 1.332, 4.409), (question, 4.489, 5.269)):
        step = (end-start)/len(texts)
        words += [dict(text=text, start=BASE+start+i*step, end=BASE+start+(i+1)*step, probability=.95,
                       source_cue_id='cue') for i, text in enumerate(texts)]
        words[-1]['end'] = BASE+end
        for a, b in zip(words, words[1:]):
            a['end'] = min(a['end'], b['start'])
    start, end = BASE+1.172, BASE+5.269
    return dict(id='cue', start=start, end=end, text=' '.join(w['text'] for w in words), words=words,
                language='ru', basis='audio', speaker='A', source_cue_ids=['cue'], source_intervals=[[start, end]],
                dialogue_unit=dict(basis='transcript-utterance', member_cue_ids=['cue']), overlap_intervals=[])


class QuestionHandoff(TestCase):
    def setUp(self):
        self.cue = line()
        self.turns = [turn('A', 1.14, 4.31), turn('B', 4.625, 4.99), turn('A', 5.41, 6.57), turn('B', 7.14, 8.11)]

    def split(self, cue=None, turns=None, scores=(.197, .19), hz=(363.6, 266.7), others=(), issues=None,
              committed=(), window=WINDOW):
        self.compare = Mock(side_effect=scores)
        pitch = lambda a, b: hz[0] if b <= BASE+4.45 else hz[1]
        return corrections.split_exchanges([*others, cue or self.cue], [] if issues is None else issues, committed, 95.,
                                           window=window, revision=1, compare=self.compare,
                                           turns=self.turns if turns is None else turns, pitch=pitch)

    def assert_intact(self, cue=None, compared=0, **options):
        cue = cue or self.cue
        self.assertEqual(self.split(cue, **options), [*options.get('others', ()), cue])
        self.assertEqual(self.compare.call_count, compared)

    def test_question_is_separated_with_exact_words(self):
        statement, question = self.split()
        self.assertEqual([statement['text'], question['text']], ['Поезд уже ушёл на север,', 'а на чём?'])
        self.assertEqual(statement['words']+question['words'], self.cue['words'])
        self.assertEqual((statement['start'], question['end']), (self.cue['start'], self.cue['end']))
        self.assertEqual((statement['end'], question['start']), (BASE+4.409, BASE+4.489))
        for row in (statement, question):
            self.assertEqual((row['split_parent'], row['split_reason']), ('cue', 'speaker_change'))
            self.assertTrue(row['separate_reply'])
            self.assertIsNone(row['speaker'])
        self.assertEqual(self.compare.call_count, 2)
        for call, span in zip(self.compare.call_args_list, ((1.409, 4.409, 4.489, 5.269), (1.469, 4.349, 4.549, 5.209))):
            for value, offset in zip(call.args, span):
                self.assertAlmostEqual(value, BASE+offset, places=6)

    def test_short_question_gets_no_mixed_reference(self):
        from relay.actor_pipeline import line_reference_plan
        rows = self.split()
        options = dict(origin=90., end=140., rate=48000, limit=10., neighbor_cues=rows)
        with self.assertRaisesRegex(ValueError, 'reference_too_short'):
            line_reference_plan(rows[1], self.turns, **options)
        start, end = line_reference_plan(rows[0], self.turns, **options)['source_interval']
        self.assertGreaterEqual(start, self.cue['start']-1e-6)
        self.assertLessEqual(end, BASE+4.409+1e-6)

    def test_other_question_forms(self):
        for question in (('Куда?',), ('Но', 'почему?'), ('С', 'какой', 'стати?'), ('кто', 'это', 'сказал?!')):
            with self.subTest(question):
                self.assertEqual(len(self.split(line(question=question))), 2)

    def test_other_wording_is_never_compared(self):
        for name, cue in dict(
                tag=line(question=('не', 'так', 'ли?')), statement=line(question=('а', 'на', 'чём.')),
                no_comma=line(statement=(*STATEMENT[:-1], 'север')), two_words=line(statement=('Поезд', 'ушёл,')),
                earlier_question=line(statement=('Что?', *STATEMENT)),
                second_clause=line(question=('а', 'кто,', 'он?'))).items():
            with self.subTest(name):
                self.assert_intact(cue)

    def test_similar_or_unmeasured_voices_stay_together(self):
        for scores in ((.22,), (None,), (float('nan'),), (.1, .22), (.1, None)):
            with self.subTest(scores=scores):
                self.assert_intact(scores=scores, compared=len(scores))
        for hz in ((300, 300), (300, 230), (None, 266.7), (363.6, None)):
            with self.subTest(hz=hz):
                self.assert_intact(hz=hz)

    def test_brief_label_needs_a_larger_pitch_difference(self):
        hz = 340, 266.7   # about 4.2 semitones
        self.assert_intact(hz=hz)
        self.assertEqual(len(self.split(turns=[self.turns[0], turn('B', 4.5, 5.25)], hz=hz)), 2)

    def test_unsuitable_turns_are_never_compared(self):
        a, b = self.turns[:2]
        for name, turns in dict(
                none=[], one=[a], same_label=[a, dict(b, speaker='A')], unlabelled=[a, dict(b, speaker=None)],
                sliver=[a, turn('B', 4.625, 4.85)], held_over=[turn('A', 1.14, 4.7), turn('B', 4.7, 5.2)],
                third=[a, b, turn('C', 5.05, 5.4)], early=[turn('A', 1.14, 3.9), turn('B', 3.9, 5.2)],
                partial=[turn('A', 2.4, 4.31), b], silent_lead=[turn('A', 1.33, 4.31), b]).items():
            with self.subTest(name):
                self.assert_intact(turns=turns)

    def test_protected_cues_are_never_compared(self):
        def changed(**fields):
            return dict(copy.deepcopy(self.cue), **fields)
        weak = changed()
        weak['words'][-1]['probability'] = .5
        for name, cue in dict(
                weak=weak, sung=changed(singing=True), nonverbal=changed(nonverbal='singing_label'),
                overlapped=changed(overlapped=True), shared=changed(overlap_intervals=[[104.3, 104.35]]),
                already_split=changed(split_parent='x'), assembled=changed(source_cue_ids=['cue', 'x']),
                other_language=changed(language='uk')).items():
            with self.subTest(name):
                self.assert_intact(cue)
        self.assert_intact(issues=[dict(kind='overlapping_dialogue', cue='cue')])
        self.assert_intact(window=None)
        neighbour = dict(id='next', start=BASE+5., end=BASE+6., text='Да.', words=[], language='ru', basis='audio')
        self.assert_intact(others=[neighbour])
        take = dict(id='take', start=BASE+1.172, end=BASE+5.2, source_start=BASE+1.172, source_end=BASE+5.269,
                    source_text=self.cue['text'], language='ru')
        self.assert_intact(committed=[take])
