"""CPU-only checks for a quoted line and its narrator joined by a detached dash."""
from unittest import TestCase
from unittest.mock import Mock

from relay import russian_corrections as corrections

BASE = 100.
WINDOW = (90., 130., 140.)
FIRST = [('первое', 0, .42), ('слово', .45, .90)]
SECOND = [('второе', 1.04, 1.5), ('слово', 1.52, 2.02)]
DASH = ('—', .92, 1.02)


def turn(start, end, speaker='S'):
    return dict(speaker=speaker, start=BASE+start, end=BASE+end)


def line(*tokens, **fields):
    words = [dict(text=text, start=BASE+a, end=BASE+b, probability=.95, source_cue_id='cue')
             for text, a, b in tokens]
    start, end = words[0]['start'], words[-1]['end']
    return dict(dict(id='cue', start=start, end=end, text=' '.join(w['text'] for w in words), words=words,
                     language='ru', basis='audio', speaker='S', source_cue_ids=['cue'],
                     source_intervals=[[start, end]],
                     dialogue_unit=dict(basis='transcript-utterance', member_cue_ids=['cue'])), **fields)


class QuotedHandoff(TestCase):
    def setUp(self):
        self.cue = line(*FIRST, DASH, *SECOND)
        self.turns = [turn(.848, 3.)]

    def split(self, cue, *scores, hz=(350, 80), turns=None, others=()):
        self.compare = Mock(side_effect=scores)
        pitch = hz and (lambda a, b: hz[0] if (a+b)/2 < BASE+.97 else hz[1])
        return corrections.split_exchanges([*others, cue], [], (), 95., window=WINDOW, revision=1,
                                           compare=self.compare, pitch=pitch,
                                           turns=self.turns if turns is None else turns)

    def assert_intact(self, cue, calls=0, scores=(), **options):
        self.assertEqual(self.split(cue, *scores, **options), [*options.get('others', ()), cue])
        self.assertEqual(self.compare.call_count, calls)

    def test_dash_opens_the_second_voice(self):
        rows = self.split(self.cue, .10, .08)
        self.assertEqual([r['words'] for r in rows], [self.cue['words'][:2], self.cue['words'][2:]])
        self.assertEqual([r['text'] for r in rows], ['первое слово', '— второе слово'])
        self.assertEqual((rows[0]['start'], rows[1]['end']), (self.cue['start'], self.cue['end']))
        self.assertLessEqual(rows[0]['end'], rows[1]['start'])
        for row in rows:
            self.assertEqual((row['split_parent'], row['split_reason']), ('cue', 'speaker_change'))
            self.assertTrue(row['separate_reply'])
            self.assertIsNone(row['speaker'])
        # The dash itself is never part of either voice.
        for call, span in zip(self.compare.call_args_list, ((0, .90, 1.04, 2.02), (.06, .84, 1.10, 1.96))):
            for value, offset in zip(call.args, span):
                self.assertAlmostEqual(value, BASE+offset, places=6)

    def test_untimed_or_unscored_dash(self):
        for dash in (DASH, ('—', .90, .90), ('—', 1.04, 1.04)):
            with self.subTest(dash=dash):
                cue = line(*FIRST, dash, *SECOND)
                cue['words'][2]['probability'] = None
                self.assertEqual(len(self.split(cue, .10, .08)), 2)

    def test_uncertain_voices_stay_together(self):
        for scores in ((None,), (float('nan'),), (.12,), (.05, None), (.05, .12)):
            with self.subTest(scores=scores):
                self.assert_intact(self.cue, len(scores), scores)

    def test_pitch_within_an_octave_error_is_never_compared(self):
        for hz in (None, (None, 80), (350, float('nan')), (200, 200), (220, 110), (110, 220), (350, 50)):
            with self.subTest(hz=hz):
                self.assert_intact(self.cue, hz=hz)

    def test_raw_turn_must_begin_at_the_dash(self):
        for name, turns in dict(
                none=[], merged=[turn(-1., 3.)], late=[turn(1.2, 3.)], early=[turn(.6, 3.)],
                ends_inside=[turn(.848, 1.6)], unlabelled=[turn(.848, 3., None)],
                third=[turn(.848, 3.), turn(1.5, 1.8, 'T')]).items():
            with self.subTest(name):
                self.assert_intact(self.cue, turns=turns)

    def test_unsuitable_lines_are_never_compared(self):
        weak = line(*FIRST, DASH, *SECOND)
        weak['words'][0]['probability'] = .5
        for name, cue in dict(
                weak=weak, no_dash=line(*FIRST, *SECOND), comma=line(*FIRST, (',', .92, 1.02), *SECOND),
                second_dash=line(*FIRST, DASH, *SECOND, ('—', 2.03, 2.1)),
                one_word=line(('слово', 0, .90), DASH, *SECOND),
                short=line(('первое', .3, .5), *FIRST[1:], DASH, *SECOND),
                overlap=line(*FIRST, DASH, *SECOND, overlap_intervals=[[BASE+.3, BASE+.4]]),
                already_split=line(*FIRST, DASH, *SECOND, split_parent='x')).items():
            with self.subTest(name):
                self.assert_intact(cue)

    def test_neighbouring_line_over_the_same_audio(self):
        other = dict(id='other', start=BASE+1.5, end=BASE+2.5, text='Да.', words=[], language='ru', basis='audio')
        self.assert_intact(self.cue, others=[other])

    def test_pause_and_pitch_inside_one_raw_turn_are_not_enough(self):
        before = [('раз', 0, .2), ('два', .21, .4), ('три', .41, .6), ('четыре', .61, .85)]
        after = [('пять', 1.20, 1.9), ('шесть', 1.95, 2.71)]
        for tokens in ((*before, *after), (*before, ('—', .9, 1.1), *after)):
            with self.subTest(words=len(tokens)):
                self.assert_intact(line(*tokens), turns=[turn(-1., 4.)], hz=(360, 110))
