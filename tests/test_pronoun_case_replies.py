"""CPU-only checks for fast replies marked only by inflected personal pronouns."""
from unittest import TestCase

from relay import russian_corrections as corrections


LEFT, GAP, RIGHT = 1.049, .030, 1.059
FIRST = 'моей сестре опять никто не звонил'
SECOND = 'тебе виднее наверное'


def line(left, right, start=10.):
    """Two contiguous runs of words with the measured lengths and pause."""
    words, at = [], start
    for text, length in ((left, LEFT), (right, RIGHT)):
        if words:
            at += GAP
        texts = text.split()
        for item in texts:
            end = at+length/len(texts)
            words.append(dict(text=item, start=at, end=end, probability=.9))
            at = end
    return dict(id='line', start=start, end=words[-1]['end'], text=left+' '+right, language='ru',
                basis='audio', speaker='A', words=words)


class PronounCaseReplies(TestCase):
    def split(self, left, right, scores=(.062, .043), hz=(307.7, 219.2)):
        """Short spans have no usable pitch, so no register step is measured."""
        cue = line(left, right)
        change = cue['start']+LEFT+GAP/2
        remaining = iter(scores)
        self.calls = []

        def compare(*spans):
            self.calls.append(spans)
            return next(remaining)

        def pitch(a, b):
            if b-a < .9:
                return None
            return hz[0] if (a+b)/2 < change else hz[1]

        rows = corrections.split_exchanges(
            [cue], [], render_start=0., window=(0., 100., 105.), compare=compare, pitch=pitch,
            turns=[dict(start=cue['start']+.113, end=100., speaker='D001')])
        return cue, rows

    def assert_intact(self, result, calls):
        cue, rows = result
        self.assertEqual(rows, [cue])
        self.assertEqual(len(self.calls), calls)

    def test_measured_example(self):
        cue, rows = self.split(FIRST, SECOND)
        self.assertEqual([r['text'] for r in rows], [FIRST, SECOND])
        self.assertEqual([w for r in rows for w in r['words']], cue['words'])
        self.assertEqual([r['split_reason'] for r in rows], ['speaker_change']*2)
        a, b = cue['words'][5]['end'], cue['words'][6]['start']
        expected = ((cue['start'], a, b, cue['end']),
                    (cue['start']+.06, a-.06, b+.06, cue['end']-.06))
        self.assertEqual(len(self.calls), 2)
        for spans, wanted in zip(self.calls, expected):
            for value, other in zip(spans, wanted):
                self.assertAlmostEqual(value, other)

    def test_case_forms_in_both_directions(self):
        for first, second in (('меня', 'тебя'), ('мне', 'вам'), ('мной', 'тобой'), ('нас', 'вас'),
                              ('нами', 'вами'), ('моего', 'твоего'), ('моём', 'твоём'),
                              ('нашей', 'вашей'), ('нашими', 'вашими')):
            for left, right in ((first, second), (second, first)):
                for hz in ((307.7, 219.2), (110, 200)):
                    with self.subTest(left=left, right=right, hz=hz):
                        _, rows = self.split('вчера %s опять никто не видел' % left,
                                             'возле %s тихо' % right, hz=hz)
                        self.assertEqual([len(r['words']) for r in rows], [6, 3])

    def test_both_voice_scores_must_be_very_low(self):
        self.assert_intact(self.split(FIRST, SECOND, scores=(.12,)), 1)
        for interior in (.12, None, float('nan')):
            self.assert_intact(self.split(FIRST, SECOND, scores=(.062, interior)), 2)

    def test_pitch_must_be_clearly_different(self):
        for hz in ((285, 219.2), (220, 219.2), (None, 219.2), (307.7, float('nan')), (307.7, 60)):
            self.assert_intact(self.split(FIRST, SECOND, scores=(0., 0.), hz=hz), 0)

    def test_subject_and_object_in_one_sentence(self):
        for left, right in (('я вчера после работы сразу отдал', 'тебе эту книгу'),
                            ('ты вчера после работы сразу отдал', 'мне эту книгу'),
                            ('мы вчера после работы сразу отдали', 'вам эту книгу'),
                            ('вчера после работы тебе эту книгу', 'отдал я сам')):
            self.assert_intact(self.split(left, right, scores=(0., 0.)), 0)

    def test_words_without_a_reversal(self):
        for left, right in ((FIRST, 'мне виднее наверное'),
                            ('моей сестре без тебя никто звонил', SECOND),
                            ('моей сестре почему никогда не звонишь', SECOND),
                            ('намного лучше сегодня никто не звонил', SECOND)):
            self.assert_intact(self.split(left, right, scores=(0., 0.)), 0)

    def test_two_pronouns_in_one_voice(self):
        self.assert_intact(self.split('мне надо было срочно ещё вчера', 'тебе позвонить вечером',
                                      scores=(.3,)), 1)
