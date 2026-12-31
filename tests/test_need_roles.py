"""CPU-only checks of who needs whom: in Russian the person in need is dative."""
from unittest import TestCase

from relay import dialogue_review as review

WHOLE = 'Если они ей понадобятся, она напишет.'
CLAUSE = 'Если они ей понадобятся.'
REVERSED = "If they need her, she'll write."
FIXED = "If she needs them, she'll write."


class NeedRoles(TestCase):
    def ask(self, lines, answers):
        """Review (source, English) pairs with a translator that knows only `answers`."""
        sources = {str(i): dict(id=str(i), text=text, language='ru') for i, (text, _) in enumerate(lines)}
        rows = [dict(id=str(i), english=english, translation='model') for i, (_, english) in enumerate(lines)]
        self.requests = []

        def translate(requests):
            self.requests.extend(requests)
            return [(answers.get(r['text'], 'Something else.'), 'model') for r in requests]

        audit = review.review(sources, rows, translate)
        return [row['english'] for row in rows], audit

    def assert_status(self, source, expected, lines):
        need = review._need(source)
        for english in lines:
            with self.subTest(source=source, english=english):
                self.assertEqual(review._need_status(need, english), expected)

    def test_russian_roles(self):
        for source, expected in (
                ('Вы ей понадобитесь завтра.', ('she', 'you', False)),
                ('Нужен ли я им?', ('they', 'i', False)),
                ('Нужны мы ему!', ('he', 'we', False)),
                ('Ей ты больше не нужен.', ('she', 'you', True)),
                ('Когда он вам понадобится, позовите.', ('you', 'he', False)),
                ('Если ты им понадобишься они зайдут', ('they', 'you', False)),
                ('Она знает, что я ему ещё нужна.', ('he', 'i', False)),
                ('Мы были нужны им.', ('they', 'we', False))):
            with self.subTest(source=source):
                self.assertEqual(review._need(source)[:3], expected)

    def test_doubtful_russian_is_skipped(self):
        for source in ('Не вы ей нужны, а он.', 'Она ему нужна помощь.', 'Если они понадобятся, ему позвонят.',
                       'Если они понадобятся ему позвонят.', 'Он ему не нужен.', 'Ей нужны деньги.', 'Вы ей нужен.',
                       'Он сказал: ты мне нужен.', '«Я тебе нужен», — ответил он.', 'Она ему нужна, а ему нужен покой.',
                       'Вы нужны.', 'Мы ей поможем.'):
            with self.subTest(source=source):
                self.assertIsNone(review._need(source))

    def test_active_and_passive_english(self):
        self.assert_status('Ты им нужна.', 'right', (
            'They need you.', "They'll really need you.", "You're needed.", 'You are needed by them.'))
        self.assert_status('Ты им нужна.', 'wrong', (
            'You need them.', 'Do you need them?', "They're needed.", 'They are needed by you.'))
        self.assert_status('Ты им нужна.', None, (
            'They could use you.', 'You matter to them.', 'They need your help.', 'They need you, and you need them.'))
        self.assert_status('Она им нужна.', None, ('They need her help.', 'If anything is needed, call.'))
        self.assert_status('Она им нужна.', 'right', ('They need her here.', 'They need her!'))

    def test_one_person_or_a_group(self):
        self.assert_status('Мы ей понадобимся.', 'right', ("We'll be needed.", "She'll need us."))
        self.assert_status('Мы ей понадобимся.', 'wrong', ("I'll be needed.", "She'll need me.", "We'll need her."))

    def test_negatives(self):
        self.assert_status('Я им не нужен.', 'right', ("They don’t need me.", 'They no longer need me.', "I'm not needed."))
        self.assert_status('Я им не нужен.', 'unsure', ('They need me.',))
        self.assert_status('Я им не нужен.', 'wrong', ("I don't need them.",))

    def test_short_question(self):
        self.assert_status('Я вам нужна?', 'right', ('Need me?', 'Do you need me?'))
        self.assert_status('Вы мне нужны?', 'wrong', ('Need me?',))

    def test_whole_line_is_translated_again(self):
        english, audit = self.ask([(WHOLE, REVERSED)], {WHOLE: FIXED})
        self.assertEqual(english, [FIXED])
        self.assertEqual([(a['reason'], a['adopted']) for a in audit], [('reversed_need', True)])
        self.assertEqual([r['text'] for r in self.requests], [WHOLE, CLAUSE])

    def test_separate_clause_replaces_only_the_reversed_one(self):
        for original, expected in ((REVERSED, FIXED),
                                   ("She'll write if they need her.", "She'll write if she needs them.")):
            with self.subTest(original=original):
                english, _ = self.ask([(WHOLE, original)], {WHOLE: REVERSED, CLAUSE: 'If she needs them.'})
                self.assertEqual(english, [expected])

    def test_wrong_or_lost_roles_are_not_adopted(self):
        for whole, clause in ((REVERSED, 'If they need her.'), ("If needed, she'll write.", 'If needed.'),
                              ('If she needs them.', 'When she needs them.')):
            with self.subTest(whole=whole, clause=clause):
                english, audit = self.ask([(WHOLE, REVERSED)], {WHOLE: whole, CLAUSE: clause})
                self.assertEqual(english, [REVERSED])
                self.assertFalse(audit[0]['adopted'])

    def test_negative_must_survive(self):
        source, original = 'Если мы ему не понадобимся, он уйдёт.', "If we don't need him, he'll leave."
        clause = 'Если мы ему не понадобимся.'
        lost, _ = self.ask([(source, original)], {source: "If he needs us, he'll leave.", clause: 'If he needs us.'})
        self.assertEqual(lost, [original])
        kept, _ = self.ask([(source, original)], {source: "If he needs us, he'll leave.", clause: "If he doesn't need us."})
        self.assertEqual(kept, ["If he doesn't need us, he'll leave."])

    def test_speaker_handoff_must_survive(self):
        source = '— Ты мне нужен. — Зачем? — Увидишь.'
        english, _ = self.ask([(source, "You need me. Why? You'll see.")],
                              {source: "I need you, you'll see why.", 'Ты мне нужен.': 'I need you.'})
        self.assertEqual(english, ["I need you. Why? You'll see."])

    def test_good_wording_is_not_asked_again(self):
        lines = [('Ты им нужна.', 'They could use you.'), ('Я вам нужен?', 'Were you looking for me?'),
                 (WHOLE, "If she needs them, she'll drop a line."), ('Мы ей понадобимся.', "We'll be needed.")]
        english, audit = self.ask(lines, {})
        self.assertEqual(english, [line for _, line in lines])
        self.assertEqual((audit, self.requests), ([], []))

    def test_batch_limit(self):
        lines = [(WHOLE, REVERSED), ('Ты им нужна.', 'You need them.'), ('Я ей нужен.', 'I need her.'),
                 ('Мы ему нужны.', 'We need him.')]
        self.ask(lines, {})
        self.assertEqual([r['text'] for r in self.requests], [text for text, _ in lines[:3]])

    def test_shorter_wording(self):
        source, full = 'Если ты им понадобишься, они зайдут.', "If they need you, they'll stop by."
        for shorter, dropped in (("If you need them, they'll come.", True), ("They'll come if needed.", True),
                                 ("They'll come if they need you.", False), ("If you're needed, they'll come.", False)):
            with self.subTest(shorter=shorter):
                self.assertEqual(review.drops_setup(source, full, shorter), dropped)
        # A line that is already wrong may still be shortened.
        self.assertFalse(review.drops_setup(source, "If you need them, they'll stop by.", "If you need them, they'll come."))
