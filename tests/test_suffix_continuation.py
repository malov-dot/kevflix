import json
import tempfile
import unittest
from pathlib import Path

from relay.russian_corrections import previous_cuts, split_exchanges


EDGE = 100.
SOURCE = 'Вчера вечером плащ-накидка лежала на старом столе,'
HEARD = 'плащ накидка лежала на старом столе,'
TAIL = 'а сегодня её никто не может найти.'


def timed(text, start, end, lead=' '):
    tokens = text.split()
    step = (end-start) / len(tokens)
    return [dict(text=lead+w, start=start+i*step, probability=.9,
                 end=end if i == len(tokens)-1 else start+(i+1)*step-.02)
            for i,w in enumerate(tokens)]


def reading(heard=HEARD, tail=TAIL, lead=' ', **changes):
    words = timed(heard, EDGE-2.6, EDGE+.078, lead) + timed(tail, EDGE+.158, EDGE+5.958, lead)
    return dict(dict(id='second', text=heard+' '+tail, words=words, start=words[0]['start'],
                     end=words[-1]['end'], basis='audio', language='ru', speaker='a'), **changes)


def committed(**changes):
    return dict(dict(source_start=EDGE-4.437, source_end=EDGE+.081, start=EDGE-4.4,
                     end=EDGE-.2, source_text=SOURCE), **changes)


def split(cue, takes=(), *, others=(), issues=None, window=(EDGE-3, EDGE+20, EDGE+23), **options):
    return split_exchanges([cue, *others], [] if issues is None else issues, takes, EDGE,
                           window=window, revision=1, **options)


class SuffixContinuation(unittest.TestCase):
    def check_tail(self, rows, cue, reason, tail=TAIL):
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]['text'], tail)
        self.assertEqual((rows[1]['start'], rows[1]['end']), (EDGE+.158, EDGE+5.958))
        self.assertEqual([w for row in rows for w in row['words']], cue['words'])
        for row in rows:
            self.assertEqual((row['split_parent'], row['split_reason']), (cue['id'], reason))

    def test_committed_take_that_began_before_the_analysis(self):
        cue = reading()
        self.check_tail(split(cue, [committed()]), cue, 'committed_prefix')

    def test_prepared_window_clause(self):
        words = timed(SOURCE, EDGE-4.437, EDGE+.081) + timed('а сегодня её никто', EDGE+.158, EDGE+3)
        first = dict(id='first', text=''.join(w['text'] for w in words).strip(), words=words,
                     start=words[0]['start'], end=words[-1]['end'], basis='audio', language='ru', speaker='a')
        rows = split_exchanges([first], [], [], EDGE-20, window=(EDGE-23, EDGE, EDGE+3), revision=1)
        self.assertEqual((rows[0]['text'], rows[0]['split_reason']), (SOURCE, 'window_clause'))
        scope = dict(source_fingerprint='source', engine_fingerprint='engine', audio_index=0)
        plan = dict(protection_scope=scope, engine_fingerprint='engine', all_cues=rows,
                    report=dict(render_end=EDGE, end=EDGE+3))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'chunk-000000'/'actor-prepared-plan.json'
            path.parent.mkdir()
            path.write_text(json.dumps(plan), encoding='utf-8')
            cuts = previous_cuts(Path(root)/'chunk-000001', scope, 1, EDGE)
        self.assertEqual(len(cuts), 1)
        cue = reading()
        self.check_tail(split(cue, prepared=cuts), cue, 'prepared_prefix')
        # Another window's English already plays over the new words.
        spill = committed(source_start=EDGE-9, source_end=EDGE-5, start=EDGE-9, end=EDGE+.4)
        self.assertEqual(split(cue, [spill], prepared=cuts), [cue])

    def test_hyphenated_text_with_separately_timed_parts(self):
        text = 'плащ-накидка лежала на старом столе, '+TAIL
        for heard, lead in ((HEARD, ' '), (HEARD, ''), ('плащ -накидка лежала на старом столе,', '')):
            with self.subTest(heard=heard, lead=lead):
                cue = reading(heard, lead=lead, text=text)
                self.check_tail(split(cue, [committed()]), cue, 'committed_prefix')

    def test_separate_punctuation_stays_with_the_earlier_clause(self):
        cue = reading()
        i = next(i for i,w in enumerate(cue['words']) if w['text'].endswith(','))
        last = cue['words'][i]
        cue['words'][i:i+1] = [dict(last, text=' столе'), dict(last, text=',', start=last['end'], end=last['end']+.02)]
        self.check_tail(split(cue, [committed()]), cue, 'committed_prefix')

    def test_other_language(self):
        tail = 'pero hoy nadie puede encontrarla.'
        cue = reading('lámpara estaba sobre aquella mesa,', tail, language='es')
        take = committed(source_text='Anoche la lámpara estaba sobre aquella mesa,')
        self.check_tail(split(cue, [take]), cue, 'committed_prefix', tail)

    def test_weak_source_evidence_leaves_the_cue_whole(self):
        for name, changes in dict(
                english_overlaps_tail=dict(end=EDGE+.3),
                source_reaches_tail=dict(source_end=EDGE+.2),
                different_end_time=dict(source_end=EDGE-.2),
                start_was_audible=dict(source_start=EDGE-3),
                different_word=dict(source_text=SOURCE.replace('старом', 'новом')),
                unheard_last_word=dict(source_text=SOURCE[:-1]+' там,'),
                finished_sentence=dict(source_text=SOURCE[:-1]+'.'),
                repeated_phrase=dict(source_text=HEARD+' '+HEARD),
                missing_text=dict(source_text=None)).items():
            with self.subTest(name):
                cue = reading()
                self.assertEqual(split(cue, [committed(**changes)]), [cue])

    def test_weak_reading_leaves_the_cue_whole(self):
        for name, cue in dict(
                too_few_words=reading('на старом столе,'),
                extra_word=reading(HEARD[:-1]+' там,'),
                phrase_said_again=reading(tail=HEARD+' '+TAIL),
                voice_over_cut=reading(overlap_intervals=[[EDGE-.1, EDGE+.3]]),
                voice_over_match=reading(overlap_intervals=[[EDGE-2, EDGE-1.5]]),
                overlapped=reading(overlapped=True),
                unclear=reading(unclear=True),
                different_text=reading(text=HEARD+' '+TAIL+' Да.')).items():
            with self.subTest(name):
                self.assertEqual(split(cue, [committed()]), [cue])

    def test_conflicting_context_leaves_the_cue_whole(self):
        cue = reading()
        self.assertEqual(split(cue, [committed()], window=(EDGE-4, EDGE+20, EDGE+23)), [cue])
        self.assertEqual(split(cue, [committed()], issues=[dict(kind='uncertain_transcript', cue='second')]), [cue])
        later = committed(source_start=EDGE+3, source_end=EDGE+5, start=EDGE+3, end=EDGE+5, source_text='Да.')
        self.assertEqual(split(cue, [committed(), later]), [cue])
        early = committed(source_start=EDGE+6, source_end=EDGE+8, start=EDGE+5.5, end=EDGE+8, source_text='Да.')
        self.assertEqual(split(cue, [committed(), early]), [cue])
        other = dict(id='other', text='Да.', words=timed('Да.', EDGE+1, EDGE+1.5), start=EDGE+1, end=EDGE+1.5,
                     basis='audio', language='ru', speaker='b')
        self.assertEqual(split(cue, [committed()], others=[other]), [cue, other])


if __name__ == '__main__':
    unittest.main()
