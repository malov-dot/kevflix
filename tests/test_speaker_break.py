import unittest
from relay.russian_corrections import split_exchanges
from relay.chorus import metered_stanzas


class SpeakerBreak(unittest.TestCase):
    def setUp(self):
        words = [dict(text=' '+w, start=t, end=t+.5, probability=.91)
                 for w,t in zip("забери этот пакет я уже взял".split(), [1,1.5,2,2.65,3.15,3.65])]
        self.cue = dict(id='a', text=''.join(w['text'] for w in words).strip(), words=words,
                        start=1., end=4.15, basis='audio', speaker='a', language='ru',
                        overlap_intervals=[[2.48,2.8]])

    def check_rows(self,score=.2, **kw):
        return split_exchanges([dict(self.cue, **kw)], [], [], 0., window=(0.,6.,7.),
                               compare=lambda *args:score)

    def test_two_turns(self):
        rows = self.check_rows()
        self.assertEqual([c['text'] for c in rows],['забери этот пакет','я уже взял'])
        self.assertEqual(rows[0]['end'],2.5)
        self.assertEqual(rows[1]['start'],2.65)
        self.assertEqual(sum((c['words'] for c in rows), []),self.cue['words'])
        self.assertTrue(all(c['speaker'] is None and c['separate_reply'] for c in rows))

    def test_single_utterance_wrapper_keeps_timed_handoff(self):
        from relay.dialogue_units import _unit
        cue = _unit([self.cue], 'transcript-utterance', 'a')
        cue['overlap_intervals'] = self.cue['overlap_intervals']
        rows = self.check_rows(**cue)
        self.assertEqual(len(rows), 2)
        self.assertEqual([w for c in rows for w in c['words']], cue['words'])
        for c in rows:
            self.assertEqual(c['split_parent'], cue['id'])
            self.assertIsNone(c['speaker'])
            self.assertFalse(set(c) & {'dialogue_unit', 'source_intervals', 'source_cue_ids'})
        for changes in (dict(source_cue_ids=['a','b']),dict(source_intervals=[[1.,4.]]),
                        dict(dialogue_unit=dict(cue['dialogue_unit'],basis='caption')),
                        dict(words=[dict(w,source_cue_id='b') for w in cue['words']])):
            self.assertEqual(len(self.check_rows(**dict(cue,**changes))),1)

    def test_no_ambiguous_cut(self):
        for score in (None,.65,-1,float('nan')):
            self.assertEqual(len(self.check_rows(score)),1)
        for changes in (dict(singing=True),dict(overlapped=True),dict(overlap_intervals=[]),
                        dict(language='en'),dict(unclear=True),dict(caption_index=1)):
            self.assertEqual(len(self.check_rows(**changes)),1)

    def test_meter_and_rhyme(self):
        rows = [dict(id=i, language='ru', start=2*i, end=2*i+1.65,text=text)
                for i,text in enumerate(['заиграй гармошка','на окне есть кошка',
                                         'ты постой немножко','вот моя картошка'])]
        evidence = {i:dict(features=dict(tone_run_s=.5,tone_share=.5)) for i in range(4)}
        self.assertEqual(list(metered_stanzas(rows,evidence)),[range(4)])
        self.assertFalse(list(metered_stanzas(rows,{})))
        from relay.actor_pipeline import protect_song_phrases
        import numpy as np
        for record in evidence.values():
            record.update(events=dict(Speech=.8,Singing=.01,Music=.1))
            record['features'].update(rms_active_db=-23.)
        protect_song_phrases(rows,evidence,background=np.full((8*16000,2),.15),rate=16000)
        self.assertFalse(any(row.get('unclear') for row in rows))
        rows[2]['start'] += .23
        self.assertFalse(list(metered_stanzas(rows,evidence)))

    def test_single_backed_long_note_without_neighbor_does_not_capture_spoken_reply(self):
        import numpy as np
        from relay.actor_pipeline import protect_song_phrases
        for speech, duration, background, expected in (
                (.12,3.8,.15,True),(.30,3.8,.15,True),(.30,2.,.15,False),
                (.60,3.8,.15,False),(.12,3.8,0.,False)):
            row = dict(id='a', language='ru', start=0., end=duration)
            evidence = {'a':dict(features=dict(tone_run_s=.5,longest_held_note_s=.52,
                                voiced_fraction=.74,rms_active_db=-20),
                                events=dict(Speech=speech,Singing=.08,Music=.14))}
            protect_song_phrases([row],evidence,background=np.full((64000,2),background),rate=16000)
            self.assertEqual(bool(row.get('unclear')),expected)

    def test_sustained_movement_still_requires_voicing(self):
        import numpy as np
        from relay.actor_pipeline import protect_song_phrases
        for voiced,expected in ((.36,True),(.14,False)):
            row=dict(id='b',language='ru',start=0.,end=2.7)
            evidence={'b':dict(features=dict(tone_run_s=.72,longest_held_note_s=.14,
                       voiced_fraction=voiced,rms_active_db=-21),
                       events=dict(Speech=.12,Singing=.1,Music=.3))}
            protect_song_phrases([row],evidence,background=np.full((48000,2),.15),rate=16000)
            self.assertEqual(bool(row.get('unclear')),expected)
