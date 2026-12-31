import copy
import unittest

import numpy as np

from relay.call_span import recover_call_spans

RATE, ORIGIN, SECONDS = 48000, 10., 18
LONG = [(14.40, 15.00), (15.16, 15.90), (16.04, 16.66), (16.80, 17.26)]
SPLASHED = [(21.10, 21.70), (21.84, 22.89)]


def add(audio, a, b, db, voiced=True):
    """One gliding harmonic syllable, or a noise burst, at an RMS level in dB."""
    count = round((b-a)*RATE)
    if voiced:
        phase = 2*np.pi*np.cumsum(np.linspace(330, 430, count))/RATE
        sound = sum(np.sin(k*phase)/k for k in range(1, 6))
    else:
        sound = np.random.default_rng(7).standard_normal(count)
    sound *= 10**(db/20)/np.sqrt(np.mean(sound**2))
    ramp = np.minimum(1, np.minimum(np.arange(count), np.arange(count)[::-1])/(.005*RATE))
    at = round((a-ORIGIN)*RATE)
    audio[at:at+count] += (sound*ramp)[:, None]


def scene(syllables, word, turn, call=.079, db=-14):
    audio = np.random.default_rng(1).standard_normal((SECONDS*RATE, 2))*10**(-45/20)
    for a, b in syllables:
        add(audio, a, b, db)
    cue = {'id': 'unit', 'source_cue_ids': ['raw'], 'start': word[0], 'end': word[1], 'speech_start': word[0],
           'speech_end': word[1], 'text': 'Маша!', 'language': 'ru', 'basis': 'audio', 'speaker': 'SPEAKER_00',
           'words': [{'text': 'Маша!', 'start': word[0], 'end': word[1], 'probability': .8}]}
    relative = {'text': 'Маша!', 'start': word[0]-ORIGIN, 'end': word[1]-ORIGIN}
    return {'cues': [cue], 'turns': [{'start': turn[0], 'end': turn[1], 'speaker': 'SPEAKER_00'}],
            'segments': [{**relative, 'words': [dict(relative)]}],
            'evidence': {'raw': {'events': {'Speech': .3, 'Yell': call, 'Music': .04, 'Singing': .01}}},
            'speech': audio, 'start': 12., 'end': 26., 'claimed': []}


def long_call(**options):
    return scene(LONG, (15.212, 16.592), (14.758, 17.275), **options)


def splashed_call():
    s = scene(SPLASHED, (21.582, 22.68), (20.975, 23.825), call=.058)
    add(s['speech'], 22.90, 24.5, -26, voiced=False)
    return s


def recover(s):
    recover_call_spans(s['cues'], s['turns'], s['segments'], s['evidence'], s['speech'], RATE, origin=ORIGIN,
                       start=s['start'], end=s['end'], claimed=s['claimed'])
    return s['cues'][0]


class CallSpanTests(unittest.TestCase):
    def assert_unchanged(self, s):
        before = copy.deepcopy(s['cues'])
        recover(s)
        self.assertEqual(s['cues'], before)

    def assert_span(self, cue, start, end):
        self.assertAlmostEqual(cue['start'], start, delta=.04)
        self.assertAlmostEqual(cue['end'], end, delta=.04)
        self.assertAlmostEqual(cue['cue_seconds'], cue['end']-cue['start'])

    def test_whole_call_is_measured_and_the_words_stay_as_evidence(self):
        s = long_call()
        words = copy.deepcopy(s['cues'][0]['words'])
        cue = recover(s)
        self.assert_span(cue, 14.40, 17.26)
        self.assertEqual(cue['words'], words)
        self.assertEqual(cue['original_word_onset'], 15.212)
        self.assertEqual(cue['call_span']['word_span'], [15.212, 16.592])
        self.assertEqual(cue['speech_start'], 14.758)          # the voice reference stays inside the raw turn

    def test_call_ends_before_the_splash(self):
        self.assert_span(recover(splashed_call()), 21.10, 22.89)

    def test_opposite_phase_voice_is_not_cancelled(self):
        s = long_call()
        s['speech'][:, 1] *= -1
        self.assert_span(recover(s), 14.40, 17.26)

    def test_ungrouped_cue_uses_its_own_evidence(self):
        s = long_call()
        s['cues'][0].pop('source_cue_ids')
        s['cues'][0]['id'] = 'raw'
        self.assert_span(recover(s), 14.40, 17.26)

    def test_uncertain_labels_change_nothing(self):
        for labels in ({'Yell': .03}, {'Speech': .1}, {'Music': .2}, {'Singing': .06}, {'Choir': .06}, {'Yell': float('nan')}):
            with self.subTest(labels):
                s = long_call()
                s['evidence']['raw']['events'].update(labels)
                self.assert_unchanged(s)
        s = long_call()
        s['evidence'] = {}
        self.assert_unchanged(s)

    def test_protected_cues_change_nothing(self):
        for flag in ({'unclear': True}, {'singing': True}, {'nonverbal': 'scream'}, {'turn_overlap': True},
                     {'caption': {'text': 'Masha!'}}, {'caption_index': 0}, {'basis': 'caption'}, {'language': 'es'}):
            with self.subTest(flag):
                s = long_call()
                s['cues'][0].update(flag)
                self.assert_unchanged(s)

    def test_neighbors_change_nothing(self):
        near = {'start': 17.45, 'end': 17.9}
        for key, row in (('turns', {**near, 'speaker': 'SPEAKER_01'}), ('turns', {**near, 'speaker': 'SPEAKER_00'}),
                         ('cues', {**near, 'id': 'next', 'words': []}),
                         ('segments', {'start': 7.45, 'end': 7.9, 'words': [{'start': 7.45, 'end': 7.9}]}),
                         ('claimed', {'id': 'other', 'source_start': 13.8, 'source_end': 14.3})):
            with self.subTest(key=key, row=row):
                s = long_call()
                s[key].append(row)
                self.assert_unchanged(s)

    def test_committed_call_keeps_its_committed_span(self):
        s = long_call()
        s['claimed'] = [{'id': 'unit', 'source_start': 15.212, 'source_end': 16.592}]
        self.assert_unchanged(s)
        cue = recover(long_call())
        s = long_call()
        s['claimed'] = [{'id': 'unit', 'source_start': cue['start'], 'source_end': cue['end']}]
        self.assertEqual(recover(s)['start'], cue['start'])

    def test_call_and_guards_stay_in_one_window(self):
        for edge in ({'start': 14.2}, {'end': 17.4}):
            with self.subTest(edge):
                self.assert_unchanged({**long_call(), **edge})

    def test_signal_doubt_changes_nothing(self):
        self.assert_unchanged(long_call(db=-34))
        s = long_call()                                        # a second, weaker voice right behind the call
        add(s['speech'], 17.36, 17.8, -26)
        self.assert_unchanged(s)
        s = scene(LONG[1:3], (15.212, 16.592), (14.758, 17.275))      # loud noise instead of outer syllables
        for a, b in (LONG[0], LONG[3]):
            add(s['speech'], a, b, -14, voiced=False)
        self.assert_unchanged(s)
        s = long_call()                                        # no measurable end
        add(s['speech'], 17.26, 20., -14)
        self.assert_unchanged(s)
        s = long_call()
        s['speech'][round(5*RATE), 0] = np.nan
        self.assert_unchanged(s)


if __name__ == '__main__':
    unittest.main()
