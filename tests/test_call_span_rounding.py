import copy
import unittest

import numpy as np

from relay.call_span import PAUSE, recover_call_spans

RATE, ORIGIN, SECONDS, HOP = 48000, 2860., 16, .01
FIRST, SECOND = (2871.142, 2871.542), (2871.742, 2872.862)
WORD, TURN = (2871.502, 2872.802), (2871.102, 2872.902)


def scene(shift=0., extra=0.):
    """Two loud syllables on the detector's 10 ms grid, so the measured pause is exactly PAUSE+extra."""
    audio = np.random.default_rng(1).standard_normal((SECONDS*RATE, 2))*10**(-45/20)
    for a, b in (FIRST, (SECOND[0]+extra, SECOND[1])):
        count = round((b-a)*RATE)
        phase = 2*np.pi*np.cumsum(np.linspace(330, 430, count))/RATE
        sound = sum(np.sin(k*phase)/k for k in range(1, 6))
        sound *= 10**(-14/20)/np.sqrt(np.mean(sound**2))
        ramp = np.minimum(1, np.minimum(np.arange(count), np.arange(count)[::-1])/(.005*RATE))
        at = round((a+shift-ORIGIN)*RATE)
        audio[at:at+count] += (sound*ramp)[:, None]
    start, end = WORD[0]+shift, WORD[1]+shift
    cue = {'id': 'unit', 'source_cue_ids': ['raw'], 'start': start, 'end': end, 'speech_start': start, 'speech_end': end,
           'text': 'Эй!', 'language': 'ru', 'basis': 'audio', 'speaker': 'SPEAKER_00',
           'words': [{'text': 'Эй!', 'start': start, 'end': end, 'probability': .8}]}
    relative = {'text': 'Эй!', 'start': start-ORIGIN, 'end': end-ORIGIN}
    return {'cues': [cue], 'turns': [{'start': TURN[0]+shift, 'end': TURN[1]+shift, 'speaker': 'SPEAKER_00'}],
            'segments': [{**relative, 'words': [dict(relative)]}],
            'evidence': {'raw': {'events': {'Speech': .3, 'Yell': .079, 'Music': .04, 'Singing': .01}}}, 'speech': audio}


def recover(s):
    recover_call_spans(s['cues'], s['turns'], s['segments'], s['evidence'], s['speech'], RATE, origin=ORIGIN,
                       start=ORIGIN+1, end=ORIGIN+SECONDS-1)
    return s['cues'][0]


class CallSpanRoundingTests(unittest.TestCase):
    def test_pause_rounded_above_the_limit_stays_one_call(self):
        self.assertGreater(SECOND[0]-FIRST[1], PAUSE)          # the rounding this test is about
        cue = recover(scene())
        self.assertAlmostEqual(cue['start'], FIRST[0], delta=.001)
        self.assertAlmostEqual(cue['end'], SECOND[1], delta=.001)

    def test_longest_pause_does_not_depend_on_position(self):
        for hops in range(1, 10):                              # each position rounds differently
            with self.subTest(hops=hops):
                cue = recover(scene(shift=hops*HOP))
                self.assertAlmostEqual(cue['start'], FIRST[0]+hops*HOP, delta=.001)
                self.assertAlmostEqual(cue['end'], SECOND[1]+hops*HOP, delta=.001)

    def test_pause_one_hop_too_long_changes_nothing(self):
        for hops in range(10):
            with self.subTest(hops=hops):
                s = scene(shift=hops*HOP, extra=HOP)
                before = copy.deepcopy(s['cues'])
                recover(s)
                self.assertEqual(s['cues'], before)


if __name__ == '__main__':
    unittest.main()
