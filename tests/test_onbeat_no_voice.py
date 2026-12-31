"""A long line on the beat needs some singer in every piece, even beside two proven lyrics."""
import unittest

import numpy as np

from relay.actor_pipeline import protect_song_phrases


VOICE = {'Music': .48, 'Speech': .33, 'Singing': .02}
NO_VOICE = {'Music': .48, 'Speech': .33}  # the classifier omits labels below its top ones
LYRICS = [{'Music': .44, 'Speech': .18, 'Singing': .03}, {'Music': .425, 'Speech': .128, 'Singing': .103}]


def kept(*lead):
    """Ids kept for one 8.24 s shouted line, scored in two pieces, then two sung lines over a steady beat."""
    cues, evidence = [], {}
    for i, (start, end, speech, music) in enumerate([(2.4, 10.64, .56, .07), (11.04, 12.04, .39, .29),
                                                     (12.44, 13.44, .39, .29)]):
        cues.append(dict(id=i, start=start, end=end, text='слова песни', language='ru', words=[]))
        evidence[i] = dict(events={'Speech': speech, 'Music': music, 'Singing': .04}, features=dict(
            rms_active_db=-13.7, voiced_fraction=.407, f0_median_hz=326.5, pitch_range_semitones=24.27,
            longest_held_note_s=.24, tone_share=.176, tone_run_s=.35, jumps=round(7.3*(end-start))))
    bed = np.where(np.arange(17440) % 500 < 50, .3, .1)
    protect_song_phrases(cues, evidence, background=np.stack([bed, bed], axis=1).astype('float32'), rate=1000,
                         mix_events=lambda spans: [*lead, *LYRICS])
    return [c['id'] for c in cues if c.get('nonverbal') == 'singing_continuation']


class OnBeatNoVoice(unittest.TestCase):
    def test_lead_without_a_voice_in_every_piece_is_dubbed(self):
        # Control: the same passage is kept when both pieces have a faint singer.
        self.assertEqual(kept(VOICE, VOICE), [0, 1, 2])
        for lead in ((NO_VOICE, NO_VOICE), (VOICE, NO_VOICE), (NO_VOICE, VOICE)):
            with self.subTest(lead=lead):
                self.assertEqual(kept(*lead), [])


if __name__ == '__main__':
    unittest.main()
