import shutil
import tempfile
import unittest
from pathlib import Path

from relay import dialogue_units, slot_fill


class DubPauseTimingTest(unittest.TestCase):
    def group(self, rows, language='ru'):
        turns = [dict(start=0., end=15., speaker='S')]
        cues = [dict(id=str(i), language=language, speaker='S', start=a, end=b,
                     text=text, words=[dict(start=a, end=b, text=text, probability=.95)])
                for i, (a, b, text) in enumerate(rows)]
        return dialogue_units.group_units(
            cues, [], turns, origin=0., end=15., render_start=0., render_end=15.,
            fragment_seconds=1.5, issues=[dict(kind='check', cue=cues[-1]['id'])])

    def test_separate_late_speech_keeps_its_own_onset_and_issue(self):
        rows = [(1., 3.592, 'Вы уже получили'), (4.203, 4.603, 'письмо'),
                (5.323, 5.924, 'вчера,'), (8.246, 9.186, 'верно?')]
        cues, issues = self.group(rows)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]['source_cue_ids'], ['0', '1', '2'])
        self.assertEqual(cues[0]['end'], 5.924)
        self.assertEqual(cues[1]['start'], 8.246)
        self.assertEqual(issues, [dict(kind='check', cue=cues[1]['id'], member_cue_id='3')])

    def test_non_english_tails_keep_their_own_onset_and_can_use_spare_time(self):
        for language, head, tail in [('es', 'Cuando', 'llegues.'),
                                     ('fra', 'Je reviens', 'demain.'),
                                     ('pt-BR', 'Eu vou', 'agora.'),
                                     ('de_DE', 'Ich komme', 'morgen.'),
                                     ('ja', 'こんにちは', '元気ですか？'),
                                     ('ar', 'متى', 'تأتي؟')]:
            with self.subTest(language=language):
                cues, _ = self.group([(1., 2., head), (4., 5., tail)], language)
                self.assertEqual([c['start'] for c in cues], [1., 4.])
                self.assertEqual(self.plan(language=language)['duration_factor'], 1.30)
                self.assertEqual(self.plan(language=language, slot_fill_max_slowdown=1.13)['duration_factor'], 1.13)

    def test_english_and_unknown_language_keep_existing_timing(self):
        for language in ('en', 'EN_US', 'eng', 'en-GB', 'English', None, 'und', 'auto', 'zxx'):
            with self.subTest(language=language):
                cues, _ = self.group([(1., 2., 'Come'), (4., 5., 'here.')], language)
                self.assertEqual(len(cues), 1)
                self.assertEqual(self.plan(language=language)['duration_factor'], 1.18)

    def test_normal_breath_and_tiny_fragment_still_join(self):
        for end, onset, language in [(2., 2.8, 'ru'), (1.2, 3.2, 'ru'), (1.2, 3.2, 'es')]:
            with self.subTest(end=end, onset=onset, language=language):
                cues, _ = self.group([(1., end, 'Когда'), (onset, onset+1., 'будете?')], language)
                self.assertEqual(len(cues), 1)

    def plan(self, *, words=12, window=5., language='ru', **settings):
        settings.setdefault('slot_fill_adaptive_dub',True)
        cfg = dict(slot_fill.settings(settings), dubbed=dialogue_units.non_english_source(language))
        return slot_fill.plan(2.56, 4.94, window, words=words, cfg=cfg)

    def test_fast_line_uses_spare_time_only_when_safe(self):
        self.assertEqual(self.plan(slot_fill_adaptive_dub=False)['duration_factor'],1.18)
        self.assertFalse(slot_fill.settings({})['adaptive_dub'])
        self.assertEqual(self.plan()['duration_factor'], 1.30)
        self.assertAlmostEqual(self.plan(words=9)['words_per_second_after'], 2.75)
        self.assertEqual(self.plan(words=8)['duration_factor'], 1.18)
        self.assertEqual(self.plan(window=3.3)['duration_factor'], 1.18)
        self.assertEqual(self.plan(slot_fill_max_slowdown=1.12)['duration_factor'], 1.12)
        self.assertEqual(self.plan(slot_fill_max_slowdown=1.18)['duration_factor'], 1.18)
        self.assertFalse(self.plan(slot_fill=False)['applied'])

    @unittest.skipUnless(shutil.which('ffmpeg'), 'requires ffmpeg')
    def test_single_tempo_pass_preserves_pitch_and_stays_in_slot(self):
        import numpy as np
        rate = slot_fill.RATE
        signal = (.25*np.sin(2*np.pi*220*np.arange(round(2.56*rate))/rate)).astype('float32')
        result, info = slot_fill.slow_take(signal, rate, self.plan(), ffmpeg=shutil.which('ffmpeg'))
        self.assertFalse(info['overshoot'])
        self.assertAlmostEqual(len(result)/rate, 2.56*1.30, delta=.05)
        peak = np.argmax(np.abs(np.fft.rfft(result))) * rate / len(result)
        self.assertAlmostEqual(peak, 220., delta=1.)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'requires ffmpeg')
    def test_rejected_slowdown_keeps_original_take(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'fast.wav'
            rate = slot_fill.RATE
            sf.write(source, .25*np.sin(2*np.pi*220*np.arange(round(2.56*rate))/rate), rate)
            original = source.read_bytes()
            path, report = slot_fill.slot_fill_rendered_take(
                source, dict(seconds=2.56), span_seconds=4.94, window=5., words=12,
                cfg=dict(slot_fill.settings({'slot_fill_adaptive_dub':True}), dubbed=True), ffmpeg=shutil.which('ffmpeg'),
                check=lambda path, receipt: dict(critical=path != source))
            self.assertEqual(report['slot_fill']['reason'], 'readback_rejected')
            self.assertEqual(report['slot_fill']['planned_duration_factor'], 1.30)
            self.assertEqual(path, source)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(list(source.parent.iterdir()), [source])
