"""Preserve complete speech when selecting shorter wording or stretching a take."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from relay import actor_pipeline as actor, slot_fill


class KeepDialogue(unittest.TestCase):
    def test_commands_and_orphaned_objects(self):
        for line, fragment in (
            ('Sit down and eat.', 'Sit down.'),
            ('Get your bags, then go!', 'Get your bags!'),
            ('Wait here, but keep quiet.', 'Wait here.'),
            ('I gave him the book.', 'Him the book.'),
        ):
            with self.subTest(line=line):
                self.assertTrue(actor.loses_spoken_meaning(line, fragment))
                self.assertFalse(actor.keeps_the_line('Реплика.', line, fragment))
        self.assertFalse(actor.loses_spoken_meaning('Sit down and eat.', 'Sit and eat.'))
        self.assertFalse(actor.loses_spoken_meaning('I gave him the book.', 'I handed it over.'))

    def choose(self, brief, heard):
        render = Mock(return_value=('short', dict(seconds=1., requested_text=brief)))
        picked, _ = actor.choose_take(
            'full', dict(requested_text='Sit down and eat.', seconds=2.5), 1.8, fit=lambda *args:args,
            render=render, seeds=(), concise=lambda: brief, concise_seeds=(42,),
            shorten_first=True, repair_failed_voice=True,
            check=lambda p,r:dict(readback=heard if p=='short' else r['requested_text'], error=0.))
        return picked, render

    def test_dropped_command_is_never_rendered(self):
        picked, render = self.choose('Sit down.', 'Sit down.')
        self.assertEqual(picked, 'full')
        render.assert_not_called()

    def test_shorter_take_must_prove_ending_even_in_fallback(self):
        for heard in (None, 'Sit and'):
            with self.subTest(heard=heard):
                self.assertEqual(self.choose('Sit and eat.', heard)[0], 'full')
        self.assertEqual(self.choose('Sit and eat.', 'Sit and eat.')[0], 'short')


class GuardedStretch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'take.wav'
        x = .1*np.sin(2*np.pi*225*np.arange(48000)/48000)
        sf.write(self.path, x, 48000, subtype='FLOAT')
        self.text = 'Please come home now.'
        self.good = dict(error=.125, readback=self.text)
        self.receipt = dict(requested_text=self.text, seconds=1.)
        self.tempo = patch.object(slot_fill._fit, '_atempo',
            side_effect=lambda samples, factor, **kw: np.pad(samples, (0, 3840)))
        self.render = self.tempo.start()
        self.addCleanup(self.tempo.stop)

    def stretch(self, *checks, natural=True, tail=actor.missing_tail_words):
        return slot_fill.slot_fill_rendered_take(
            self.path, self.receipt, span_seconds=2., window=2., words=4, ffmpeg='mock',
            cfg=dict(slot_fill.settings({}), natural_voice=natural),
            check=Mock(side_effect=checks) if checks else None, tail_missing=tail)

    def test_before_needs_positive_evidence(self):
        for checks in ((), (dict(error=0.),), (dict(error=0., readback='Please come'),),
                       (dict(self.good, error=.251),), (dict(self.good, critical=True),),
                       (dict(readback=self.text),), (dict(self.good, error=float('nan')),)):
            with self.subTest(checks=checks):
                self.assertEqual(self.stretch(*checks)[0], self.path)
        self.assertEqual(self.stretch(self.good, tail=None)[0], self.path)
        self.render.assert_not_called()

    def test_after_needs_positive_evidence_and_no_decline(self):
        for after in (dict(error=0.), dict(error=0., readback='Please come'),
                      dict(self.good, critical=True), dict(self.good, error=.12501),
                      dict(self.good, error=.25), dict(readback=self.text)):
            with self.subTest(after=after):
                path, receipt = self.stretch(self.good, after)
                self.assertEqual(path, self.path)
                self.assertEqual(receipt['slot_fill']['reason'], 'readback_rejected')
                self.assertEqual(list(self.path.parent.glob('*.wav')), [self.path])

    def test_measured_success_and_legacy_offline_path(self):
        target, receipt = self.stretch(self.good, self.good)
        self.assertNotEqual(target, self.path)
        self.assertTrue(receipt['slot_fill']['readback']['after']['tail_ok'])
        self.assertNotEqual(self.stretch(natural=False)[0], self.path)
