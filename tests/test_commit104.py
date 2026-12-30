"""CPU-only delivery transactions with temporary SQLite stores and synthetic bytes."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from relay import beta_line_ledger as ledger, speakers
from relay.movie_pipeline import actors, snapshot
from relay.movie_pipeline.stages import Claimed, Prepared
from relay.store import Store


BASE = 'speaker-001'
SOFT = BASE + '-whisper'
LOUD = BASE + '-yell'


class DeliveryCommitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = Store(self.root / 'store')
        self.config = dict(speaker_similarity=.70, speaker_margin=.06)
        identity = patch.object(speakers, 'embedding_space_identity', return_value='fixture-space')
        identity.start()
        self.addCleanup(identity.stop)
        cls = speakers.SpeakerBank
        if not actors._INSTALLED.get(id(cls)):
            self.addCleanup(actors._INSTALLED.pop, id(cls))
            self.addCleanup(setattr, cls, 'bind', cls.bind)
            self.addCleanup(setattr, cls, 'attach_reference', cls.attach_reference)
            actors.install(speakers)
        for job in ('film', 'other'):
            self.store.put_job(job, job, {'revision': 1})
        self.sequence = 0

    def prepare(self, *styles, job='film'):
        self.sequence += 1
        self.store.request_chunk(job, self.sequence, {})
        self.store.update_chunk(job, self.sequence, 'working', claim_token=1)
        folder = self.root / str(self.sequence)
        folder.mkdir()
        private = snapshot.snapshot_store(self.store, folder / 'snapshot', Store)
        bank = speakers.SpeakerBank(private, job, self.config)
        with actors.capture(bank.known) as capture:
            mapping, problems = bank.bind({'turn': [1., self.sequence / 100]})
            self.assertEqual((mapping, problems), ({'turn': BASE}, []))
            voices = {}
            for index, key in enumerate((BASE, *styles)):
                path = folder / (key + '.wav')
                path.write_bytes(f'{job}-{self.sequence}-{key}'.encode())
                voices[key] = bank.attach_reference(key, path, key, source_intervals=[[index*4., index*4.+3.]])
        path = folder / 'actor-prepared-plan.json'
        path.write_text(json.dumps({'voices': voices}), encoding='utf-8')
        return Prepared(Claimed(job, self.sequence, 1, 1, 100, 0.), 'prepared', plan_path=str(path),
                        plan_voices=json.loads(path.read_text(encoding='utf-8'))['voices'],
                        snapshot_speakers=private.speakers(job), capture=capture)

    def commit(self, plan):
        claim = plan.claim
        fence = {key: getattr(claim, key) for key in ledger.FENCE_KEYS}
        return actors.commit_actors(self.store, fence, claim.job_id, self.config,
                                    speakers_module=speakers, ledger_module=ledger, prepared=plan)

    def test_atomic_first_bind_and_persistence_per_movie(self):
        plan = self.prepare(SOFT, LOUD)
        self.assertEqual(set(plan.capture.attached), {BASE, SOFT, LOUD})
        self.assertEqual(self.store.speakers('film'), {})
        result = self.commit(plan)
        self.assertEqual(result['status'], 'committed')
        self.assertEqual(set(result['attached']), {BASE, SOFT, LOUD})
        self.assertEqual(result['new_speakers'], [BASE])
        self.assertEqual(set(result['writes']), {BASE})
        self.assertEqual(self.store.speakers('other'), {})
        other = self.prepare(SOFT, job='other')
        self.assertEqual(self.commit(other)['status'], 'committed')
        reopened = Store(self.store.directory)
        for job, expected in [('film', plan), ('other', other)]:
            bank = speakers.SpeakerBank(reopened, job, self.config)
            self.assertEqual(set(bank.known), {BASE})
            self.assertEqual(actors.reference_set(bank.known),
                             {k: v['reference_sha256'] for k, v in expected.plan_voices.items()})
            for key, voice in expected.plan_voices.items():
                self.assertEqual(bank.voice(key), voice)
        self.assertNotEqual(plan.plan_voices[SOFT], other.plan_voices[SOFT])

    def test_competing_first_delivery_invalidates_stale_plan_without_overwrite(self):
        self.commit(self.prepare())
        first, stale = self.prepare(SOFT), self.prepare(SOFT)
        self.assertEqual(set(first.capture.attached), {SOFT})
        accepted = self.commit(first)
        self.assertEqual(accepted['status'], 'committed')
        self.assertEqual(accepted['new_speakers'], [])
        winning = self.store.speakers('film')
        result = self.commit(stale)
        self.assertEqual(result['status'], 'changed')
        self.assertEqual(result['reason']['kind'], 'bank_references_changed_since_snapshot')
        self.assertEqual(self.store.speakers('film'), winning)
        invalid = Path(actors.invalidate_plan(stale.plan_path, result['reason']))
        self.assertFalse(Path(stale.plan_path).exists())
        self.assertEqual(json.loads(invalid.read_text(encoding='utf-8'))['voices'], stale.plan_voices)
        reason = json.loads(invalid.with_suffix('.reason.json').read_text(encoding='utf-8'))
        self.assertEqual(reason['reason'], result['reason'])
        fresh = self.prepare(SOFT)
        self.assertEqual(fresh.capture.attached, {})
        self.assertEqual(fresh.plan_voices, first.plan_voices)
        self.assertEqual(self.commit(fresh)['attached'], [])

    def test_tampered_last_delivery_rolls_back_base_and_first_delivery(self):
        plan = self.prepare(SOFT, LOUD)
        Path(plan.plan_voices[LOUD]['reference']).write_bytes(b'replaced after capture')
        result = self.commit(plan)
        self.assertEqual(result['status'], 'changed')
        self.assertEqual(result['reason'], {'kind': 'reference_bytes_changed', 'ident': LOUD})
        self.assertEqual(self.store.speakers('film'), {})

    def test_missing_delivery_rolls_back_centroid(self):
        self.commit(self.prepare())
        before = self.store.speakers('film')
        plan = self.prepare(LOUD)
        Path(plan.plan_voices[LOUD]['reference']).unlink()
        self.assertEqual(self.commit(plan)['status'], 'changed')
        self.assertEqual(self.store.speakers('film'), before)

    def test_unrendered_delivery_not_persisted(self):
        plan = self.prepare(SOFT, LOUD)
        plan.plan_voices.pop(LOUD)
        result = self.commit(plan)
        self.assertEqual(result['status'], 'committed')
        self.assertEqual(set(result['attached']), {BASE, SOFT})
        self.assertEqual(set(actors.reference_set(self.store.speakers('film'))), {BASE, SOFT})

    def test_invalid_delivery_base_cannot_leave_partial_commit(self):
        plan = self.prepare(SOFT)
        plan.capture.attached.pop(BASE)
        plan.plan_voices[BASE] = {'engine': 'actor', 'speaker': BASE}
        self.assertEqual(self.commit(plan)['status'], 'changed')
        self.assertEqual(self.store.speakers('film'), {})

    def test_superseded_chunk_cannot_write_delivery(self):
        plan = self.prepare(LOUD)
        self.store.update_chunk('film', plan.claim.index, 'pending')
        with self.assertRaises(ledger.Superseded):
            self.commit(plan)
        self.assertEqual(self.store.speakers('film'), {})

    def test_reused_plan_checks_delivery_metadata_and_competing_reference_set(self):
        plan = self.prepare(SOFT)
        self.commit(plan)
        before = self.store.speakers('film')
        reused = replace(plan, capture=actors.Capture(before), plan_reused=True)
        result = self.commit(reused)
        self.assertEqual(result['status'], 'committed')
        self.assertEqual(result['writes'], [])
        incorrect = {**reused.plan_voices, SOFT: dict(reused.plan_voices[SOFT], reference_text='other')}
        result = self.commit(replace(reused, plan_voices=incorrect))
        self.assertEqual(result['reason']['kind'], 'reused_plan_differs_from_bank')
        self.assertEqual(self.store.speakers('film'), before)
        self.assertEqual(self.commit(self.prepare(LOUD))['status'], 'committed')
        self.assertEqual(self.commit(reused)['reason']['kind'], 'reused_plan_differs_from_bank')

    def test_changed_plan_delivery_rolls_back_fresh_bind(self):
        self.commit(self.prepare(SOFT))
        before = self.store.speakers('film')
        plan = self.prepare(SOFT, LOUD)
        plan.plan_voices[SOFT]['source_intervals'] = [[100., 103.]]
        result = self.commit(plan)
        self.assertEqual(result['status'], 'changed')
        self.assertEqual(result['reason'], {'kind': 'plan_voice_differs_from_bank', 'ident': SOFT})
        self.assertEqual(self.store.speakers('film'), before)
