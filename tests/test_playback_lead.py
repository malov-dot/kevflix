"""CPU-only playback budget checks with synthetic heartbeats."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from relay import beta_line_ledger as ledger, playback_lead
from relay.coordinator import _ClaimedStore
from relay.movie_pipeline.snapshot import snapshot_store
from relay.store import Store


def heartbeat(**changes):
    return dict(dict(job_id='job', job_revision=3, dub=True, state='playing', epoch=1,
                     observed=99., position=11., ready_through=60., duration=120.), **changes)


class PlaybackLead(unittest.TestCase):
    def lead(self, *sessions):
        def records(table):
            self.assertEqual(table, 'sessions')
            return [dict(payload=s) for s in sessions]
        return playback_lead.seconds(SimpleNamespace(records=records), 'job', 3, 100.)

    def test_minimum_remaining_muxed_time_only_for_current_dub(self):
        self.assertEqual(self.lead(heartbeat(caption_request='off')), 48.)
        self.assertEqual(self.lead(heartbeat(), heartbeat(observed=94., position=25.),
                                   heartbeat(job_id='other', state='paused'),
                                   heartbeat(job_revision=2, ready_through=0.),
                                   heartbeat(dub=False, state='paused')), 29.)
        self.assertEqual(self.lead(heartbeat(duration=50.)), 38.)
        self.assertEqual(self.lead(heartbeat(ready_through=11.5)), 0.)
        self.assertEqual(self.lead(heartbeat(job_revision=2)), 0.)
        self.assertEqual(self.lead(), 0.)

    def test_unready_or_stale_matching_player_blocks_extra_work(self):
        for change in (dict(position=0.), dict(state='buffering'), dict(state='paused'),
                       dict(state='ended'), dict(resource_wait=True), dict(paused_intent=True),
                       dict(seek_latch=True), dict(observed=93.99), dict(observed=101.)):
            with self.subTest(change=change):
                self.assertEqual(self.lead(heartbeat(), heartbeat(**change)), 0.)

    def test_no_credit_for_incomplete_or_invalid_telemetry(self):
        for key in ('position', 'ready_through', 'observed'):
            for invalid in (None, '100', True, float('nan'), float('inf')):
                with self.subTest(key=key, invalid=invalid):
                    self.assertEqual(self.lead(heartbeat(**{key: invalid})), 0.)
            row = heartbeat()
            del row[key]
            self.assertEqual(self.lead(row), 0.)
        def unavailable(table):
            raise sqlite3.OperationalError('busy')
        self.assertEqual(playback_lead.seconds(SimpleNamespace(records=unavailable), 'job', 3, 100.), 0.)

    def test_claimed_snapshot_reads_current_heartbeats_and_honors_fence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real = Store(root / 'real')
            real.put_job('job', 'source', dict(revision=3, title='original'))
            real.request_chunk('job', 2, {})
            real.update_chunk('job', 2, 'working', claim_token=7)
            real.put_record('sessions', 'tv-1', heartbeat())
            snap = snapshot_store(real, root / 'private', Store,
                                  fence=ledger.fence_of('job', 2, 7, 3), check_fence=ledger.check_fence)
            claimed = _ClaimedStore(snap, 'job', 2, 7)
            self.assertEqual(playback_lead.seconds(claimed, 'job', 3, 100.), 48.)
            real.put_record('sessions', 'tv-1', heartbeat(position=40., observed=105.))
            real.update_job('job', title='updated')
            self.assertEqual(playback_lead.seconds(claimed, 'job', 3, 106.), 19.)
            self.assertEqual(claimed.job('job')['payload']['title'], 'original')
            self.assertEqual(claimed.records('sessions')[0]['payload']['position'], 11.)
            real.expire_record('sessions', 'tv-1')
            self.assertEqual(playback_lead.seconds(claimed, 'job', 3, 106.), 0.)
            real.update_chunk('job', 2, 'working', claim_token=8)
            with self.assertRaises(ledger.Superseded):
                playback_lead.seconds(claimed, 'job', 3, 106.)
