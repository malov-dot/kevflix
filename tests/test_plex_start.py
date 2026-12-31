"""Plex publishes short HLS pieces without changing the actor job's sample clock."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay import buffer_policy, producer_policy as policy, segment_join
from relay.tv import TVService, _PlexLoudnessOwner
from relay.process import Cancelled


class PlexStart(unittest.TestCase):
    def setUp(self):
        self.s = dict(segment_seconds=5, plex_window_seconds=30, duration=5976.832,
                      position=0, start_index=0, state="buffering", job_id="a",
                      segments={}, epoch=3, generation=3, dub=True)
        self.cfg = {"actor_beta_start_seconds": 60, "actor_beta_seek_lead_seconds": 60}
        self.ready = [{"idx": 0, "state":"ready", "payload":{}, "updated":1}]
        self.store = SimpleNamespace(chunks=lambda job: self.ready)

    def status(self):
        return policy.status_fields(self.s, self.store, self.cfg, 10)

    def test_gate_uses_playable_media_and_audio_uses_full_window(self):
        self.s["segments"] = {0:"start",2:"after-gap"}
        self.assertFalse(self.status()["startable"])
        self.s["segments"][1] = "middle"
        with patch.object(policy, "computed_need", return_value=3000):
            result = self.status()
        self.assertTrue(result["startable"])
        self.assertEqual(result["buffer_required_seconds"],10)
        self.assertEqual(result["start_threshold_seconds"],10)
        self.assertEqual(result["producer_progress"]["contiguous_ready_through_seconds"],30)
        self.assertEqual(result["producer_progress"]["total_chunks"],200)
        self.assertEqual(result["contiguous_lead_seconds"],15)

    def test_checked_credit_requires_contiguous_playable_pieces_and_fast_mux(self):
        self.s.update(yt_range=True, _mux_ahead={"generation":3, "quiet_windows":14},
                      _mux_log=[(2,3,5,0), (3,4,5,1)], job_attached_at=5)
        self.ready.clear()
        self.s["segments"] = {0:"start", 2:"gap"}
        self.assertFalse(self.status()["startable"])
        self.s["segments"][1] = "middle"
        self.assertTrue(self.status()["startable"])
        self.s["_mux_ahead"]["quiet_windows"] = 1
        self.assertFalse(self.status()["startable"])
        self.s["_mux_ahead"]["quiet_windows"] = 14
        self.s["_mux_ahead"]["generation"] = 2
        self.assertFalse(self.status()["startable"])
        self.s["_mux_ahead"]["generation"] = 3
        self.s["_mux_log"] = [(2,10,5,0), (10,18,5,1)]
        self.assertFalse(self.status()["startable"])

    def test_continuous_audio_through_quiet_intro_does_not_expand_video(self):
        self.s.update(yt_range=True, epoch=1, duration=612)
        self.cfg["actor_beta_producer_queue"] = 2
        jobs = SimpleNamespace(request=lambda job, idx, priority:
                               self.ready.append(dict(idx=idx, state="pending", priority=priority)))
        for i in range(1,21,2):
            self.assertEqual(policy.produce(self.s,self.store,jobs,self.cfg,100+i*5), [i, i+1])
            self.assertEqual(policy.produce(self.s,self.store,jobs,self.cfg,103+i*5), [])
            for row in self.ready:
                row.update(state="ready", payload={"mode":"no-dialogue" if row["idx"] < 10 else "dub"})
        self.assertEqual(policy.produce(self.s,self.store,jobs,self.cfg,230), [])
        self.assertEqual(policy.mux_production_limit(self.s,100), 18)
        for change in (dict(position=1), dict(start_index=1), dict(seek_latch=True),
                       dict(paused_intent=True), dict(yt_muxed_input=True)):
            self.assertEqual(policy.audio_production_limit(dict(self.s, **change), 100), 3)

    def test_youtube_can_bank_audio_only_while_playing_this_epoch(self):
        s = self.s
        s.update(yt_range=True, position=35, segments={7:"playing"}, state="playing")
        self.assertEqual(policy.audio_production_limit(s, 100), 4)
        buffer_policy.note_heartbeat(s, 35, "playing", 100)
        self.assertEqual(policy.audio_production_limit(s, 100), 100)
        self.assertEqual(policy.audio_production_limit(dict(s, yt_muxed_input=True), 100), 4)
        self.assertEqual(policy.audio_production_limit(s, 6), 6)
        self.assertEqual(policy.mux_production_limit(s, 100), 24)
        self.assertEqual(policy.audio_production_limit(dict(s, state="buffering"), 100), 100)
        for change in (dict(paused_intent=True), dict(state="paused"),
                       dict(resource_wait=True), dict(_mux_ahead={"disk":"soft"}), dict(seek_latch=True),
                       dict(state="ended"), dict(epoch=4), dict(dub=False)):
            with self.subTest(change=change):
                self.assertEqual(policy.audio_production_limit(dict(s, **change), 100), 4)
        self.assertEqual(policy.audio_production_limit(dict(s, yt_range=False), 100), 100)
        self.assertEqual(policy.audio_production_limit(dict(s, plex_window_seconds=60), 100), 100)

    def test_youtube_requests_stay_bounded_and_nearest_first(self):
        self.s.update(yt_range=True, position=12, state="playing", beta_started=True, beta_epoch=3)
        self.cfg["actor_beta_producer_queue"] = 2
        def request(job, idx, priority):
            self.ready.append(dict(idx=idx, state="pending", priority=priority))
        jobs = SimpleNamespace(request=request)
        def tick(now):
            return policy.produce(self.s, self.store, jobs, self.cfg, now, lookahead=2)
        self.assertEqual(tick(100), [1, 2])
        self.assertEqual(tick(102), [])
        for i in (3, 5):
            for row in self.ready:
                row["state"] = "ready"
            self.assertEqual(tick(100 + 2*i), [i, i+1])
        for row in self.ready:
            row["state"] = "ready"
        self.assertEqual(tick(120), [7,8])
        for row in self.ready:
            row["state"] = "ready"
        self.s.update(position=45, paused_intent=True)
        self.assertEqual(tick(130), [])
        self.s["paused_intent"] = False
        self.assertEqual(tick(140), [9,10])
        priorities = [r["priority"] for r in self.ready[1:]]
        self.assertEqual(priorities, sorted(priorities))

    def test_resume_does_not_need_a_minute(self):
        self.s.update(position=41.5, start_index=8)
        jobs=Mock()
        policy.on_seek(self.s,self.store,jobs,self.cfg,10)
        self.assertEqual(self.s["seek_latch"]["index"],1)
        self.assertEqual(jobs.request.call_args.args[1],1)
        self.assertEqual(self.status()["buffer_required_seconds"],8.5)
        self.ready.append({"idx":1,"state":"ready","payload":{},"updated":2})
        self.s["segments"]={8:"one",9:"two"}
        self.assertTrue(self.status()["startable"])
        policy.on_seek(self.s,self.store,jobs,self.cfg,11)
        self.assertTrue(self.s["seek_latch"]["target_ready_at_seek"])
        self.assertEqual(self.status()["buffer_required_seconds"],1)

    def test_requests_use_audio_clock_and_boundary_uses_both(self):
        self.s.update(position=35,start_index=7)
        jobs=Mock()
        policy.produce(self.s,self.store,jobs,self.cfg,100)
        self.assertEqual(jobs.request.call_args_list[0].args[1],1)
        service=TVService.__new__(TVService)
        service.store=self.store
        self.ready.append({"idx":1,"state":"ready"})
        self.assertEqual(service.dub_boundary(self.s),60)
        self.s["segments"][12]="quiet"
        self.assertEqual(service.dub_boundary(self.s),65)

    def test_original_short_tail_and_unrelated_sessions(self):
        self.s.update(dub=False, job_id=None, compatibility=True, duration=7.3,segments={0:"a",1:"b"})
        self.assertTrue(self.status()["startable"])
        self.assertEqual(self.status()["buffer_required_seconds"],7.3)
        self.s.update(duration=600,segment_seconds=30)
        del self.s["plex_window_seconds"]
        self.assertEqual(self.status()["buffer_required_seconds"],60)

    def test_plex_loudness_yields_to_playback_and_stop(self):
        ahead = {"launched": 0}
        owner = _PlexLoudnessOwner(ahead)
        self.assertEqual(TVService._gain_span(self.s), 120)
        owner.check()
        ahead["launched"] = 1
        with self.assertRaises(TimeoutError):
            owner.check()
        owner.cancel()
        with self.assertRaises(Cancelled):
            owner.check()

    def test_no_seek_into_later_windows_during_opening_check(self):
        self.assertEqual(policy.audio_window(self.s, 5), 0)
        self.assertEqual(policy.audio_window(self.s, 6), 1)
        self.assertEqual(policy.audio_window(self.s, 1195),199)
        self.s.update(position=5975,start_index=1195,segments={1195:"tail"})
        self.assertTrue(self.status()["startable"])
        self.assertAlmostEqual(self.status()["buffer_required_seconds"],1.832)

    def test_five_second_pre_roll_never_reads_the_rest_of_a_long_file(self):
        for piece in (1,5,6,7):
            plan=segment_join.audio_join_plan(piece,20,5,100)
            offset=(piece%6)*5*48000
            end=offset or 30*48000
            branch=dict(kind="file",path="chunk.wav")
            _,graph=segment_join.audio_graph(plan,dict(branch,offset_samples=end),
                                             dict(branch,offset_samples=offset),
                                             start=5*piece,first_input=1,layout="5.1")
            self.assertIn(f"start_sample={end-plan['tail']}:end_sample={end}",graph)
            self.assertIn(f"start_sample={offset}:end_sample={offset+plan['keep']}",graph)
