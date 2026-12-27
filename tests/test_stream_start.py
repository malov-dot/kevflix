"""Offline tests. Never open a network connection, start an encoder or load a model."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from relay import media, opening, producer_policy as policy, youtube_source as yt, youtube_stream as transport
from relay.tv import TVService, PROBE_SPEC
from relay.coordinator import Coordinator


class RangeSelection(unittest.TestCase):
    def test_stall_restarts_at_first_unsent_byte(self):
        upstream = Mock()
        def stall():
            yield b"ab"
            raise TimeoutError("stalled")
        upstream.range.side_effect = [stall(), iter([b"cd"])]
        proxy = transport.RangeProxy(upstream=lambda _:upstream, chunk=4)
        proxy.add("audio","fixture",length=4)
        handler=Mock(path="/%s/audio" % proxy.token,headers={"Range":"bytes=0-3"})
        proxy._serve(handler,True)
        self.assertEqual([c.args for c in upstream.range.call_args_list],[(0,3),(2,3)])
        self.assertEqual(proxy.bytes_served,4)
        self.assertFalse(proxy._active)

    def test_zero_frame_tv_rechecked_once(self):
        tv = TVService.__new__(TVService)
        tv.config = {"tv":{"video_codec":"auto"}}
        probe = {"av1_1080p60":"ok 1920x1080 adv 2.1s dec 0 drop 0"}
        tv._device_video = Mock(return_value={"probe_spec":PROBE_SPEC,"probe":probe})
        self.assertTrue(tv.video_probe_needed("tv"))
        self.assertFalse(policy.probe_passes_av1(probe,1080,False))
        probe["env_frames"]="presented-v1"
        self.assertFalse(tv.video_probe_needed("tv"))
        self.assertFalse(policy.probe_passes_av1(probe,1080,False))

    def resolve(self, folder, lang, protocol="https", **metadata):
        source = yt.YouTubeSource({"media_dir": folder, "stream_foreign": False})
        job = source._job = yt._Job("abcDEF12345")
        def track(video):
            return dict(protocol=protocol, url="https://test.googlevideo.com/media?clen=300000&sig=secret",
                        height=1080 if video else None, vcodec="avc1" if video else "none",
                        acodec="none" if video else "mp4a", language=lang)
        info = dict(duration=5198, requested_formats=[track(True), track(False)], **metadata)
        child = Mock(returncode=0)
        child.communicate.return_value = (json.dumps(info), "")
        with patch.object(source, "_spawn", return_value=child) as spawn, patch.object(source, "_download") as download:
            source._run(job)
            download.assert_not_called()
            spawn.assert_called_once()
            self.assertIn("--skip-download", spawn.call_args.args[1])
        self.assertFalse(list(Path(folder).iterdir()))
        self.assertNotIn("secret", json.dumps(job.view()))
        return source, job

    def test_open_is_bounded_and_age_verification_is_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            source = yt.YouTubeSource({"media_dir":folder})
            child = Mock(returncode=1)
            child.communicate.return_value = ("", "Sign in to confirm your age")
            job = source._job = yt._Job("abcDEF12345")
            with patch.object(source, "_spawn", return_value=child):
                source._run(job)
            child.communicate.assert_called_once_with(timeout=15)
            self.assertIn("age verification", job.error)

    def test_missing_russian_tag_requires_agreement_and_never_overrides_track(self):
        with tempfile.TemporaryDirectory() as folder:
            for track, orig, expect in [("", "ru", "ru"), ("en", "ru", "en"), ("", "de", "")]:
                _, job = self.resolve(folder, track, language="ru", automatic_captions={orig+"-orig":[]})
                audio = next(t for t in job.view()["formats"] if t["kind"] == "audio")
                self.assertEqual(audio["language"], expect)

    def test_no_whole_file_for_any_language(self):
        with tempfile.TemporaryDirectory() as folder:
            for lang in ("ru", "", "en"):
                source, job = self.resolve(folder, lang)
                self.assertEqual(job.state, "range")
                self.assertTrue(job.view()["dub_default"])
                self.assertEqual(len(source.range_inputs(job.id)), 2)
                self.assertEqual(source.ensure(job.id)["state"], "range")

    def test_live_never_requests_a_dub(self):
        job = yt._Job("abcDEF12345")
        job.state = "live"
        job.meta = {"language": "ru"}
        self.assertFalse(job.view()["dub_default"])
        job.state = "checking"
        job.meta["live"] = True
        self.assertFalse(job.view()["dub_default"])

    def test_no_silent_download_on_unsupported_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            _, job = self.resolve(folder, "ru", "m3u8_native")
            self.assertEqual(job.state, "error")
            self.assertIn("No download", job.error)

    def test_rejected_addresses_renew_both_tracks_once_and_resume_at_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            source, job = self.resolve(folder, "ru")
            video, audio = map(transport.Upstream, source.range_inputs(job.id))
            def resolve_again(next_job, timeout):
                self.assertEqual(next_job.id, job.id)
                next_job.inputs = [dict(t, url=t["url"]+"2") for t in job.inputs]
            with patch.object(source, "_metadata", side_effect=resolve_again) as fetch:
                for status, track in ((403, video), (410, audio)):
                    track.conn = Mock()
                    track.conn.getresponse.return_value.status = status
                    new = Mock()
                    reply = new.getresponse.return_value
                    reply.status = 206
                    reply.getheader.return_value = "bytes 599-602/300000"
                    reply.read.return_value = b"abcd"
                    with patch.object(transport.http.client, "HTTPSConnection", return_value=new):
                        self.assertEqual(b"".join(track.range(599, 602)), b"abcd")
                    self.assertEqual(new.request.call_args.kwargs["headers"]["Range"], "bytes=599-602")
                    self.assertTrue(track.url.endswith("2"))
                fetch.assert_called_once()
                video.renewal.close()
                with self.assertRaises(OSError):
                    video.renewal.refresh("video", video.track)

    def test_refresh_cannot_splice_a_different_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            source, job = self.resolve(folder, "ru")
            renewal = source.range_inputs(job.id)[0]["renewal"]
            def changed(next_job, timeout):
                next_job.inputs = [dict(t, length=300001) for t in job.inputs]
            with patch.object(source, "_metadata", side_effect=changed) as resolve:
                for _ in range(2):
                    with self.assertRaises(OSError):
                        renewal.refresh("audio", job.inputs[1])
                resolve.assert_called_once()
                self.assertEqual(renewal.current["audio"]["length"], 300000)

    def test_short_audio_retries_with_fresh_track_and_never_uses_partial_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            source, job = self.resolve(folder, "ru")
            route = transport.RangeSession(folder, source.range_inputs(job.id), {"duration":5198}, Mock())
            try:
                for after in (2.0, 1.8):
                    owner = Mock()
                    with patch.object(route.renewal, "refresh") as refresh, \
                         patch.object(media, "_decoded_seconds", side_effect=[1.7, after]), \
                         patch.object(media, "wav_format", return_value={"channels":2}):
                        def extract():
                            media.extract_audio({"ffmpeg":"unused"}, owner, route.path, 1, 121, 2,
                                                "out.wav",channels=2,preserve_layout="stereo")
                        if after == 2:
                            extract()
                        else:
                            with self.assertRaisesRegex(ValueError,"Incomplete YouTube"):
                                extract()
                        refresh.assert_called_once()
                        self.assertEqual(owner.run.call_count,2)
            finally:
                route.close()

    def test_refuse_entire_body_or_wrong_offset_before_reading(self):
        for status, header in ((200, None), (206, "bytes 1-5/8"), (206, "bytes 0-7/8")):
            upstream = transport.Upstream({"url": "https://test.googlevideo.com/file"})
            upstream.conn = Mock()
            reply = upstream.conn.getresponse.return_value
            reply.status = status
            reply.getheader.return_value = header
            with self.assertRaises(OSError):
                list(upstream.range(0, 4))
            reply.read.assert_not_called()
            reply.close.assert_called_once()

    def test_back_interrupts_open_ended_range_request(self):
        reads = []
        proxy = transport.RangeProxy(chunk=4)
        upstream = transport.Upstream({"url": "https://test.googlevideo.com/file", "length": 1000})
        upstream.conn = Mock()
        response = upstream.conn.getresponse.return_value
        response.status = 206
        response.getheader.return_value = "bytes 0-3/1000"
        response.read.return_value = b"1234"
        proxy._upstream = lambda source: upstream
        proxy.add("audio", upstream.url, length=1000)
        handler = Mock(path="/%s/audio" % proxy.token, headers={"Range": "bytes=0-"})
        handler.wfile.write.side_effect = lambda piece: (reads.append(piece), proxy.stop())
        proxy._serve(handler, True)
        self.assertEqual(reads, [b"1234"])
        self.assertTrue(upstream.cancelled.is_set())
        self.assertFalse(proxy._active)
        with self.assertRaises(OSError):
            list(upstream.range(4, 7))

    def test_stale_back_ignores_new_video(self):
        tv = TVService.__new__(TVService)
        tv.lock, tv.stop = threading.RLock(), Mock()
        source = tv._yt_source = yt.YouTubeSource({"media_dir": "."})
        job = source._job = yt._Job("abcDEF12345")
        tv.sessions = {"A": dict(yt_pending=True, youtube={"id": "abcDEF12345"})}
        self.assertFalse(tv.youtube_cancel("oldABC12345"))
        tv.stop.assert_not_called()
        self.assertFalse(job.cancelled)
        self.assertTrue(tv.youtube_cancel("abcDEF12345"))
        self.assertTrue(job.cancelled)
        tv.stop.assert_called_once_with("A")

    def test_back_during_dub_setup_retires_orphan(self):
        tv = TVService.__new__(TVService)
        tv.lock, tv._enqueueing, tv.config = threading.RLock(), 0, {"segment_seconds": 30}
        value = dict(yt_range=True, yt_stream=True, source="x", audio_index=1, position=0,
                     title="fixture", job_id=None, duration=100, segment_seconds=4)
        tv.sessions, tv.session = {"A": value}, Mock(return_value=value)
        tv.jobs, tv._job_attached, tv.cancel_unshared_job = Mock(RESUME_CANCELLED_VERSION=1), Mock(), Mock()
        def enqueue(*args, **kwargs):
            tv.sessions.pop("A")
            return {"id": "orphan"}
        tv.jobs.enqueue.side_effect = enqueue
        with self.assertRaisesRegex(ValueError, "stopped"):
            tv.control("A", "device", "dub", enabled=True)
        tv.cancel_unshared_job.assert_called_once_with("orphan", linger=False)
        tv.jobs.request.assert_not_called()
        self.assertEqual(tv._enqueueing, 0)

    def test_coordinator_cannot_extend_ranges_or_background_a_video(self):
        coordinator = Coordinator.__new__(Coordinator)
        coordinator.store, coordinator.wake, coordinator._background = Mock(), Mock(), set()
        coordinator.config = {"lookahead_segments": 10}
        payload = dict(source="session.kvstream", duration=5198, segment_seconds=30,
                       chunks_total=174, mode="ondemand")
        coordinator.store.job.return_value = dict(payload=payload, state="queued")
        coordinator.request("job", 10)
        self.assertFalse(coordinator.background("job"))
        with self.assertRaisesRegex(ValueError, "during playback"):
            coordinator.request_all("job")
        coordinator.store.request_chunk.assert_called_once_with("job", 10, {"start": 300, "end": 330}, 0)
        payload["source"] = "movie.mkv"
        coordinator.request("job", 11)
        self.assertEqual(coordinator.store.request_chunk.call_count, 12)

    def test_audio_window_is_seeked_and_closed(self):
        proxy, owner = Mock(), Mock()
        proxy.url_for.side_effect = lambda name: "fixture-" + name
        with tempfile.TemporaryDirectory() as folder:
            source, job = self.resolve(folder, "ru")
            stream = transport.RangeSession(folder, source.range_inputs(job.id), {"duration": 5198}, proxy)
            path = stream.path
            try:
                self.assertEqual(media.probe({}, owner, path)["duration"], 5198)
                owner.run.assert_not_called()
                self.assertEqual(path.stat().st_size, 32)
                media.extract_audio({"ffmpeg": "unused"}, owner, path, 1, 240, 30, "out.wav")
                cmd = owner.run.call_args.args[0]
                for key, value in (("-i", "fixture-audio"), ("-map", "0:0"), ("-ss", "240.000000"), ("-t", "30.000000")):
                    self.assertEqual(cmd[cmd.index(key)+1], value)
            finally:
                stream.close()
            proxy.stop.assert_called_once()
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                media.probe({}, owner, path)


class HeldYouTubeDub(unittest.TestCase):
    def test_first_speech_waits_even_when_offline_and_quiet_intro_can_start(self):
        class Config(dict):
            cache = Path.cwd()
        service = TVService.__new__(TVService)
        service.config = Config(lookahead_segments=2, tv={"min_free_disk_gib": 0})
        service.lock = threading.RLock()
        service.jobs = Mock()
        service.store = Mock()
        service.store.job.return_value = {"state": "waiting_resources"}
        service.store.chunk.return_value = {"payload": {"resource_wait":
            "lease_keystone_unreachable: Keystone unavailable on loopback"}}
        service._check_opening = Mock()
        service._start_encode = Mock(return_value=True)
        service._ensure_premeasure = Mock()
        service._encode_total = Mock(return_value=0)
        value = dict(job_id="j", yt_range=True, dub=True, duration=150, segment_seconds=30,
                     generation=1, start_index=0, position=0, segments={}, state="buffering")
        with patch.object(policy, "produce"), patch.object(policy, "required_seconds", return_value=(60, 0)), \
                patch.object(policy, "chunk_states", return_value=({0:"waiting_resources"}, None)), \
                patch("relay.tv.shutil.disk_usage", return_value=SimpleNamespace(free=100*2**30)):
            service._ahead_tick("s", value)
            service._start_encode.assert_not_called()
            self.assertEqual(value["dub_blocked"]["code"], "lease_keystone_unreachable")
            service._ahead_state(value)["quiet_windows"] = 1
            service._ahead_tick("s", value)
            self.assertTrue(service._start_encode.call_args.kwargs["original"])
            value["segments"][0] = "quiet"
            service._ahead_tick("s", value)
            self.assertEqual(service._start_encode.call_count, 1)

    def test_retry_touches_only_the_current_held_job(self):
        from relay.store import Store
        with tempfile.TemporaryDirectory() as folder:
            service = TVService.__new__(TVService)
            service.store = Store(folder)
            service.session = Mock(return_value=dict(yt_range=True, dub=True, job_id="j"))
            with patch("relay.store.time.time", return_value=1):
                for job in ("j", "other"):
                    service.store.put_job(job, job, {})
                    service.store.request_chunk(job, 0, {})
                    service.store.update_chunk(job, 0, "waiting_resources")
                    service.store.update_job(job, "waiting_resources")
            self.assertTrue(service.control("s", "tv", "retry_dub")["retried"])
            self.assertFalse(service.control("s", "tv", "retry_dub")["retried"])
            self.assertEqual(service.store.job("j")["state"], "queued")
            self.assertEqual(service.store.chunk("j", 0)["state"], "pending")
            self.assertEqual(service.store.job("other")["state"], "waiting_resources")
            service.session.return_value["dub"] = False
            with self.assertRaises(ValueError):
                service.control("s", "tv", "retry_dub")


class Opening(unittest.TestCase):
    def setUp(self):
        self.session = dict(segment_seconds=30, duration=5198, position=0, job_id="a", dub=True,
                            generation=3, epoch=1, start_index=0, segments={}, state="buffering")

    def test_gate_requires_a_real_segment_and_respects_seek(self):
        s = self.session
        store = SimpleNamespace(chunks=lambda job: [])
        s["_mux_ahead"] = {"generation": 3, "quiet_windows": 1}
        status = lambda: policy.status_fields(s, store, {"actor_beta_start_seconds": 60}, 100)
        self.assertFalse(status()["startable"])
        s["segments"][1] = "not contiguous"
        self.assertFalse(status()["startable"])
        s["segments"] = {0: "ready"}
        self.assertTrue(status()["startable"])
        s["generation"] += 1
        self.assertFalse(status()["startable"])
        s["yt_range"] = True
        self.assertTrue(status()["startable"])
        s.update(position=121, seek_latch={"epoch": 1, "target_ready_at_seek": False})
        self.assertEqual(policy.required_seconds(s, {})[1], "seek_unready_target")

    def test_held_position_cannot_run_to_eof(self):
        s = self.session
        s["yt_range"] = True
        seen = []
        store = SimpleNamespace(chunks=lambda job: [{"idx": n, "state": "ready"} for n in seen])
        jobs = SimpleNamespace(request=lambda job, n, priority: seen.append(n))
        for now in (100, 120, 140):
            policy.produce(s, store, jobs, {}, now)
        self.assertEqual(seen, [0, 1, 2])
        s["position"] = 300
        policy.produce(s, store, jobs, {}, 160)
        self.assertEqual(seen[3:], [10, 11, 12])

    def test_sparse_or_uncertain_speech_never_qualifies(self):
        import numpy as np
        s = self.session
        s.update(audio_index=1, source="fixture", streams=[{"index": 1, "channels": 6}])
        owner = Mock()
        owner.run.return_value = bytes(31 * 16000 * 6 * 4)
        vad = Mock()
        fake = SimpleNamespace(get_vad_model=lambda: vad)
        with patch.dict(sys.modules, {"faster_whisper.vad": fake}):
            def check():
                return opening.quiet_window({"ffmpeg": "unused"}, owner, s, 0)
            vad.return_value = np.array([.01, .02])
            self.assertFalse(check())  # incomplete score sequence
            quiet = np.full((31 * 16000 + 511) // 512, .02)
            vad.return_value = quiet
            self.assertTrue(check())
            for score in (.1997, .06, float("nan")):
                hit = quiet.copy()
                hit[-1] = score
                vad.side_effect = [quiet] * 5 + [hit]
                self.assertFalse(check())
            owner.run.return_value = bytes(16000 * 6 * 4)
            self.assertFalse(check())
