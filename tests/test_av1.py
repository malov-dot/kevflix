"""Set KEVFLIX_TEST_FFMPEG to run the optional, isolated NVIDIA round trip."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock

from relay import producer_policy as policy
from relay.config import DEFAULTS
from relay.media import fingerprint
from relay.process import ProcessOwner
from relay.tv import TVService


GOOD = 'ok 3840x2160 adv 2.5s dec 150 drop 1'


class Config(dict):
    pass


class CodecTests(unittest.TestCase):
    def test_resolution_and_depth(self):
        probe = {'av1_1080p60': 'ok 1920x1080 adv 2.0s dec 100 drop 0'}
        self.assertTrue(policy.probe_passes_av1(probe, 1080, False))
        self.assertFalse(policy.probe_passes_av1(probe, 2160, False))
        for bad in ('ok 1920x1080 adv ..s dec 1 drop 0', 'ok 1920x1080 adv 2.0s dec 0 drop 0'):
            self.assertFalse(policy.probe_passes_av1({'av1_1080p60': bad}, 1080, False))
        probe['av1_2160p60'] = GOOD
        self.assertTrue(policy.probe_passes_av1(probe, 2160, False))
        self.assertFalse(policy.probe_passes_av1(probe, 2160, True))
        probe['av1_10_2160p60'] = GOOD
        self.assertTrue(policy.probe_passes_av1(probe, 2160, True))
        probe['av1_2160p60'] = GOOD.replace('drop 1', 'drop 100')
        self.assertFalse(policy.probe_passes_av1(probe, 2160, False))

    def test_av1_and_alternatives(self):
        def pick(**kw):
            setting = kw.pop('setting', 'auto')
            options = dict(encoder='nvenc', hevc_nvenc_listed=True, device_ok=True,
                           av1_nvenc_listed=True, av1_ok=True)
            return policy.choose_codec(setting, **dict(options, **kw))[0]
        self.assertEqual(pick(), 'av1')
        self.assertEqual(pick(short_segments=True), 'av1')
        self.assertEqual(pick(av1_failed=True), 'hevc')
        self.assertEqual(pick(av1_nvenc_listed=False), 'hevc')
        self.assertEqual(pick(av1_ok=False, device_ok=False), 'h264')
        self.assertEqual(pick(setting='h264'), 'h264')
        self.assertEqual(pick(pinned='tv-playback'), 'h264')
        self.assertEqual(pick(encoder='software'), 'h264')

    @unittest.skipUnless(os.getenv('KEVFLIX_TEST_FFMPEG'), 'requires NVIDIA hardware')
    def test_nvenc_round_trip(self):
        ffmpeg = os.environ['KEVFLIX_TEST_FFMPEG']
        ffprobe = str(Path(ffmpeg).with_name('ffprobe.exe'))
        with tempfile.TemporaryDirectory() as root:
            cfg = Config(ffmpeg=ffmpeg, ffprobe=ffprobe, tv=dict(DEFAULTS['tv'], min_free_disk_gib=1),
                         stream_secret='fixture', public_url='http://localhost', youtube={})
            cfg.cache = Path(root)
            src = cfg.cache / 'test.mp4'
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=1280x720:r=24:d=4',
                            '-f', 'lavfi', '-i', 'sine=d=4', '-c:v', 'libx264', '-threads', '2',
                            '-preset', 'ultrafast', '-c:a', 'aac', str(src)], check=True, timeout=35)
            tv = TVService(cfg, None, None)
            tv._device_video = Mock(return_value={'probe': {'av1_2160p60': GOOD}})
            streams = [dict(codec_type='video', index=0, width=1280, height=720), dict(codec_type='audio', index=1)]
            v = dict(id='test', device_id='dev', generation=1, encoder='auto', encoder_threads=2,
                     quality=1080, position=0, duration=4, segment_seconds=2, streams=streams,
                     job_id=None, job_revision=None, audio_index=1, source=str(src), fingerprint=fingerprint(src),
                     upscale=False, hdr_mode='auto', surround='stereo', expires=int(time.time())+600,
                     segments={}, start_index=0, epoch=0, container='mp4')
            tv.sessions[v['id']] = v
            for index in range(2):
                v['segments'][index] = str(tv.render(v, index, ProcessOwner()))
            self.assertIn(b'av01.0.09M.08', tv.master_playlist(v))
            self.assertIn(b'#EXT-X-MAP', tv.playlist(v))
            joined = cfg.cache / 'roundtrip.mp4'
            joined.write_bytes(tv.init_segment(v).read_bytes() + b''.join(Path(x).read_bytes() for x in v['segments'].values()))
            info = json.loads(subprocess.check_output([ffprobe, '-v', 'error', '-show_streams', '-of', 'json', str(joined)]))
            self.assertEqual([s['codec_name'] for s in info['streams']], ['av1', 'aac'])
            self.assertEqual(info['streams'][0]['level'], 9)
            frames = subprocess.check_output([ffmpeg, '-v', 'error', '-xerror', '-i', str(joined), '-an',
                                              '-fps_mode', 'passthrough', '-f', 'framemd5', '-'], timeout=40)
            self.assertEqual(sum(row.startswith(b'0,') for row in frames.splitlines()), 96)
            self.assertTrue(all(check['ok'] for check in tv._picture_checked.values()))
            # Check the 4K/10-bit path independently of the SDR probe. Use a short, synthetic PQ source.
            pq = cfg.cache / 'pq.mp4'
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=1280x720:r=24:d=1',
                            '-f', 'lavfi', '-i', 'sine=d=1', '-c:v', 'libx265', '-pix_fmt', 'yuv420p10le',
                            '-preset', 'ultrafast', '-x265-params', 'pools=2:log-level=error',
                            '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc',
                            '-c:a', 'aac', str(pq)], check=True, timeout=35)
            hdr = dict(v, id='hdr', duration=1, quality=2160, source=str(pq), fingerprint=fingerprint(pq),
                       segments={}, upscale=True, streams=[dict(streams[0], color_transfer='smpte2084'), streams[1]])
            tv.sessions['hdr'] = hdr
            tv._device_video.return_value['probe']['av1_10_2160p60'] = GOOD
            segment = tv.render(hdr, 0, ProcessOwner())
            self.assertIn(b'av01.0.13M.10', tv.master_playlist(hdr))
            joined.write_bytes(tv.init_segment(hdr).read_bytes() + Path(segment).read_bytes())
            video = json.loads(subprocess.check_output([ffprobe, '-v', 'error', '-show_streams',
                                                        '-of', 'json', str(joined)]))['streams'][0]
            self.assertEqual((video['codec_name'], video['height'], video['pix_fmt'], video['color_transfer'],
                              video['level']), ('av1', 2160, 'yuv420p10le', 'smpte2084', 13))
            self.assertEqual(video['color_primaries'], 'bt2020')
            # Drive the real live HLS muxer with a local source, including decoder fallback.
            live = dict(v, id='live', live=True, live_window=[], segments={}, live_inputs=[{'url': str(src)}],
                        resource_wait=None, hdr_mode='sdr', duration=0, start_index=0)
            tv.sessions['live'] = live
            tv._start_live_process(live, 'auto')
            try:
                def finish():
                    producer = live['_live']
                    self.assertEqual(producer.proc.wait(timeout=40), 0, producer.reason())
                    tv._live_tick('live', live)
                    self.assertEqual(len(live['segments']), 2)
                finish()
                self.assertIn(b'av01.0.09M.08', tv.master_playlist(live))
                self.assertIn(b'#EXT-X-MAP', tv.playlist(live))
                joined.write_bytes(tv.init_segment(live).read_bytes() +
                                   b''.join(tv.segment(live, n, 'm4s').read_bytes() for n in live['segments']))
                subprocess.run([ffmpeg, '-v', 'error', '-xerror', '-i', str(joined), '-f', 'null', '-'],
                               check=True, timeout=40)
                tv._store_device_video = Mock()
                tv._note_diagnostic('dev', dict(session='live', stage='picture',
                                               picture=dict(codec='av1', dec=80, drop=30)))
                self.assertEqual(live['generation'], 2)
                self.assertFalse(live['live_window'])
                tv._live_tick('live', live)
                finish()
                self.assertNotIn(b'#EXT-X-MAP', tv.playlist(live))
                self.assertEqual(tv.segment(live, 0).suffix, '.ts')
                self.assertEqual(tv._encoder_choice['live']['codec'], 'h264')
            finally:
                live['_live'].stop()
