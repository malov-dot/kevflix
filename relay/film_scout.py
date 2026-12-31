"""Film scout (F15, 2026-11-11): feeds the film's dialogue channel to a second Diart stream ahead of playback and keeps the
film-speaker map (relay/film_speakers.py) current.

One FilmScout per film. It owns no model and no process: every outside step is a callable given to it, so it runs the same
way in the app (ffmpeg + the analysis worker's Diart sidecar) and in a unit test (fakes).

    read_block(start, seconds) -> mono float32 samples at 16 kHz (a sequence; shorter at the film's end; empty = end of film)
    feed(samples, start)       -> {'rows': [{'start','end','speaker'}], 'from': seconds, 'committed_until': seconds,
                                    'created': bool}  (DiartStream.feed_ahead: the sidecar's fresh answer from 'from' on,
                                   scout labels 'Dnnn'; 'created' = the sidecar had to start the stream for this block)
    centers()                  -> {label: [float, ...]}  (DiartStream.centers: the clusterer's centre per label)
    pitch(samples)             -> median pitch in Hz of voiced speech, or None

Pacing (the card is shared and the dub comes first): one block per tick(); tick() does nothing while ``busy()`` says a window
of the dub is waiting, and after a block that took t seconds the scout rests t * (1 - DUTY) / DUTY seconds. Any failure of a
callable ends the scout quietly (``stopped`` names the reason): the map then simply stops growing and later windows behave
as they did before the map existed.

A streamed film (a YouTube .kvstream marker, relay.youtube_stream.RangeSession) is read through its registered audio-only
input and only a little ahead of the windows the dub has reached (``limit``). A block that did not arrive whole is never
fed: the same block is asked for again later, so the scout's timeline stays free of holes.
"""
from __future__ import annotations

import time

from . import film_speakers

RATE = 16000
BLOCK_SECONDS = 30.0          # audio fed per step
REBUILD_EVERY_BLOCKS = 10     # the map is rebuilt every 5 minutes of film (and at the end)
DUTY = .5                     # share of wall time the scout may keep the sidecar busy
MIN_PITCH_SECONDS = .6        # a turn at least this long, with nobody else speaking, gives one pitch sample
PITCH_SAMPLES_PER_LABEL = 200
KEEP_SECONDS = 90.0           # audio kept for pitch (turns are measured once they are final, a few seconds after they are fed)
# Streamed films only:
RANGE_LEAD_SECONDS = 60.0     # audio read at most this far past the windows the dub has reached
RANGE_BRIDGE_SECONDS = 120.0  # a hole between reached windows up to this long is read through; a longer one is a seek
RANGE_REBUILD_EVERY = 1       # with so small a lead the map is only ahead of the dub when every block is published
RANGE_READ_TIMEOUT = 30.0     # seconds one block may take to arrive
RANGE_SHORT_SECONDS = .08     # a block shorter than asked by more than this is incomplete (media.extract_audio's tolerance)
RANGE_TAIL_SECONDS = .5       # ... except at the film's end: the listed duration can outlast the audio by this much
RANGE_RETRIES = 8             # attempts in a row that may fail before the scout ends (about 5 minutes)
REACHED_STATES = ('working', 'ready', 'approved')        # windows whose audio the dub itself reads or has read
FINISHED_STATES = ('ready', 'approved')


class BlockUnavailable(Exception):
    """Nothing of this block reached the scout stream: the same block may be tried again."""


def merge_turns(history, rows, cut, gap=.05):
    """``history`` ([(start, end, label)]) with everything at or after ``cut`` replaced by ``rows``; same-label neighbours joined."""
    kept = [(a, min(b, cut), label) for a, b, label in history if a < cut - 1e-9]
    fresh = [(float(r['start']), float(r['end']), str(r['speaker'])) for r in rows]
    merged = []
    for a, b, label in sorted(kept + fresh, key=lambda row: (row[2], row[0], row[1])):
        if merged and merged[-1][2] == label and a - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b), label)
        elif b > a:
            merged.append((a, b, label))
    return sorted(merged)


def default_pitch(samples):
    """Median pitch of one stretch of speech with the app's own estimator (relay.audio_evidence, numpy, CPU)."""
    from . import audio_evidence
    try:
        import numpy as np
        return audio_evidence.cue_features(np.asarray(samples, dtype=np.float32), RATE).get('f0_median_hz')
    except Exception:  # noqa: BLE001 - a pitch that cannot be measured is simply unknown
        return None


class FilmScout:
    def __init__(self, artifact_path, duration, *, read_block, feed, centers, pitch=default_pitch, busy=lambda: False,
                 clock=time.monotonic, start=0.0, block_seconds=BLOCK_SECONDS, rebuild_every=REBUILD_EVERY_BLOCKS, duty=DUTY,
                 thresholds=None, limit=None):
        self.path, self.duration = artifact_path, float(duration)
        self.limit = limit                    # streamed film: limit(position) -> film seconds that may be read now
        self.waiting = None                   # a block that was read but not fed yet (streamed film only)
        self.failures = 0                     # attempts in a row that fed nothing (streamed film only)
        self.read_block, self.feed, self.centers, self.pitch, self.busy, self.clock = read_block, feed, centers, pitch, busy, clock
        self.block_seconds, self.rebuild_every, self.duty = float(block_seconds), int(rebuild_every), float(duty)
        self.thresholds = dict(thresholds or {})
        self.position = float(start)          # film seconds fed so far
        self.committed = float(start)         # film seconds whose turns are final
        self.turns = []                       # [(start, end, label)] of the whole scout stream
        self.pitches = {}                     # label -> [Hz]
        self.measured_until = float(start)
        self.audio, self.audio_start = [], float(start)
        self.blocks = 0
        self.rest_until = 0.0
        self.stopped = None                   # None while running; 'done' or the reason it ended
        self.artifact = None                  # a scout always starts a new Diart stream: older labels mean nothing to it

    # ---- one step
    def tick(self):
        """Feed at most one block. True when a block was fed. Never raises."""
        if self.stopped or self.busy() or self.clock() < self.rest_until:
            return False
        if self.position >= self.duration - 1e-3:
            return self._finish('done')
        seconds = min(self.block_seconds, self.duration - self.position)
        if self.limit is not None and self.waiting is None and not self._may_read(seconds):
            self.rest_until = self.clock() + 1.0
            return False
        began = self.clock()
        try:
            samples, self.waiting = self.waiting, None
            if samples is None:
                samples = self.read_block(self.position, seconds)
            if samples is None or len(samples) == 0:
                return self._finish('done')
            if self.limit is not None and self.busy():
                self.waiting = samples        # a window came up while the block was arriving: it goes first
                return False
            reply = self._feed(samples)
            self.failures = 0
            if reply.get('created') and self.blocks:
                # the sidecar was restarted: its labels start again at D000 and no longer mean what the map says
                self.stopped = 'stream_restarted'
                return False
            self.turns = merge_turns(self.turns, reply['rows'], float(reply['from']))
            self.committed = max(self.committed, float(reply['committed_until']))
            self._remember(samples)
            self.position += len(samples) / RATE
            self._measure_pitch()
            self.blocks += 1
            if self.blocks % self.rebuild_every == 0:
                self.rebuild()
        except BlockUnavailable:
            self.failures += 1
            if self.failures > RANGE_RETRIES:
                self.stopped = 'failed:BlockUnavailable'
            self.rest_until = self.clock() + min(60.0, 5.0 * 2 ** (self.failures - 1))
            return False
        except Exception as error:  # noqa: BLE001 - the scout is an extra: it ends, the dub goes on as before
            self.stopped = 'failed:%s' % type(error).__name__
            return False
        spent = self.clock() - began
        self.rest_until = self.clock() + spent * (1.0 - self.duty) / max(self.duty, 1e-3)
        return True

    def _may_read(self, seconds):
        """Whole blocks only: False until the dub has come far enough for this one."""
        try:
            return self.position + seconds <= float(self.limit(self.position)) + 1e-6
        except Exception:  # noqa: BLE001 - progress that cannot be read now is asked again at the next step
            return False

    def _feed(self, samples):
        """feed(). A streamed film's FIRST block may be fed again: the sidecar can still be loading, and no label exists yet
        that a new stream could contradict. So may a block that feed() refused itself (BlockUnavailable). Any other later
        failure leaves the stream's state unknown and ends the scout."""
        try:
            return self.feed(samples, self.position)
        except Exception as error:
            if self.limit is None or (self.blocks and not isinstance(error, BlockUnavailable)):
                raise
            self.waiting = samples
            raise BlockUnavailable('not_fed') from None

    def _finish(self, reason):
        try:
            self.committed = max(self.committed, self.position)      # nothing more will come: the tail is final
            self._measure_pitch()
            self.rebuild()
            self.stopped = reason
        except Exception as error:  # noqa: BLE001
            self.stopped = 'failed:%s' % type(error).__name__
        return False

    # ---- pitch of final, non-overlapped turns
    def _remember(self, samples):
        self.audio.extend(samples)
        extra = len(self.audio) - int(KEEP_SECONDS * RATE)
        if extra > 0:
            del self.audio[:extra]
            self.audio_start += extra / RATE

    def _measure_pitch(self):
        final = [row for row in self.turns if self.measured_until <= row[1] <= self.committed]
        for a, b, label in final:
            if b - a < MIN_PITCH_SECONDS or a < self.audio_start:
                continue
            if any(other != label and c < b and d > a for c, d, other in self.turns):
                continue                                              # somebody else speaks during it
            bucket = self.pitches.setdefault(label, [])
            if len(bucket) >= PITCH_SAMPLES_PER_LABEL:
                continue
            i, j = int((a - self.audio_start) * RATE), int((b - self.audio_start) * RATE)
            value = self.pitch(self.audio[i:j])
            if value:
                bucket.append(float(value))
        self.measured_until = max(self.measured_until, self.committed)

    # ---- the map
    def prints(self):
        """{label: {'centre', 'seconds', 'pitch_hz', 'first'}} of every label that has a centre."""
        centres = self.centers() or {}
        out = {}
        for a, b, label in self.turns:
            if label not in centres:
                continue
            entry = out.setdefault(label, {'centre': list(centres[label]), 'seconds': 0.0, 'pitch_hz': None, 'first': a})
            entry['seconds'] += b - a
            entry['first'] = min(entry['first'], a)
        for label, entry in out.items():
            values = sorted(self.pitches.get(label) or ())
            if len(values) >= 5:
                entry['pitch_hz'] = round(values[len(values) // 2], 1)
            entry['seconds'] = round(entry['seconds'], 2)
        return out

    def rebuild(self):
        """Consolidate what is known and write the artifact. Only final turns are published (covered_until = committed)."""
        final = [(a, min(b, self.committed), label) for a, b, label in self.turns if a < self.committed]
        self.artifact = film_speakers.build(self.prints(), final, self.committed, self.artifact, **self.thresholds)
        on_disk = film_speakers.load(self.path)
        if not on_disk or float(on_disk.get('covered_until') or 0.0) <= self.committed + 1e-6:
            film_speakers.save(self.path, self.artifact)              # a map that covers more of the film is never replaced by less
        return self.artifact


def _run_ffmpeg(ffmpeg, source, audio_index, centre, start, seconds, timeout):
    import os
    import subprocess
    command = [str(ffmpeg), '-nostdin', '-v', 'error', '-ss', '%.3f' % start, '-t', '%.3f' % seconds, '-i', str(source),
               '-map', '0:%d' % int(audio_index), '-vn', '-sn'] + (['-af', 'pan=mono|c0=FC'] if centre else ['-ac', '1']) + [
               '-ar', str(RATE), '-f', 'f32le', '-']
    flags = (0x00004000 | 0x08000000) if os.name == 'nt' else 0            # BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW
    return subprocess.run(command, capture_output=True, timeout=timeout, creationflags=flags)


def ffmpeg_block_reader(ffmpeg, source, audio_index, centre):
    """read_block for a local file: the dialogue channel (front centre when the track has one, else a mono downmix) of
    [start, start + seconds) as 16 kHz mono float32, decoded by ffmpeg on the CPU at below-normal priority."""
    def read(start, seconds):
        import numpy as np
        done = _run_ffmpeg(ffmpeg, source, audio_index, centre, start, seconds, 120)
        if done.returncode != 0:
            raise RuntimeError('ffmpeg: ' + done.stderr[-200:].decode('utf-8', 'replace'))
        return np.frombuffer(done.stdout, dtype='<f4')
    return read


def is_range_source(source):
    return str(source or '').lower().endswith('.kvstream')


def audio_only(session):
    """True when the RangeSession has a separate audio input. Its audio index is 1 for a muxed input (media.extract_audio),
    where reading sound would download the picture too."""
    return session.audio_index == 0


def range_block_reader(ffmpeg, source, centre, duration):
    """read_block for a streamed film: as ffmpeg_block_reader, from the audio-only input registered for this marker. The
    marker itself holds no media. A block that failed or is incomplete raises BlockUnavailable; a closed stream raises
    ValueError, which ends the scout. No error carries the input's address (ffmpeg's own messages do)."""
    def read(start, seconds):
        import subprocess
        import numpy as np
        from .youtube_stream import range_session
        last = start + seconds >= duration - 1e-3
        if last and seconds <= RANGE_TAIL_SECONDS:
            return np.zeros(0, dtype='<f4')
        session = range_session(source)
        if not audio_only(session):
            raise ValueError('The stream has no separate audio')
        try:
            done = _run_ffmpeg(ffmpeg, session.audio, session.audio_index, centre, start, seconds, RANGE_READ_TIMEOUT)
        except (OSError, subprocess.SubprocessError):
            raise BlockUnavailable('not_read') from None
        samples = np.frombuffer(done.stdout[:len(done.stdout) // 4 * 4], dtype='<f4')
        expected = int(round(seconds * RATE))
        missing = (expected - len(samples)) / RATE
        if done.returncode != 0 or missing > (RANGE_TAIL_SECONDS if last else RANGE_SHORT_SECONDS):
            raise BlockUnavailable('incomplete')
        return samples[:expected]
    return read


def dubbed_runs(windows, bridge=RANGE_BRIDGE_SECONDS):
    """The stretches of film the dub has reached: [{'start', 'end', 'updated', 'finished'}] in film order.

    windows: [(start, end, state, updated)]. Windows with at most ``bridge`` seconds between them are one stretch; a longer
    hole is a seek. The stretch with the latest 'updated' is where the viewer is now."""
    runs = []
    for start, end, state, updated in sorted(windows):
        if state not in REACHED_STATES:
            continue
        if not runs or start - runs[-1]['end'] > bridge:
            runs.append({'start': start, 'end': end, 'updated': updated, 'finished': False})
        run = runs[-1]
        run['end'], run['updated'] = max(run['end'], end), max(run['updated'], updated)
        run['finished'] = run['finished'] or state in FINISHED_STATES
    return runs


def has_centre(stream):
    """True when the audio stream (an ffprobe stream dict) has a front-centre channel."""
    layout = str((stream or {}).get('channel_layout') or '').lower()
    return any(layout.startswith(name) for name in ('3.0', '3.1', '4.0', '4.1', '5.0', '5.1', '6.0', '6.1', '7.0', '7.1'))


class ScoutHost:
    """One daemon thread that runs the scout of the film being dubbed.

    It never starts a model: a block is fed only while the analysis worker of the dub is already warm
    (``analysis.scout_client()`` returns a client) and ``busy()`` says no window of the dub is waiting. A film whose scout
    ended (done, failed, sidecar restarted) is not scouted again in this run of the app.

    A streamed film is scouted from the start of the stretch being dubbed, once a window of it is finished (the live Diart
    stream is then up). After a seek the scout moves along only while it has fed nothing: film ids of one Diart stream mean
    nothing to the next, so once a map exists the scout waits until the dub is back at its position."""

    def __init__(self, config, store, analysis, *, busy, terminal=('complete', 'error', 'cancelled', 'needs_review'), poll_seconds=.25):
        import threading
        self.config, self.store, self.analysis, self.busy, self.terminal, self.poll = config, store, analysis, busy, terminal, poll_seconds
        self._stop, self._thread = threading.Event(), None
        self._job_id = self._scout = self._client = None
        self._spans = {}                      # window index -> (start, end) of the current streamed film
        self.finished = {}                    # job id -> why its scout ended

    def start(self):
        import threading
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name='film-scout', daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.wait(self.poll):
            try:
                self.step()
            except Exception:  # noqa: BLE001 - the scout is an extra and never disturbs the dub
                pass

    def _beta(self):
        data = getattr(self.config, 'data', self.config)
        beta = data.get('actor_beta') if hasattr(data, 'get') else None
        return beta if isinstance(beta, dict) else None

    def _job(self):
        for job in self.store.jobs():                                  # newest first
            if job.get('state') not in self.terminal:
                return job
        return None

    def _map_path(self, job):
        from pathlib import Path
        return film_speakers.path_for(Path(self.config.cache) / str(job['id']))

    def _build(self, job, **streamed):
        payload = job.get('payload') or {}
        fingerprint = str(payload.get('source_fingerprint') or job['id'])
        duration = float(payload.get('duration') or 0.0)
        stream = next((s for s in ((payload.get('media') or {}).get('streams') or ())
                       if s.get('index') == payload.get('audio_index')), None)
        if streamed:
            read_block = range_block_reader(self.config['ffmpeg'], payload['source'], has_centre(stream), duration)
        else:
            read_block = ffmpeg_block_reader(self.config['ffmpeg'], payload['source'], payload['audio_index'], has_centre(stream))

        def feed(samples, start):
            if streamed:                               # the read can take a while: a worker that ended meanwhile is not revived
                self._client = self.analysis.scout_client()
                if self._client is None:
                    raise BlockUnavailable('no_worker')
            return self._client.scout_feed(samples, start, fingerprint)
        return FilmScout(
            self._map_path(job), duration, read_block=read_block, feed=feed,
            centers=lambda: self._client.scout_centers(fingerprint), busy=self.busy, **streamed)

    # ---- streamed films
    def _refusal(self, job):
        """Why a streamed film is not scouted at all, or None."""
        from .youtube_stream import range_session
        try:
            session = range_session(job['payload']['source'])
        except ValueError:
            return 'skipped:stream_ended'
        if not audio_only(session):
            return 'skipped:muxed_source'
        if film_speakers.load(self._map_path(job)):
            return 'skipped:earlier_map'               # its film ids may be in use and a new stream cannot continue them
        return None

    def _current_run(self, job_id):
        """The stretch of film being dubbed now (dubbed_runs), or None."""
        windows = []
        for row in self.store.chunk_rows(job_id):
            if row['state'] not in REACHED_STATES:
                continue
            if row['idx'] not in self._spans:          # a receipt is large and its span never changes: read it once
                payload = (self.store.chunk(job_id, row['idx']) or {}).get('payload') or {}
                try:
                    self._spans[row['idx']] = (float(payload['start']), float(payload['end']))
                except (KeyError, TypeError, ValueError):
                    continue
            windows.append((*self._spans[row['idx']], row['state'], row['updated']))
        return max(dubbed_runs(windows), key=lambda run: run['updated'], default=None)

    @staticmethod
    def _inside(run, position):
        return run is not None and run['start'] - 1e-3 <= position <= run['end'] + RANGE_LEAD_SECONDS + 1e-3

    def _limit(self, job_id, position):
        run = self._current_run(job_id)
        return run['end'] + RANGE_LEAD_SECONDS if self._inside(run, position) else position

    def _anchor(self, job):
        """Place a streamed film's scout that has fed nothing yet. True when it may take a step."""
        run = self._current_run(job['id'])
        if self._scout is not None and self._inside(run, self._scout.position):
            return True
        if run is None or not run['finished']:
            return False
        self._scout = self._build(job, start=run['start'], rebuild_every=RANGE_REBUILD_EVERY,
                                  limit=lambda position: self._limit(job['id'], position))
        return True

    def step(self):
        """One poll: pick the film, build its scout once, feed at most one block. True when a block was fed."""
        if not film_speakers.enabled(self._beta()):
            return False
        job = self._job()
        if job is None or job['id'] in self.finished:
            return False
        client = self.analysis.scout_client()
        if client is None:
            return False
        self._client = client
        streamed = is_range_source((job.get('payload') or {}).get('source'))
        if self._job_id != job['id']:
            refusal = self._refusal(job) if streamed else None
            if refusal:
                self.finished[job['id']] = refusal
                return False
            self._scout, self._spans = None if streamed else self._build(job), {}
            self._job_id = job['id']
        if streamed and (self._scout is None or not self._scout.blocks) and not self._anchor(job):
            return False
        fed = self._scout.tick()
        if self._scout.stopped:
            self.finished[job['id']] = self._scout.stopped
        return fed
