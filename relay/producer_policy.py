"""Producer horizon policy (pure) and the run-ahead playback policy. relay/store.py claim orders by c.priority,c.updated
(smaller = sooner) and request_chunk keeps min(priority) on conflict, so priorities can only
be lowered by re-request. buffer_segments (relay/tv.py) is the playback prefetch, NOT this horizon.

Run-ahead without limit (owner, 2026-10-19: "I don't want any buffering to happen during play"):
  * production : produce() requests chunks from the viewer position to EOF; producer_queue only bounds how many are
                 IN FLIGHT (concurrency), never how far ahead. relay/tv.py calls it from a scheduler tick that no mux
                 can block when tv.mux_ahead_unlimited is on.
  * mux        : plan_mux() lists the segments to encode now (playback segment first, then ascending, no distance cap).
  * start gate : gate_decision() / rho_estimate() / computed_need(): the movie does not start until it is safe not to
                 stall (a slow machine waits longer instead of stalling mid-film).
Everything below the "run-ahead" banner is pure stdlib so tests/playback can drive it with fake stores and clocks."""
import logging
import math
import re
import statistics

DEFAULTS = {"producer_queue": 4, "seek_lead_seconds": 60.0, "startup_seconds": 30.0}


# relay/store.py + coordinator.py actual chunk states.
READY = frozenset({"ready", "approved"})
INFLIGHT = frozenset({"pending", "queued", "working", "waiting_resources"})

def _cfg(cfg, key):
    try:
        return cfg[key]
    except (KeyError, TypeError):
        return DEFAULTS[key]


def audio_seconds(session):
    """The translator works on whole windows, even when HLS publishes smaller pieces."""
    return session.get("plex_window_seconds") or session["segment_seconds"]


def pieces_per_window(session):
    return int(audio_seconds(session) // session["segment_seconds"])


def audio_window(session, piece):
    return piece // pieces_per_window(session)


def _n(session):
    return int(math.ceil(session["duration"] / audio_seconds(session)))


def contiguous_ready_through(session, chunk_states, position):
    seg = audio_seconds(session)
    i = int(position // seg)
    while chunk_states.get(i) in READY:
        i += 1
    return min(session["duration"], i * seg)


def plan_requests(session, chunk_states, now, cfg=None):
    """Ordered [(index, priority)]: playback chunk upward first, continues toward EOF.
    Paused viewer does not stop production. Bounded by producer_queue in-flight."""
    q = int(_cfg(cfg, "producer_queue"))
    seg = audio_seconds(session)
    start = int(session["position"] // seg)
    inflight = sum(1 for v in chunk_states.values() if v in INFLIGHT)
    out = []
    for i in range(start, _n(session)):
        if len(out) + inflight >= q:
            break
        if chunk_states.get(i) in READY | INFLIGHT:
            continue
        out.append((i, i - start))
    return out


def seek(session, chunk_states, target, epoch, cfg=None, explicit_play=False):
    """Never clears cached audio; epoch only invalidates obsolete pending playback requests."""
    seg = audio_seconds(session)
    idx = int(target // seg)
    lead = float(_cfg(cfg, "seek_lead_seconds"))
    need = min(session["duration"], target + lead)
    through = contiguous_ready_through(session, chunk_states, target)
    ready = chunk_states.get(idx) in READY
    resume = through >= need - 1e-9 and explicit_play
    return {"epoch": epoch + 1, "target": target, "target_index": idx,
            "play_immediately": ready and explicit_play,
            "reprioritize": [] if ready else [(idx, 0)],
            "required_ready_through": need, "contiguous_ready_through": through,
            "resume_allowed": ready and explicit_play or resume,
            "clear_cache": False}


def startup_ready(session, chunk_states, cfg=None):
    need = min(session["duration"], session["position"] + float(_cfg(cfg, "startup_seconds")))
    return contiguous_ready_through(session, chunk_states, session["position"]) >= need - 1e-9


def tracking(session, chunk_states, completions, position):
    """completions: [(wall_start, wall_end, processed_seconds)] injected timestamps."""
    seg = audio_seconds(session)
    through = contiguous_ready_through(session, chunk_states, position)
    far = sum(1 for i, v in chunk_states.items() if v in READY and i * seg >= through)
    processed = sum(c[2] for c in completions)
    wall = (max(c[1] for c in completions) - min(c[0] for c in completions)) if completions else 0
    tput = processed / wall if wall > 0 else None
    remaining = session["duration"] - sum(min(seg, session["duration"] - i * seg)
                                          for i, v in chunk_states.items() if v in READY)
    return {"contiguous_ready_through": through, "far_ahead_complete": far,
            "processed_seconds": processed, "throughput": tput,
            "eta_eof_seconds": (remaining / tput) if tput else None,
            "realtime": bool(tput is not None and tput >= 1.0)}


# ---- runtime wiring used by relay/tv.py (producer_edits.py), actor_beta only ------------------------
# Priorities: smaller = sooner (store.claim ORDER BY priority,updated; request_chunk keeps the minimum).
# Existing playback requests use -int(now) (coordinator adds lookahead at +10). The seek target goes
# above them; far-ahead production goes below them.
SEEK_BOOST = 1000
FAR_OFFSET = 1000
# A seek parks every chunk that was requested for the OLD position (Store.demote_pending): PARKED_PRIORITY + idx is worse than
# every playback priority (they are about minus the Unix time) and better than a prepared job's 100 + idx. A parked chunk is
# not counted as in flight by produce() and gets a real priority again as soon as the new position needs it.
PARKED_PRIORITY = -1000000
PARKED_SPAN = 100000


def priority_anchor(session, now):
    """One timestamp per playback session and seek epoch. Chunk priorities were `-now + ...` at every request, so a request made
    a moment later outranked an earlier one for an EARLIER chunk and windows rendered out of order (55 of 260 pairs in the
    2026-10-20 full-film run), which leaves original speech and clicks at the joins. With the anchor, a newer session or
    seek still outranks everything older, but within one session chunks are served strictly by index."""
    if not session.get('priority_anchor') or session.get('priority_anchor_epoch') != session.get('epoch'):
        session['priority_anchor'] = int(now)
        session['priority_anchor_epoch'] = session.get('epoch')
    return session['priority_anchor']
PRODUCE_EVERY = 2.0
MAX_EXTRA_MUX_SEGMENTS = 4        # legacy mux window cap; used only while tv.mux_ahead_unlimited is OFF


def _tv(cfg, key, default):
    try:
        return cfg[key]
    except (KeyError, TypeError):
        return default


LIGHT_ROWS = True                 # tv.light_chunk_states (F09); TVService sets it from the settings when it is built
_light_failed = False


def chunk_states(store, job_id):
    """({idx: state}, rows). The rows carry no receipt ("payload") when the store offers chunk_rows() and
    tv.light_chunk_states is on; a caller that needs one receipt loads it with store.chunk() (see _gate.kind_of).
    A store without chunk_rows, the switch off, or a failing light read: the full rows, exactly as before F09."""
    global _light_failed
    if not job_id:
        return {}, []
    light = getattr(store, "chunk_rows", None) if LIGHT_ROWS else None
    rows = None
    if callable(light):
        try:
            rows = light(job_id)
        except Exception as error:      # never let the light path stop playback: the full read still works
            if not _light_failed:
                _light_failed = True
                logging.warning("tv chunk_rows failed (%s); using the full chunk rows", type(error).__name__)
    if rows is None:
        rows = store.chunks(job_id)
    return {int(r["idx"]): r["state"] for r in rows}, rows


def parked_indexes(rows):
    """Indexes of the chunks a seek parked (requested for an earlier position, not finished, not asked for again since)."""
    out = set()
    for row in rows:
        if row["state"] in INFLIGHT:
            try:
                priority = int(row.get("priority", 0))
            except (TypeError, ValueError):
                continue
            if PARKED_PRIORITY <= priority < PARKED_PRIORITY + PARKED_SPAN:
                out.add(int(row["idx"]))
    return out


def _direct(session):
    return not session.get("dub") and not session.get("compatibility")


def playable_through(session):
    """Contiguous MUXED segments of the current generation from the position (session['segments'])."""
    seg, duration = session["segment_seconds"], session["duration"]
    if _direct(session):
        return duration
    i = max(int(session.get("start_index", 0)), int(session["position"] // seg))
    if i not in session.get("segments", {}):
        return session["position"]
    while i in session["segments"]:
        i += 1
    return min(duration, i * seg)


def on_seek(session, store, jobs, cfg, now):
    """After the existing seek request. Keeps cached audio; latches whether the target audio was ready AT seek."""
    seg = audio_seconds(session)
    index = int(session["position"] // seg)
    if session.get("speech_engine") in ("generic", "xtranslator") and session.get("job_id"):
        jobs.set_generic_start(session["job_id"], index)
    states, _ = chunk_states(store, session.get("job_id"))
    if session["position"] <= 1e-6:
        # initial dub / start of film: short configured startup threshold, never the 60 s seek lead
        session["seek_latch"] = None
    else:
        session["seek_latch"] = {"index": index, "position": session["position"], "epoch": session.get("epoch", 0),
                                 "target_ready_at_seek": states.get(index) in READY, "at": now}
    if session.get("job_id"):
        # tv.seek_demote_stale (default ON; only a real boolean switches it): the windows that were requested for the position
        # the viewer just left stop outranking the windows of the new position. The actor engine only (the generic engines
        # claim in index order from generic_active_index).
        session["seek_demoted"] = 0
        demote = getattr(store, "demote_pending", None)
        if (callable(demote) and _flag(cfg, "seek_demote_stale", True)
                and session.get("speech_engine") not in ("generic", "xtranslator")):
            session["seek_demoted"] = int(demote(session["job_id"], index, PARKED_PRIORITY) or 0)
            session["producer_at"] = 0          # the next scheduler tick requests the windows after the target at once
        try:
            jobs.request(session["job_id"], index, -int(now) - SEEK_BOOST)
        except ValueError:
            pass


# ============================== run-ahead: configuration (tv.* keys) ======================================
# tv.mux_ahead_unlimited      bool  True   mux video+dub audio toward EOF independent of position/pause (dubbed jobs)
# tv.mux_ahead_workers        int   2      concurrent encodes (1..4); +1 extra slot is reserved for the playback segment
# tv.mux_ahead_disk_margin_gib float 5     ahead-only stop at tv.min_free_disk_gib + margin; at the floor nothing renders
# tv.adaptive_start_gate      bool  True   throughput-aware start gate (False: the legacy fixed startup lead)
# tv.actor_beta_start_seconds float 60     startup lead (legacy default 8 applies only while adaptive_start_gate is off)
# tv.start_gate_fast_rho      float 1.25   rho at or above which only the startup lead is needed
# tv.low_water_seconds        float 10     after start: not-startable only below this lead AND rho < 1
# tv.rho_window_chunks        int   6      last N speech-bearing chunks / muxes the rate estimate uses
# tv.actor_beta_producer_queue int  4      chunks IN FLIGHT at once (concurrency, not distance); 1..64
GIB = 1024 ** 3
MUX_WORKERS_BOUNDS = (1, 4)
MUX_ATTEMPTS = 3                  # a far-ahead segment is retried this many times before it is parked
MUX_RETRY_SECONDS = 10.0
URGENT_SPAN = 2                   # segments (playback + next) that may still encode at the soft disk limit
FAST_RHO = 1.25
LOW_WATER_SECONDS = 10.0
RHO_WINDOW = 6
RHO_MIN_SAMPLES = 2
RHO_RATE_CAP = 50.0               # per-chunk rate cap for the median only (a burst of two finishes is not 600x)
KIND_BULK_LOAD = 8                # more unseen ready chunks than this: classify them from one full read (F09)
STARTUP_SECONDS = 60.0
LEGACY_STARTUP_SECONDS = 8.0
MAX_GATE_LEAD_SECONDS = 120.0     # tv.max_gate_lead_seconds: the most lead the throughput rule may ask for (30..3600)


def _number(value, default, low=None, high=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if isinstance(value, bool) or not math.isfinite(number):
        return default
    if low is not None:
        number = max(low, number)
    if high is not None:
        number = min(high, number)
    return number


def _flag(cfg, key, default):
    value = _tv(cfg, key, default)
    return value if isinstance(value, bool) else default      # only a real boolean switches a policy


def gate_enabled(cfg):
    return _flag(cfg, "adaptive_start_gate", True)


def gate_active(session, cfg):
    """The throughput-aware gate governs dubbed jobs only; a transcode-only (no dub) session keeps the legacy rule."""
    return bool(gate_enabled(cfg) and session.get("job_id"))


def ahead_enabled(session, cfg):
    """tv.mux_ahead_unlimited (default ON) applies to dubbed jobs only; OFF keeps the legacy buffer_segments window."""
    return bool(session.get("dub") and session.get("job_id") and _flag(cfg, "mux_ahead_unlimited", True))


def mux_workers(cfg, dubbing=False):
    """Concurrent far-ahead encodes (tv.mux_ahead_workers, 1..4). dubbing=True (the job still has windows to dub from the
    playhead on): the smaller of that and tv.mux_ahead_workers_while_dubbing (default 1), so encodes that nobody waits for
    do not take CPU, disk and NAS reads from the dub. The playback segment keeps its own extra slot (plan_mux)."""
    low, high = MUX_WORKERS_BOUNDS
    workers = int(_number(_tv(cfg, "mux_ahead_workers", 2), 2, low, high))
    if dubbing:
        workers = min(workers, int(_number(_tv(cfg, "mux_ahead_workers_while_dubbing", 1), 1, low, high)))
    return workers


def producer_queue(session, cfg):
    if session.get("speech_engine") in ("generic", "xtranslator"):
        return int(_number(session.get("generic_producer_queue", DEFAULTS["producer_queue"]), DEFAULTS["producer_queue"], 1, 64))
    return int(_number(_tv(cfg, "actor_beta_producer_queue", DEFAULTS["producer_queue"]), DEFAULTS["producer_queue"], 1, 64))


def start_seconds(cfg, session=None):
    on = gate_enabled(cfg) if session is None else gate_active(session, cfg)
    default = STARTUP_SECONDS if on else LEGACY_STARTUP_SECONDS
    seconds = _number(_tv(cfg, "actor_beta_start_seconds", default), default)
    if session and session.get("plex_window_seconds"):
        return min(seconds, 2 * session["segment_seconds"])
    return seconds


def _window_lead(session, cfg, seconds):
    """buffer_policy.window_lead for this session: `seconds` in whole segments from the playhead's segment
    (tv.lead_whole_windows, default on; tv.low_water_seconds is the floor above one segment). Only while the
    throughput gate governs the session: with tv.adaptive_start_gate off (or no dub job) the legacy numbers stand."""
    if not gate_active(session, cfg):
        return float(seconds)
    try:
        from .buffer_policy import window_lead
    except ImportError:  # standalone import
        from buffer_policy import window_lead
    return window_lead(seconds, session["position"], session["segment_seconds"],
                       _number(_tv(cfg, "low_water_seconds", LOW_WATER_SECONDS), LOW_WATER_SECONDS, 0.0, 600.0),
                       _flag(cfg, "lead_whole_windows", True))


def required_seconds(session, cfg):
    remaining = max(0.0, session["duration"] - session["position"])
    if session.get("speech_engine") in ("generic", "xtranslator") and session.get("dub"):
        seconds = float(session.get("generic_prebuffer_seconds", 120.0))
        if not math.isfinite(seconds) or seconds <= 0:
            seconds = 120.0
        return min(seconds, remaining), session["speech_engine"] + "_prebuffer"
    latch = session.get("seek_latch")
    if latch and latch.get("epoch") == session.get("epoch", 0):
        if latch["target_ready_at_seek"]:  # immediate once the target segment itself is muxed
            return min(1.0, remaining), "seek_ready_target"
        lead = float(_tv(cfg, "actor_beta_seek_lead_seconds", DEFAULTS["seek_lead_seconds"]))
        if session.get("plex_window_seconds"):
            # Resume uses the seek path. Count the unplayed portion of the
            # target segment and one following piece, even off the 5 s grid.
            lead = min(lead, start_seconds(cfg, session),
                       2 * session["segment_seconds"] - session["position"] % session["segment_seconds"])
            return min(lead, remaining), "seek_unready_target"
        return min(_window_lead(session, cfg, lead), remaining), "seek_unready_target"
    start = start_seconds(cfg, session)
    if session.get("plex_window_seconds"):
        # Plex publishes two short HLS pieces before starting. A dubbed piece
        # requires a complete audio window or a checked dialogue-free opening.
        ahead = session.get("_mux_ahead") or {}
        if (ahead.get("generation") == session.get("generation") and ahead.get("quiet_windows", 0)
                and session["position"] <= 1e-6 and not session.get("start_index")):
            return min(start, session["segment_seconds"], remaining), "quiet_opening"
        return min(start, remaining), "youtube_first_window" if session.get("yt_range") else "plex_opening"
    if session.get("job_id") and session["position"] <= 1e-6 and not session.get("start_index"):
        ahead = session.get("_mux_ahead") or {}
        if ahead.get("generation") == session.get("generation") and ahead.get("quiet_windows", 0) > 0:
            return min(start, session["segment_seconds"], remaining), "quiet_opening"
        if session.get("yt_range"):
            return min(start, session["segment_seconds"], remaining), "youtube_first_window"
    explicit = _tv(cfg, "actor_beta_max_prefill_segments", None)
    if gate_active(session, cfg):
        # The startup lead is the owner's ~60 s; the old prefill cap applies only when it is configured explicitly.
        cap = start if explicit is None else min(start, int(explicit) * session["segment_seconds"])
        return min(max(1.0, _window_lead(session, cfg, cap)), remaining), "startup"
    prefill = int(_tv(cfg, "actor_beta_max_prefill_segments", 3))
    return min(max(1.0, min(start, prefill * session["segment_seconds"])), remaining), "startup"


def mux_limit(session, limit, cfg):
    """Extend the existing mux window to ceil((position+required)/seg), bounded.
    tv.mux_ahead_unlimited ON (dubbed job): no distance cap, the window is the whole film."""
    seg = session["segment_seconds"]
    total = int(math.ceil(session["duration"] / seg))
    if ahead_enabled(session, cfg):
        return total
    required, _ = required_seconds(session, cfg)
    current = max(int(session.get("start_index", 0)), int(session["position"] // seg))
    need = int(math.ceil((session["position"] + required) / seg - 1e-9))
    return min(total, max(limit, min(need, current + MAX_EXTRA_MUX_SEGMENTS)))


def production_limit(session, total):
    """The video range and its matching audio, also the hard limit for the start gate."""
    if not session.get("yt_range"):
        return total
    return min(total, int(session["position"] // audio_seconds(session)) + 3)


def audio_production_limit(session, total):
    """Bank up to four extra audio windows (at most two minutes) during active YouTube dubbing.

    Quiet passages can otherwise leave the actor worker idle for most of each
    window, just before dense speech needs more than real time. Keep the video
    range, startup, seek and pause limits independent of that extra work.
    """
    normal = production_limit(session, total)
    if (not session.get("yt_range") or session.get("yt_muxed_input")
            or not session.get("plex_window_seconds") or not session.get("dub")
            or session.get("state") != "playing" or session.get("paused_intent")
            or not session.get("beta_started") or session.get("beta_epoch") != session.get("epoch", 0)):
        return normal
    return min(total, normal + min(4, int(120 // audio_seconds(session))))


def mux_production_limit(session, total):
    """The network limit counts audio windows. The mux queue counts TV pieces."""
    if not session.get("yt_range"):
        return total
    pieces = pieces_per_window(session)
    return min(total, pieces * production_limit(session, math.ceil(total / pieces)))


def _quiet_intro_complete(session, store, states, rows):
    """An audio-only exception for the first speaking window after long credits."""
    if (not session.get("yt_range") or not session.get("plex_window_seconds") or not session.get("dub")
            or session.get("start_index") or session.get("seek_latch") or session.get("paused_intent")
            or session.get("state") == "paused" or 3 in states
            or not all(states.get(i) in READY for i in range(3))):
        return False
    opening = {int(r["idx"]): r for r in rows if int(r["idx"]) < 3}
    for i in range(3):
        row = opening.get(i) or {}
        if "payload" not in row:
            row = store.chunk(session["job_id"], i) or {}
        if row.get("state") not in READY or (row.get("payload") or {}).get("mode") != "no-dialogue":
            return False
    return True


def produce(session, store, jobs, cfg, now, lookahead=0):
    """Produce toward EOF for files and within a moving limit for range streams. Each coordinator.request also queues
    `lookahead` following chunks; in-flight is re-read from the store after every request so the real
    pending count (including lookahead) never exceeds producer_queue."""
    if not session.get("job_id") or now - session.get("producer_at", 0) < PRODUCE_EVERY:
        return []
    session["producer_at"] = now
    queue = producer_queue(session, cfg)
    seg = audio_seconds(session)
    if session.get("yt_range"):
        lookahead = 0  # Coordinator.request adds no implicit windows for range sessions.
    total = audio_production_limit(session, int(math.ceil(session["duration"] / seg)))
    start = int(session["position"] // seg)
    requested = []
    states, rows = chunk_states(store, session["job_id"])
    # When all three opening windows contain no dialogue, prepare the next
    # audio window during credits. Keep the video range limit unchanged.
    if start == 0 and total == 3 and _n(session) > 3 and _quiet_intro_complete(session, store, states, rows):
        total = 4
    parked = parked_indexes(rows)                            # requested for a position the viewer left (on_seek): not in flight for this one
    for index in range(start, total):
        if states.get(index) in READY or (states.get(index) in INFLIGHT and index not in parked):
            continue
        inflight = sum(1 for i, v in states.items() if v in INFLIGHT and i not in parked)
        added = sum(1 for i in range(index, min(total, index + 1 + int(lookahead))) if i not in states or i in parked)
        if inflight + added > queue and inflight > 0:   # an idle worker is always fed: a queue below lookahead+1 cannot deadlock
            break
        try:
            jobs.request(session["job_id"], index, -priority_anchor(session, now) + FAR_OFFSET + index)
        except ValueError:
            break
        requested.append(index)
        states, rows = chunk_states(store, session["job_id"])   # the request (and its lookahead) changed the store
        parked = parked_indexes(rows)
    session["producer_requested"] = requested
    return requested


def _throughput(rows, seg, duration):
    """Measured only: processed seconds between the first and last ready completion timestamps."""
    done = sorted((float(r.get("updated") or 0), min(seg, duration - int(r["idx"]) * seg))
                  for r in rows if r["state"] in READY and r.get("updated"))
    if len(done) < 2 or done[-1][0] - done[0][0] < 1.0:  # <1 s span is not a measurement
        return None
    return sum(s for _, s in done[1:]) / (done[-1][0] - done[0][0])


# ============================== run-ahead: throughput measurement (pure) ====================================

def _take_evidence(payload):
    """True/False when the payload lists its generated takes, None when it carries no take list."""
    if "generic_takes" in payload:
        return bool(payload.get("generic_takes"))
    published = payload.get("published_utterances")
    if published is not None:
        return any(isinstance(t, dict) and t.get("kind") == "generated" for t in published)
    return None


def chunk_kind(row):
    """'speech' = a ready chunk with at least one generated dubbed take (the only kind that feeds rho),
    'free' = speech-free (no dialogue / music bed only / source voice kept): counts as ready lead, never toward rho,
    'other' = anything else (not ready, needs review, error, a dub label without a generated take)."""
    try:
        from .buffer_policy import classify_window_detail
    except ImportError:  # standalone import
        from buffer_policy import classify_window_detail
    kind, _ = classify_window_detail(row)
    if kind in ("no_dialogue", "bed_only", "original_english", "original_unverified"):
        return "free" if row and row.get("state") in READY else "other"
    if kind != "dub":
        return "other"
    takes = _take_evidence(row.get("payload") or {})
    return "other" if takes is False else "speech"


def production_samples(rows, seg, duration, kind_of=chunk_kind, baseline=0.0):
    """[(index, media_seconds, wall_seconds)] for SPEECH-BEARING ready chunks only, in completion order.
    A chunk's wall time is its completion minus the previous completion (of ANY ready chunk of this job after
    `baseline`, the moment the session attached to the job) because the store keeps only the completion stamp.
    The first completion has no predecessor, so it is never a sample. An idle gap makes a sample slower: pessimistic."""
    done = sorted((float(r.get("updated") or 0.0), int(r["idx"]), r) for r in rows
                  if r["state"] in READY and r.get("updated") and float(r["updated"]) >= baseline)
    samples = []
    for n in range(1, len(done)):
        end, index, row = done[n]
        if kind_of(row) != "speech":
            continue
        samples.append((index, min(float(seg), float(duration) - index * seg), max(1e-3, end - done[n - 1][0])))
    return samples


def mux_samples(log):
    """[(index, media_seconds, wall_seconds)] from mux records (start, end, seconds, index), non-cached encodes only.
    Overlapping concurrent encodes share the busy time (wall = end - max(start, previous end)), so the aggregate is the
    machine's real mux capacity."""
    out, previous_end = [], None
    for start, end, seconds, index in sorted(log, key=lambda r: r[1]):
        begin = start if previous_end is None else max(start, previous_end)
        out.append((int(index), float(seconds), max(1e-3, end - begin)))
        previous_end = end if previous_end is None else max(previous_end, end)
    return out


def rho_estimate(samples, window=RHO_WINDOW, min_samples=RHO_MIN_SAMPLES):
    """Pessimistic media-seconds-per-wall-second from the last `window` samples: the slower of the median per-chunk
    rate and the time-weighted mean (sum seconds / sum wall). `used` lists the chunk indexes behind the number.
    rho is None (unmeasured) below `min_samples` samples or under 1 s of total wall time."""
    use = list(samples)[-max(1, int(window)):]
    out = {"rho": None, "median": None, "mean": None, "n": len(use), "needed": int(min_samples),
           "used": [s[0] for s in use], "rates": [round(s[1] / s[2], 4) for s in use]}
    if len(use) < min_samples:
        return out
    wall = sum(s[2] for s in use)
    if wall < 1.0:
        return out
    median = statistics.median(min(RHO_RATE_CAP, s[1] / s[2]) for s in use)
    mean = sum(s[1] for s in use) / wall
    out.update(rho=min(median, mean), median=median, mean=mean)
    return out


def combine_rho(production, mux, *, audio_complete, remaining, dialogue_seconds=None, fast_rho=FAST_RHO):
    """The end-to-end rate: the slowest measured stage. Once all remaining audio exists production no longer limits.
    `dialogue_seconds` (remaining dialogue-bearing time, only when known) credits speech-free stretches: production
    must clone dialogue_seconds of the `remaining`, so its average rate over the rest of the film is higher.
    A measured-fast stage proves nothing about an unmeasured one (state 'unproven', rho None)."""
    stages = {} if audio_complete else {"production": production}
    stages["mux"] = mux
    values = {}
    for name, estimate in stages.items():
        value = estimate.get("rho")
        if value is not None and name == "production" and dialogue_seconds is not None \
                and 0 < dialogue_seconds < remaining:
            value = value * remaining / dialogue_seconds
        values[name] = value
    measured = {k: v for k, v in values.items() if v is not None}
    missing = sorted(k for k, v in values.items() if v is None)
    if not measured:
        return {"rho": None, "state": "unmeasured", "limiting": None, "missing": missing, "stages": values}
    limiting = min(measured, key=measured.get)
    rho = measured[limiting]
    if missing and rho >= fast_rho:
        return {"rho": None, "state": "unproven", "limiting": None, "missing": missing, "stages": values}
    return {"rho": rho, "state": "partial" if missing else "measured", "limiting": limiting, "missing": missing,
            "stages": values}


# ============================== run-ahead: start gate (pure) ================================================

def computed_need(remaining, rho, fast_rho=FAST_RHO):
    """Lead (s) that lets playback reach EOF without a stall when production+mux run at rho/fast_rho of the measured
    rate (a 20% safety margin at 1.25): remaining * (1 - rho/fast_rho), 0 when rho >= fast_rho, capped at remaining."""
    if rho is None or remaining <= 0 or rho >= fast_rho:
        return 0.0
    return min(float(remaining), max(0.0, remaining * (1.0 - max(0.0, rho) / fast_rho)))


def gate_decision(*, remaining, lead, base_required, base_rule, rho, started=False, rebuffering=False,
                  fast_rho=FAST_RHO, low_water=LOW_WATER_SECONDS, lead_ceiling=None, max_need=None):
    """Start/rebuffer decision for the status contract (startable + the lead the player compares against).
    Before start:   required = max(base_required, computed_need), startable = lead >= required (or EOF).
    After start:    startable stays True with required = low_water, unless lead < low_water AND rho < 1 (an honest
                    rebuffer): then startable False and required = the full requirement until it is met again.
    rho None (unmeasured): the base (startup / seek) lead only, plus the same low-water rule (which needs a rho).
    lead_ceiling: the most lead that can ever exist (a segment that failed for good is at that distance): the
    requirement never exceeds it, so a viewer is not held forever for a lead that cannot be built.
    max_need: cap (s) on what the throughput rule may ask for (tv.max_gate_lead_seconds); None = no cap. The base
    (startup / seek) lead is never reduced by it. 'computed_need' in the result stays the uncapped number."""
    need = computed_need(remaining, rho, fast_rho)
    capped = need if max_need is None else min(need, max(0.0, float(max_need)))
    full = min(float(remaining), max(float(base_required), capped))
    if lead_ceiling is not None and lead_ceiling > 0:
        full = min(full, float(lead_ceiling))
    rule = base_rule + ("+throughput" if capped > base_required + 1e-9 else "")
    eof = remaining <= 1e-9 or lead >= remaining - 1e-9
    if not started:
        startable = remaining <= 1e-9 or (lead > 0 and lead >= full - 1e-9)
        return {"startable": bool(startable), "required": full, "full_required": full, "rule": rule,
                "rebuffering": False, "computed_need": need}
    relaxed = min(float(low_water), float(remaining))
    if rebuffering:
        if eof or lead >= full - 1e-9:
            return {"startable": True, "required": relaxed, "full_required": full, "rule": "started_low_water",
                    "rebuffering": False, "computed_need": need}
        return {"startable": False, "required": full, "full_required": full, "rule": "rebuffer",
                "rebuffering": True, "computed_need": need}
    if not eof and lead < low_water - 1e-9 and rho is not None and rho < 1.0:
        return {"startable": False, "required": full, "full_required": full, "rule": "rebuffer",
                "rebuffering": True, "computed_need": need}
    return {"startable": True, "required": relaxed, "full_required": full, "rule": "started_low_water",
            "rebuffering": False, "computed_need": need}


def expected_stall_free(*, remaining, lead, rho, fast_rho=FAST_RHO, low_water=LOW_WATER_SECONDS):
    """True / False, or None when it cannot be known yet (rho unmeasured). True means the measured rates plus the 20%
    margin carry playback to EOF from this lead (and the lead is not below the low-water mark)."""
    if remaining <= 1e-9 or lead >= remaining - 1e-9:
        return True
    if rho is None:
        return None
    return bool(lead >= max(computed_need(remaining, rho, fast_rho), min(float(low_water), float(remaining))) - 1e-9)


def projected_stall_seconds(*, lead, remaining, rho, paused=False):
    """Wall seconds until the lead runs out if playback proceeds now: lead / (1 - rho) when rho < 1 and that moment
    precedes EOF; None otherwise (rho >= 1, unmeasured, paused: production keeps filling the lead, or the film ends)."""
    if paused or rho is None or rho >= 1.0 or remaining <= 1e-9 or lead >= remaining - 1e-9:
        return None
    seconds = lead / (1.0 - max(0.0, rho))
    return float(seconds) if seconds < remaining else None


# ============================== run-ahead: mux scheduling, disk floor, encoder (pure) =======================

def plan_mux(*, current, total, muxed, inflight, ready, workers, active, urgent_span=URGENT_SPAN, ahead_allowed=True):
    """Segment indexes to start encoding now. The first segment not yet muxed from the playhead goes first (when it is
    within `urgent_span` segments of the playhead it may use one extra slot beyond `workers`, so far-ahead encodes can
    never delay the segment playback is about to need), then ascending toward EOF with NO distance cap. Only segments
    whose audio is ready are listed. `active` counts every encode already running (any session/generation still
    unwinding). ahead_allowed False (soft disk limit) restricts to the playhead's own segment and the next one."""
    first = next((i for i in range(current, total) if i not in muxed), None)
    if first is None:
        return []
    free = max(0, int(workers) - int(active))
    horizon = total if ahead_allowed else min(total, current + max(1, int(urgent_span)))
    urgent = first - current < int(urgent_span)
    picks = []
    if first < horizon and first in ready and first not in inflight and (free > 0 or (urgent and active < workers + 1)):
        picks.append(first)
        free = max(0, free - 1)
    for index in range(first + 1, horizon):
        if free <= 0:
            break
        if index in muxed or index in inflight or index not in ready:
            continue
        picks.append(index)
        free -= 1
    return picks


def disk_gate(free_bytes, floor_gib, margin_gib):
    """'ok' | 'ahead_hold' (below floor + margin: only the playback segment and the next may encode) |
    'floor' (below tv.min_free_disk_gib: nothing renders; resource_wait is reported; resumes by itself when freed)."""
    floor = float(floor_gib) * GIB
    if free_bytes < floor:
        return "floor"
    if free_bytes < floor + float(margin_gib) * GIB:
        return "ahead_hold"
    return "ok"


def choose_encoder(requested, *, nvenc_listed, free_vram_mib, min_free_mib, hdr_preserve=False):
    """('nvenc'|'software', reason). 'auto' prefers NVENC when ffmpeg lists h264_nvenc and the free-VRAM check passes;
    an explicit 'nvenc' needs the same two conditions (a GPU out-of-memory would hurt the dub, so the check is never
    skipped); 'software' (or anything else) is software. HDR-preserving output is libx265 software."""
    if requested not in ("auto", "nvenc"):
        return "software", "software requested" if requested == "software" else "unknown encoder %r: software" % (requested,)
    if hdr_preserve:
        return "software", "HDR-preserving output uses libx265 (software)"
    if not nvenc_listed:
        return "software", "h264_nvenc is not listed by this ffmpeg"
    if free_vram_mib is None:
        return "software", "free VRAM could not be read"
    if free_vram_mib < min_free_mib:
        return "software", "free VRAM %d MiB is below nvenc_min_free_mib %d" % (free_vram_mib, min_free_mib)
    return "nvenc", "h264_nvenc listed and %d MiB VRAM free (needs %d)" % (free_vram_mib, min_free_mib)


# ============================== picture path: codec choice (pure) ============================================
HEVC_FAILURES = 2                 # player failure reports in one HEVC generation (both decoders tried) before H.264 returns
PROBE_HEVC_CLIP = "hevc10_2160p24"   # relay/tv_probe.py CLIPS: HEVC Main10 4K 24 fps, played through MediaSource by the TV's decode test
_PROBE_OK = re.compile(r"ok (\d+)x(\d+) adv (\d+(?:\.\d+)?)s dec (\d+|\?) drop (\d+|\?)")


def probe_passes_hevc(probe):
    """True when the TV's stored decode-test report shows that the HEVC Main10 clip really played: the text made by
    SemTvProbe.describe() starts with 'ok', the picture was at least 1920 wide, playback advanced 1.5 s or more and,
    when the TV reports frame counts, no more than a quarter of the frames were dropped."""
    return _clip_played(probe, PROBE_HEVC_CLIP)


def _clip_played(probe, name, min_width=1920, min_height=0):
    match = _PROBE_OK.match(str((probe or {}).get(name) or ""))
    if not match:
        return False
    width, advanced, decoded, dropped = int(match.group(1)), float(match.group(3)), match.group(4), match.group(5)
    if width < min_width or int(match.group(2)) < min_height or advanced < 1.5:
        return False
    if decoded != "?" and (int(decoded) == 0 or (dropped != "?" and int(dropped) * 4 > int(decoded))):
        return False
    return True


def probe_passes_av1(probe, height, hdr):
    if hdr:
        return _clip_played(probe, "av1_10_2160p60", 3840, 2160)
    return (_clip_played(probe, "av1_2160p60", 3840, 2160)
            or (height <= 1080 and _clip_played(probe, "av1_1080p60", 1920, 1080)))


def choose_codec(setting, *, encoder, hevc_nvenc_listed, device_ok, device_failed=False, pinned=None, short_segments=False,
                 av1_nvenc_listed=False, av1_ok=False, av1_failed=False):
    """Prefer hardware AV1 for a verified TV. 'h264' keeps the MPEG-TS stream. 'auto' gives HEVC Main10 in fMP4 when this TV
    passed the HEVC Main10 test, NVENC encodes this playback and ffmpeg lists hevc_nvenc. 'hevc' forces it (a test
    switch: no TV test needed, libx265 when NVENC is not usable). A playback that already fell back, a TV whose last
    HEVC playback failed, and YouTube sessions without qualified AV1 use H.264."""
    if pinned:
        return "h264", "this playback fell back to H.264 (%s)" % (pinned,)
    if setting in ("auto", "av1") and encoder == "nvenc" and av1_nvenc_listed and av1_ok and not av1_failed:
        return "av1", "TV passed AV1 decode test and av1_nvenc is available"
    if setting == "av1":
        return "h264", "AV1 unavailable, unverified or failed on this TV"
    if setting not in ("auto", "hevc"):
        return "h264", "tv.video_codec is h264"
    if short_segments:
        return "h264", "YouTube uses H.264 MPEG-TS when AV1 is unavailable"
    if setting == "hevc":
        return "hevc", "tv.video_codec forces HEVC"
    if device_failed:
        return "h264", "an HEVC playback failed on this TV; H.264 until the stream format changes or the TV is tested again"
    if not device_ok:
        return "h264", "this TV has not passed its HEVC Main10 decode test"
    if encoder != "nvenc" or not hevc_nvenc_listed:
        return "h264", "HEVC needs hevc_nvenc; software HEVC is too slow for 4K"
    return "hevc", "this TV passed the HEVC Main10 test and hevc_nvenc is usable"


FIRST_WINDOW_WAIT, NEXT_WINDOW_WAIT, WINDOW_WAIT_MARGIN = 60.0, 50.0, 3.0      # s: cold start, a window after that, spare


def next_window_wait(session, states, rows, now):
    """Seconds until the first dubbed window that is still missing after the playhead is expected. Plex and YouTube start on
    a few short pieces; starting with less than this in hand plays them and then stands still until that window arrives.
    It counts down with the clock, so a window that never comes holds nobody."""
    if not (session.get("plex_window_seconds") and session.get("job_id") and session.get("dub")):
        return 0.0
    seg = audio_seconds(session)
    index, total = int(session["position"] // seg), int(math.ceil(session["duration"] / seg))
    while index < total and states.get(index) in READY:
        index += 1
    if index >= total:
        return 0.0
    attached = float(session.get("job_attached_at") or 0.0)
    # Old/resumed sessions can lack a start clock. A cached completion from
    # before playback is not a measurement of this job's current latency.
    if not attached and not session.get("_mux_ahead"):
        return 0.0
    done = sorted(float(r["updated"]) for r in rows if r["state"] in READY and float(r.get("updated") or 0) >= attached)
    if done:
        gaps = [b - a for a, b in zip(done, done[1:])][-3:]
        takes, begun = max(20.0, sum(gaps) / len(gaps)) if gaps else NEXT_WINDOW_WAIT, done[-1]
    else:
        takes, begun = FIRST_WINDOW_WAIT, attached
    latch = session.get("seek_latch") or {}
    if latch.get("epoch") == session.get("epoch", 0):
        begun = max(begun, float(latch.get("at") or 0.0))                 # a seek: its window is asked for only now
    return max(0.0, takes + WINDOW_WAIT_MARGIN - max(0.0, now - begun))


def opening_requirement(session, states, lead, wait, base):
    """Credit contiguous checked audio only when the TV encoder is keeping up.

    Checked pieces are not playable files. Require two real consecutive pieces
    and evidence that the remaining audio can be muxed faster than playback.
    A short quiet prefix alone must never release a cold start.
    """
    normal = max(base, wait)
    if (not session.get("plex_window_seconds") or not session.get("dub") or not session.get("job_id")
            or session.get("start_index") or session.get("seek_latch") or session["position"] > 1e-6
            or session.get("_mux_parked_at") is not None):
        return normal
    piece = session["segment_seconds"]
    minimum = max(base, 2 * piece)
    normal = max(normal, minimum)
    ahead = session.get("_mux_ahead") or {}
    if (ahead.get("generation") != session.get("generation") or ahead.get("failed")
            or ahead.get("disk", "ok") != "ok" or session.get("resource_wait")):
        return normal
    if lead < minimum or wait <= minimum:
        return normal
    quiet = int(ahead.get("quiet_windows", 0))
    # The prefix can end mid-window. Only a complete actor result can
    # authorize anything else in that same window.
    i = quiet // pieces_per_window(session)
    while states.get(i) in READY:
        i += 1
    covered = min(session["duration"], max(quiet * piece, i * audio_seconds(session)))
    if covered < wait and covered < session["duration"]:
        return normal
    samples = mux_samples([row for row in session.get("_mux_log", ())
                           if 0 <= row[3] < int(lead // piece)])
    if len({i for i, _, _ in samples}) < 2:
        return normal
    recent = samples[-4:]
    if sum(wall for _, _, wall in recent) * FAST_RHO > sum(media for _, media, _ in recent):
        return normal
    return minimum


def status_fields(session, store, cfg, now):
    """Exact BACKEND-CONTRACT.json keys (unchanged) plus the run-ahead keys (additive). Playable lead = muxed
    segments of this generation, not store audio."""
    seg, duration, position = audio_seconds(session), session["duration"], session["position"]
    states, rows = chunk_states(store, session.get("job_id"))
    remaining = max(0.0, duration - position)
    lead = max(0.0, playable_through(session) - position)
    base_required, base_rule = required_seconds(session, cfg)
    if base_rule != "seek_ready_target":
        wait = next_window_wait(session, states, rows, now)
        base_required = min(remaining, opening_requirement(session, states, lead, wait, base_required))
    audio_through = contiguous_ready_through(session, states, position) if session.get("job_id") else duration
    total = int(math.ceil(duration / seg))
    tput = _throughput(rows, seg, duration)
    ready_seconds = sum(min(seg, duration - i * seg) for i, v in states.items() if v in READY)
    paused = bool(session.get("paused_intent", session.get("state") == "paused"))
    direct = _direct(session)
    latch = session.get("seek_latch")
    if gate_active(session, cfg):
        gate = _gate(session, rows, cfg, now, lead=lead, remaining=remaining, base_required=base_required,
                     base_rule=base_rule, audio_through=audio_through, paused=paused, store=store)
        startable = direct or gate["decision"]["startable"]
        required, rule = gate["decision"]["required"], gate["decision"]["rule"]
        if gate["started"] and latch and base_rule.startswith("seek"):
            session["seek_latch"] = None  # fulfilled by real playback; later rebuffers use the throughput rule
    else:
        gate = None
        required, rule = base_required, base_rule
        startable = direct or remaining == 0 or (lead > 0 and lead >= required - 1e-9)
        if startable and latch and rule.startswith("seek"):
            session["seek_latch"] = None  # fulfilled; later rebuffers use the startup rule
    fields = {"startable": bool(startable),
              "buffer_required_seconds": float(required),
              "contiguous_lead_seconds": float(lead),
              "paused_intent": paused,
              "seek_epoch": int(session.get("epoch", 0)),
              "producer_progress": {
                  "ready_chunks": sum(1 for v in states.values() if v in READY), "total_chunks": total,
                  "contiguous_ready_through_seconds": float(audio_through),
                  "audio_lead_seconds": float(max(0.0, audio_through - position)),
                  "far_ahead_ready_chunks": sum(1 for i, v in states.items() if v in READY and i * seg >= audio_through),
                  "inflight_chunks": sum(1 for v in states.values() if v in INFLIGHT),
                  "processed_seconds": float(ready_seconds),
                  "throughput_x": tput,
                  "eta_seconds": (max(0.0, duration - ready_seconds) / tput) if tput else None,
                  "realtime": bool(tput is not None and tput >= 1.0),
                  "startable_rule": rule}}
    if gate is not None:
        fields.update(gate["fields"])
    if session.get("plex_window_seconds"):
        fields["start_threshold_seconds"] = fields["buffer_required_seconds"]
        fields["audio_window_seconds"] = audio_seconds(session)
    return fields


def _gate(session, rows, cfg, now, *, lead, remaining, base_required, base_rule, audio_through, paused, store=None):
    """Throughput-aware gate: rho from speech-bearing production samples and from non-cached mux timings."""
    seg, duration, position = audio_seconds(session), session["duration"], session["position"]
    fast = _number(_tv(cfg, "start_gate_fast_rho", FAST_RHO), FAST_RHO, 1.0, 10.0)
    low_water = _number(_tv(cfg, "low_water_seconds", LOW_WATER_SECONDS), LOW_WATER_SECONDS, 0.0, 600.0)
    window = int(_number(_tv(cfg, "rho_window_chunks", RHO_WINDOW), RHO_WINDOW, 2, 64))
    max_need = _number(_tv(cfg, "max_gate_lead_seconds", MAX_GATE_LEAD_SECONDS), MAX_GATE_LEAD_SECONDS, 30.0, 3600.0)
    cache = session.setdefault("_kind_cache", {})

    def kind_of(row):
        key = (int(row["idx"]), row.get("updated"))
        if key not in cache:
            if len(cache) > 4096:
                cache.clear()
            full = row
            if "payload" not in row and store is not None and row["state"] in READY:
                # A row from Store.chunk_rows() has no receipt: load this ONE receipt, once per (idx, updated).
                full = store.chunk(session["job_id"], int(row["idx"])) or row
            cache[key] = chunk_kind(full)
        return cache[key]

    if store is not None:
        missing = sum(1 for r in rows if "payload" not in r and r["state"] in READY
                      and (int(r["idx"]), r.get("updated")) not in cache)
        if missing > KIND_BULK_LOAD:
            # First status of a session on a film that is already largely dubbed: ONE full read fills the cache
            # (the cost of a single old status call) instead of one query per receipt.
            for full in store.chunks(session["job_id"]):
                if full["state"] in READY:
                    cache.setdefault((int(full["idx"]), full.get("updated")), chunk_kind(full))

    production = rho_estimate(production_samples(rows, seg, duration, kind_of,
                                                 float(session.get("job_attached_at") or 0.0)), window)
    mux = rho_estimate(mux_samples(session.get("_mux_log") or ()), window)
    audio_complete = (not session.get("job_id")) or audio_through >= duration - 1e-9   # no job: no production stage
    dialogue = session.get("dialogue_remaining_hint")
    dialogue = None if isinstance(dialogue, bool) or not isinstance(dialogue, (int, float)) else float(dialogue)
    combined = combine_rho(production, mux, audio_complete=audio_complete, remaining=remaining,
                           dialogue_seconds=dialogue, fast_rho=fast)
    rho = combined["rho"]
    epoch = int(session.get("epoch", 0))
    started = bool(session.get("beta_started")) and session.get("beta_epoch") == epoch
    latched = session.get("_gate") or {}
    rebuffering = bool(latched.get("rebuffering")) and latched.get("epoch") == epoch and started
    parked_at = session.get("_mux_parked_at")
    ceiling = None if isinstance(parked_at, bool) or not isinstance(parked_at, (int, float)) else parked_at - position
    if session.get("yt_range"):
        horizon = production_limit(session, math.ceil(duration / seg)) * seg - position
        ceiling = min(ceiling, horizon) if ceiling is not None and ceiling > 0 else horizon
    if session.get("plex_window_seconds"):
        # A single slow cold-start sample must not turn into an estimate over
        # the entire film. Keep actual stall handling after playback begins.
        max_need = min(max_need, seg if started and rho is not None and rho < 1 else base_required)
    decision = gate_decision(remaining=remaining, lead=lead, base_required=base_required, base_rule=base_rule, rho=rho,
                             started=started, rebuffering=rebuffering, fast_rho=fast, low_water=low_water,
                             lead_ceiling=ceiling, max_need=max_need)
    session["_gate"] = {"epoch": epoch, "rebuffering": decision["rebuffering"]}
    session["_gate_required_lead"] = float(decision["full_required"])    # tv._lead_limit: the legacy window must reach it
    stall_free = expected_stall_free(remaining=remaining, lead=lead, rho=rho, fast_rho=fast, low_water=low_water)
    projected = projected_stall_seconds(lead=lead, remaining=remaining, rho=rho, paused=paused)
    kinds = {}
    for row in rows:
        if row["state"] in READY:
            kinds[kind_of(row)] = kinds.get(kind_of(row), 0) + 1
    fields = {
        "expected_stall_free": stall_free,
        "stall_free_state": "unknown" if stall_free is None else "yes" if stall_free else "no",
        "required_lead_seconds": float(decision["full_required"]),
        "lead_seconds": float(lead),
        "rho": rho,
        "rho_state": combined["state"],
        "projected_stall_seconds": projected,
        "playback_gate": {
            "version": "throughput-gate-v1", "rule": decision["rule"], "started": started,
            "rebuffering": decision["rebuffering"], "computed_need_seconds": decision["computed_need"],
            "base_required_seconds": float(base_required), "startup_seconds": start_seconds(cfg, session),
            "low_water_seconds": low_water, "fast_rho": fast, "max_gate_lead_seconds": max_need,
            "rho_limiting_stage": combined["limiting"],
            "rho_missing_stages": combined["missing"], "audio_complete": audio_complete,
            "remaining_basis": "dialogue_hint" if dialogue is not None else "remaining_duration (conservative)",
            "start_eta_seconds": _eta(decision, lead, rho),
            "rho_production": {k: production[k] for k in ("rho", "median", "mean", "n", "needed", "used", "rates")},
            "rho_mux": {k: mux[k] for k in ("rho", "median", "mean", "n", "needed", "used", "rates")},
            "ready_chunk_kinds": kinds,
            "scope": "rho counts only speech-bearing chunks (>=1 generated take) and non-cached encodes; "
                     "speech-free chunks add ready lead but never rate"}}
    return {"decision": decision, "fields": fields, "started": started, "rho": rho}


def _eta(decision, lead, rho):
    """Wall seconds until the lead requirement is met at the measured rate; None when already met or unmeasured."""
    gap = decision["full_required"] - lead
    if decision["startable"] or gap <= 0 or rho is None or rho <= 0:
        return None
    return float(gap / rho)


