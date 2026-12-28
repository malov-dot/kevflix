"""Conservative, CPU-only check of a single opening window. Never publishes audio."""
import math
from collections import OrderedDict
from threading import Lock
from time import monotonic


def quiet_window(config, owner, value, index):
    return quiet_pieces(config, owner, value, index, 1, strict=True) == 1


def quiet_pieces(config, owner, value, index, count, *, strict=False):
    """Return only the contiguous speech-free prefix, in complete HLS pieces.

    Decode a bounded audio range once. Include context across piece boundaries,
    test channels separately and never authorize short or missing source data.
    """

    import numpy as np
    from faster_whisper.vad import get_vad_model
    from .youtube_stream import range_session

    source, track = value["source"], value["audio_index"]
    stream = next(s for s in value["streams"] if s.get("index") == track)
    channels = int(stream.get("channels", 0))
    if channels not in (1, 2, 6):
        return 0
    if value.get("yt_range"):
        route = range_session(source)
        source, track = route.audio, route.audio_index
    seg = value["segment_seconds"]
    count = min(count, math.ceil(value["duration"] / seg) - index)
    if count < 1:
        return 0
    start = max(0, index * seg - 1)
    seconds = min(value["duration"], (index + count) * seg + 1) - start
    if not 0 < seconds <= 62:
        return 0
    raw = owner.run([config["ffmpeg"], "-v", "error", "-nostdin", "-ss", str(start), "-i", source,
                     "-t", str(seconds), "-map", "0:%d" % track, "-ar", "16000", "-f", "f32le", "-"], timeout=12)
    pcm = np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
    # AAC priming and resampling can trim a few milliseconds of the extra second.
    required = min(value["duration"], (index + count) * seg) - start
    if len(pcm) < math.floor(max(required, seconds - .05) * 16000) or not np.isfinite(pcm).all():
        return 0
    detect = get_vad_model()
    clear = count
    for channel in range(channels):
        owner.check()
        samples = np.pad(pcm[:, channel], (0, -len(pcm) % 512))
        scores = np.asarray(detect(samples)).reshape(-1)
        if not scores.size or scores.size != len(samples) // 512 or not np.isfinite(scores).all():
            return 0
        if strict:
            if scores.max() >= .06:
                return 0
            continue
        # A lone weak 32 ms spike in the score is common on a music attack.
        # Keep isolated stronger evidence and even two nearby weak frames.
        weak = (scores >= .06).astype(np.int32)
        paired = np.convolve(weak, np.ones(5, dtype=np.int32), mode="full")[4:4+len(weak)] >= 2
        hits = np.flatnonzero((scores >= .18) | ((weak > 0) & paired))
        if hits.size:
            # Leave 500 ms before possible dialogue for the translated mix.
            cutoff = start + int(hits[0]) * 512 / 16000 - .5
            clear = min(clear, max(0, math.floor(cutoff / seg) - index))
            if not clear:
                return 0
    return clear


# In-process hint only. Audio is never retained. A restart, expired session
# or unmatched job/revision falls back to the normal mixed-track check.
_music = OrderedDict()
_music_lock = Lock()


def record_music(job, revision, source, seconds):
    if not job or not source:
        return
    key = (job, revision, source)
    with _music_lock:
        if seconds <= 0:
            _music.pop(key, None)
            return
        _music[key] = (monotonic(), seconds)
        _music.move_to_end(key)
        if len(_music) > 32:
            _music.popitem(last=False)


def check_music(owner, job, revision, identity, original, vocals, rate, segments, captions, classify):
    """An unavailable optional music check leaves the playback gate unchanged."""
    from .process import Cancelled
    from .resource_budget import ResourceYield
    try:
        record_music(job, revision, identity.get('source_fingerprint'), 0)
        seconds = instrumental_prefix(original, vocals, rate, segments, captions, classify)
        owner.check()
        record_music(job, revision, identity.get('source_fingerprint'), seconds)
    except (Cancelled, ResourceYield, InterruptedError, TimeoutError):
        raise
    except Exception as exc:
        owner.check()
        if getattr(exc, 'fault_kind', None) in ('resource', 'cancelled'):
            raise
        import logging
        logging.info('YouTube music check unavailable: %s', type(exc).__name__)
        return 0
    return seconds


def music_pieces(value, job):
    """Only initial playback of this exact YouTube source and revision."""
    if (not value.get('yt_range') or not value.get('dub') or value.get('start_index')
            or value.get('seek_latch') or value.get('position') != 0
            or value.get('segment_seconds') != 5):
        return 0
    spec = job.get('payload') or {}
    if value.get('job_revision') != spec.get('revision'):
        return 0
    key = (value.get('job_id'), spec.get('revision'), spec.get('source_fingerprint'))
    with _music_lock:
        when, seconds = _music.get(key, (0., 0))
    return int(seconds // 5) if monotonic() - when < 120 else 0


def instrumental_prefix(original, vocals, rate, segments, captions, classify, *, detect=None):
    """Corroborate a musical opening against independent evidence from the first window.

    A song or spoken word in the transcript stops the prefix, regardless of
    confidence. Require a later detected utterance, strict quiet on BOTH
    isolated vocal channels, no strong full-mix speech, and a positive music
    classification for every five seconds. No extrapolation past the prefix.
    """
    import numpy as np
    from .audio_evidence import to_mono_16k

    if (not segments or rate != 48000 or original.ndim != 2 or original.shape[1] != 2
            or original.shape != vocals.shape):
        return 0
    starts = [float(s.get('start', 0)) for rows in (segments, captions) for s in rows]
    if not all(math.isfinite(t) for t in starts):
        return 0
    # Leave at least one second of context before any possible word.
    limit = min(25, math.floor((min(min(starts), len(original) / rate) - 1) / 5) * 5)
    if limit < 10:
        return 0
    if detect is None:
        try:
            from faster_whisper.vad import get_vad_model
            detect = get_vad_model()
        except Exception:
            return 0
    for audio, threshold in ((vocals, .06), (original, .60)):
        for ch in range(2):
            pcm = to_mono_16k(audio[:, ch], rate)
            if not np.isfinite(pcm).all():
                return 0
            samples = np.pad(pcm, (0, -len(pcm) % 512))
            try:
                scores = np.asarray(detect(samples)).reshape(-1)
            except Exception:
                return 0
            if len(scores) != len(samples) // 512 or not np.isfinite(scores).all():
                return 0
            hits = np.flatnonzero(scores >= threshold)
            if hits.size:
                limit = min(limit, math.floor((hits[0] * .032 - .5) / 5) * 5)
                if limit < 10:
                    return 0
    spans = [[t, t+5] for t in range(0, limit, 5)]
    try:
        events = classify(to_mono_16k(original, rate), spans)
    except TimeoutError:
        # Only the optional classifier timed out. check_music still checks
        # the owner for an expired job or cancellation before proceeding.
        return 0
    clear = 0
    for span, row in zip(spans, events or []):
        if not row or not (row.get('Music', 0) >= .30 and row.get('Speech', 1) <= .05):
            break
        clear = span[1]
    return clear if clear >= 10 else 0
