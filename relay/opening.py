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


_isolated = OrderedDict()


def isolated_quiet(original, vocals, rate, offset, duration, detect):
    """Validate the exact window and surrounding context on both stereo signals."""
    import numpy as np
    from .audio_evidence import to_mono_16k
    if (rate != 48000 or original.ndim != 2 or original.shape[1] != 2
            or original.shape != vocals.shape or not 0 <= offset <= 5
            or not 10 <= duration <= 30 or len(original) < round((duration+offset+1)*rate)):
        return False
    peaks = []
    for audio in (vocals,original):
        peak = 0.
        for col in audio.T:
            pcm = to_mono_16k(col, rate)
            if not np.isfinite(pcm).all():
                return False
            samples = np.pad(pcm,(0,-len(pcm)%512))
            scores = np.asarray(detect(samples)).reshape(-1)
            if len(scores)!=len(samples)//512 or not np.isfinite(scores).all():
                return False
            # Keep recurrent context from the entire extraction. Exclude only
            # the neighbor's samples outside the boundary safety margin.
            begin = max(0,math.floor((offset-.75)/.032))
            end = math.ceil((offset+duration+1)/.032)
            peak = max(peak,float(scores[begin:end].max()))
        peaks.append(peak)
    voice,mix = peaks
    return (voice < .06 and mix < .20) or (mix < .06 and voice < .10)


def note_isolated(owner, job, window, original, rate, bundle, captions):
    """Reuse already separated opening audio. Never fetch or publish another window."""
    if (not window['audio_stream'].get('kevflix_youtube_id') or captions
            or original.shape[1]!=2):
        return
    start = window['chunk']['start']
    end = window['chunk']['end']
    spec = window['spec']
    if start < 0 or end > 60 or end%5 or not spec.get('source_fingerprint'):
        return
    key = (job,spec.get('revision',1),spec['source_fingerprint'])
    try:
        import soundfile as sf
        from faster_whisper.vad import get_vad_model
        vocals,sr = sf.read(bundle['raw_vocals']['wav'],dtype='float32',always_2d=True)
        if sr != rate or not isolated_quiet(original,vocals,rate,start-window['origin'],end-start,get_vad_model()):
            return
    except Exception as exc:
        # Optional ONNX evidence must not take the normal separator down.
        # Preserve owner cancellation, resource holds and deadlines.
        from .process import Cancelled
        from .resource_budget import ResourceYield
        owner.check()
        if (isinstance(exc,(Cancelled,ResourceYield,InterruptedError,TimeoutError,MemoryError))
                or getattr(exc,'fault_kind',None) in ('resource','cancelled')):
            raise
        return
    owner.check()
    now = monotonic()
    with _music_lock:
        when,through = _isolated.get(key,(0.,0))
        if start and (start != through or now-when > 120):
            return
        _isolated[key] = (now,end)
        _isolated.move_to_end(key)
        if len(_isolated)>32:
            _isolated.popitem(last=False)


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
        checked, through = _isolated.get(key, (0., 0))
    now = monotonic()
    # Only start on the additional proof when there is substantial runway.
    return max(int(seconds//5) if now-when < 120 else 0,
               int(through//5) if now-checked < 120 and through >= 60 else 0)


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
