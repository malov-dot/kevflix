"""Conservative, CPU-only check of a single opening window. Never publishes audio."""
import math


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
        if not scores.size or not np.isfinite(scores).all():
            return 0
        if strict:
            if scores.max() >= .06:
                return 0
            continue
        if scores.size != len(samples) // 512:
            return 0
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
