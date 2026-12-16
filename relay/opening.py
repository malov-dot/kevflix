"""Conservative, CPU-only check of a single opening window. Never publishes audio."""
import math


def quiet_window(config, owner, value, index):
    import numpy as np
    from faster_whisper.vad import get_vad_model
    from .youtube_stream import range_session

    source, track = value["source"], value["audio_index"]
    stream = next(s for s in value["streams"] if s.get("index") == track)
    channels = int(stream.get("channels", 0))
    if channels not in (1, 2, 6):
        return False
    if value.get("yt_range"):
        route = range_session(source)
        source, track = route.audio, route.audio_index
    seg = value["segment_seconds"]
    start = max(0, index * seg - 1)
    seconds = min(value["duration"], (index + 1) * seg + 1) - start
    if not 0 < seconds <= 62:
        return False
    raw = owner.run([config["ffmpeg"], "-v", "error", "-nostdin", "-ss", str(start), "-i", source,
                     "-t", str(seconds), "-map", "0:%d" % track, "-ar", "16000", "-f", "f32le", "-"], timeout=12)
    pcm = np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
    # AAC priming and resampling can trim a few milliseconds of the extra second.
    required = min(value["duration"], (index + 1) * seg) - start
    if len(pcm) < math.floor(max(required, seconds - .05) * 16000) or not np.isfinite(pcm).all():
        return False
    detect = get_vad_model()
    for channel in range(channels):
        owner.check()
        # Include even off-centre voices. Reject on any single uncertain 32 ms frame.
        samples = np.pad(pcm[:, channel], (0, -len(pcm) % 512))
        scores = detect(samples)
        # Even faint words can score below .20 after an AAC encode. Only take
        # the shortcut if every frame stays close to the model's silence floor.
        if not scores.size or not np.isfinite(scores).all() or scores.max() >= .06:
            return False
    return True
