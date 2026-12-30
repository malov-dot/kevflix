"""Spend low-level Vox block padding before speeding up an English take."""

import math


def vox_fit_bounds(samples, rate, window, first, last):
    """Tighten existing [first, last) bounds only while the take overruns.

    The peak-normalized 48 kHz decoder sometimes leaves a low noise floor
    across its boundary blocks. A single sample above the ordinary silence
    threshold then forces a tempo change even when the words already fit.
    Work from each edge up to the first active frame, keeping extra room for
    breaths and consonants. Never splice the middle or pad the output.
    """
    import numpy as np

    if (rate != 48000 or samples.ndim != 1 or not 0 <= first < last <= len(samples)
            or not math.isfinite(window) or window <= 0):
        return first, last
    excess = last - first - math.floor(window * rate)
    frame = rate // 200  # 5 ms
    if excess <= 0 or last - first < rate // 4:
        return first, last
    audio = samples[first:last]
    blocks = audio[:len(audio) // frame * frame].reshape(-1, frame)
    loudest = float(np.sqrt(np.max(np.mean(blocks * blocks, axis=1))))
    if not math.isfinite(loudest) or loudest < .03:
        return first, last
    # Require both a low RMS (-60 dBFS and 48 dB below the loudest frame)
    # and a low peak. Even a brief transient stops the search.
    rms_limit = min(.001, loudest * 10 ** (-48 / 20))
    peak_limit = min(.003, 5 * rms_limit)

    def removable(edge, guard, needed):
        if needed <= 0:
            return 0
        # Inspect at most two 160 ms blocks. Align analysis to this edge,
        # including the final partial frame when working backwards.
        count = min(len(edge) // frame, 64)
        frames = edge[:count * frame].reshape(count, frame)
        active = np.flatnonzero((np.mean(frames * frames, axis=1) > rms_limit ** 2)
                                | (np.max(np.abs(frames), axis=1) > peak_limit))
        limit = (int(active[0]) if len(active) else count) * frame - guard
        if limit < frame:
            return 0
        # Start/end close to zero, within one frame of the required cut.
        start = min(needed, limit)
        return start + int(np.argmin(np.abs(edge[start:min(start + frame, limit + 1)])))

    lead = removable(audio, round(.060 * rate), excess)
    tail = removable(audio[::-1], round(.100 * rate), excess - lead)
    return first + lead, last - tail
