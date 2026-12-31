"""Attenuate excess treble on periodic speech in a private actor take.

Use the actor's actual reference as the baseline. Unvoiced fricatives belong
to the existing burst de-esser. No change to pitch, timing, or the mix.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

VERSION = 'voice-balance-v1'
RATE = 48000
FRAME = 1920  # 40 ms, with a 10 ms hop
HOP = FRAME // 4
EXCESS_DB = 6.0
MAX_CUT_DB = 4.0


def _profile(x):
    """Median and energy-weighted treble relative to the voice band."""
    import numpy as np
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    window = np.hanning(FRAME + 1)[:-1]
    spectrum = np.fft.rfft(frames * window)
    power = np.abs(spectrum)**2
    hz = np.fft.rfftfreq(FRAME, 1/RATE)
    low = power[:, (hz >= 120) & (hz <= 4000)].sum(axis=1)
    high = power[:, (hz >= 5000) & (hz <= 12000)].sum(axis=1)

    # Normalized autocorrelation at 8 kHz, looking for a 70–400 Hz
    # fundamental. Exclude quiet frames and treble-dominated consonants.
    y = frames.reshape(len(frames), -1, 6).mean(axis=2, dtype=np.float64)
    y -= y.mean(axis=1, keepdims=True)
    lags = np.arange(20, 115)
    corr = np.fft.irfft(np.abs(np.fft.rfft(y, 512))**2, 512)[:, lags]
    energy = np.pad((y*y).cumsum(axis=1), ((0, 0), (1, 0)))
    norm = energy[:, 320-lags] + energy[:, -1, None] - energy[:, lags]
    periodic = (2*corr / (norm + 1e-12)).max(axis=1) >= .60
    voiced = periodic & (low > max(low.max()*.005, 1e-5)) & (high < low)
    if voiced.sum() < 12:
        return None
    low, high = low[voiced], high[voiced]
    levels = 10*np.log10(np.array([np.median(high / low), high.sum() / low.sum()]) + 1e-12)
    return levels, voiced, spectrum, hz, window


def balance_samples(samples, reference, rate=RATE):
    """Require sustained excess by both measures. Only lower the high band."""
    import numpy as np
    info = dict(version=VERSION, applied=False)
    if rate != RATE or any(x.ndim != 1 or len(x) < FRAME or not np.isfinite(x).all()
                           for x in (samples, reference)):
        return samples, dict(info, reason='unsupported_geometry')
    source = _profile(reference)
    take = _profile(samples)
    if source is None or take is None:
        return samples, dict(info, reason='insufficient_periodic_speech')
    levels, voiced, spectrum, hz, window = take
    delta = levels - source[0]
    info.update(reference_db=source[0].round(2).tolist(), before_db=levels.round(2).tolist(),
                excess_db=delta.round(2).tolist(), periodic_frames=int(voiced.sum()))
    if min(delta) <= EXCESS_DB:
        return samples, dict(info, reason='within_reference_range')

    # Raised cosine shelf from 4 to 5 kHz. Overlap-add just the difference
    # so unvoiced stretches and partial ends remain untouched.
    cut = min(MAX_CUT_DB, float(min(delta)) - 3.)
    ramp = .5 - .5*np.cos(np.pi*np.clip((hz-4000)/1000, 0., 1.))
    change = np.fft.irfft(spectrum[voiced] * ((10**(-cut/20)-1)*ramp))
    result = samples.astype(np.float64)
    for index, frame in zip(np.flatnonzero(voiced), change):
        start = index*HOP
        result[start:start+FRAME] += frame * window / 1.5
    if not np.isfinite(result).all() or np.max(np.abs(result)) >= 1:
        return samples, dict(info, reason='unsafe_peak')
    return result.astype(samples.dtype), dict(info, applied=True, max_cut_db=round(cut, 3))


def balance(path, receipt):
    """Return an atomic, separately hashed WAV or leave the take untouched."""
    import numpy as np
    import soundfile as sf
    from .media import file_hash

    def unchanged(reason):
        return path, dict(receipt, voice_balance=dict(version=VERSION, applied=False, reason=reason))

    if (receipt.get('voice_balance') or {}).get('applied'):
        return path, receipt
    voice = receipt.get('voice') or {}
    reference = voice.get('reference')
    digest = voice.get('reference_sha256')
    if not reference or not digest or receipt.get('reference_sha256', digest) != digest:
        return unchanged('missing_or_mismatched_reference')
    try:
        source = file_hash(Path(path))
        if receipt.get('sha256', source) != source or file_hash(Path(reference)) != digest:
            return unchanged('hash_mismatch')
        samples, rate = sf.read(str(path), dtype='float32')
        ref, ref_rate = sf.read(str(reference), dtype='float32')
        if ref_rate != RATE:
            return unchanged('unsupported_reference_rate')
        result, info = balance_samples(samples, ref, rate)
        if not info['applied']:
            return path, dict(receipt, voice_balance=info)
        target = Path(path).with_name(f'{Path(path).stem[:32]}-vb1-{source[:16]}-{digest[:16]}.wav')
        reuse = False
        if target.is_file():
            try:
                existing, existing_rate = sf.read(str(target), dtype='float32')
                reuse = existing_rate == rate and np.array_equal(existing, result)
            except (OSError, RuntimeError, ValueError):
                pass
        if not reuse:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix='.tmp') as f:
                temp = Path(f.name)
            try:
                sf.write(str(temp), result, rate, format='WAV', subtype='FLOAT')
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
        updated = dict(receipt, voice_balance=info, pre_balance_sha256=source, sha256=file_hash(target))
        if 'audio' in receipt:
            updated['audio'] = str(target)
        return target, updated
    except (OSError, RuntimeError, ValueError):
        return unchanged('balance_failed')
