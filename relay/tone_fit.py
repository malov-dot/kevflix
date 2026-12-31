"""Reduce sustained pitch drift in dry, solo E1 speech, before word verification."""
import hashlib
import math
import os
from pathlib import Path
import tempfile


def high_register_burst(samples, rate, track, center, target):
    """Soft retry evidence only. Reuse the dry take's 50 ms frames at 15 ms hops.

    The median can hide a high syllable. Require a sustained jump above both
    the rest of this take and its target, with little energy at lower multiples.
    A genuine expressive rise can also pass, so never mute or retune it here.
    """
    import numpy as np
    if not center or not target or len(track) < 30:
        return None
    times, hz = np.asarray(track).T
    high = hz >= max(center * 2**(8/12), target * 2**(5.5/12))
    if high.sum() < 14 or np.count_nonzero(hz <= center * 2**(2/12)) < 16:
        return None
    times, hz = times[high], hz[high]
    # At least 210 ms of observations in one 300 ms interval. Do not join
    # separate brief inflections across a pause.
    if not np.any(times[13:] - times[:-13] <= .286):
        return None
    size = round(.05 * rate)
    starts = np.rint(times * rate - size/2).astype(int)
    valid = (starts >= 0) & (starts + size <= len(samples))
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[starts[valid]]
    times, hz = times[valid], hz[valid]
    # A strong second or third harmonic can fool the periodicity tracker.
    # Check the unfiltered waveform for a quieter underlying voice.
    bins = np.fft.rfftfreq(size, 1/rate)
    power = abs(np.fft.rfft(frames * np.hanning(size)))**2
    def band(ratio):
        return (power * (abs(bins - hz[:, None]*ratio) <= 30)).sum(axis=1)
    main = band(1)
    supported = (main > 1.e-8) & (main > 50 * (band(.5) + band(1/3) + band(2/3)))
    times, hz = times[supported], hz[supported]
    for i in np.flatnonzero(times[13:] - times[:-13] <= .286):
        peak = float(np.median(hz[i:i+14]))
        return dict(start_seconds=round(float(times[i]), 3), high_hz=round(peak, 1),
                    center_hz=round(float(center), 1), target_hz=round(float(target), 1),
                    rise_st=round(12 * math.log2(peak/center), 2))
    return None


def envelope(track, duration, center, target):
    """One gentle curve per take, leaving small inflections and consonants alone."""
    import numpy as np
    if not center or not target or len(track) < 16 or duration < .8:
        return []
    drift = 12*math.log2(center/target)
    # An octave error or a different speaker is not a reliable pitch anchor.
    if abs(drift) > 8:
        return []
    times, hz = np.asarray(track).T
    semitones = 12*np.log2(hz/center)
    good = np.abs(semitones) < 8
    if good.sum() < max(16, len(track)*.6, duration*11):
        return []
    # Smooth over syllables, never chase individual pitch periods.
    grid = np.arange(0, duration+.1, .1)
    local = []
    for t in grid:
        part = semitones[good & (np.abs(times-t)<.23)]
        local.append(float(np.median(part)) if len(part)>=6 else np.nan)
    mask = np.isfinite(local)
    if mask.sum() < 3:
        return []
    values = np.interp(grid,grid[mask],np.asarray(local)[mask])
    values = np.convolve(np.pad(values,2,mode='edge'),[.1,.2,.4,.2,.1],mode='valid')
    # Correct a sustained register mismatch. Preserve most of the rise or
    # fall at the end of a sentence. Never push a low take into a higher key.
    base = min(4.,max(0.,drift-.35))
    curve = -base - .58*np.maximum(0.,values-1.5)
    curve = np.clip(curve, -4.25, 0.)
    if -curve.min() < 1.25:
        return []
    return [(float(t),round(float(st),2)) for t,st in zip(grid,curve)]


def sustained_reduction(curve, center, target):
    """Use one mild offset only for a sustained high register, never individual syllables."""
    from statistics import median
    if not curve or not center or not target:
        return 0.
    drift = 12 * math.log2(center/target)
    if not 2. <= drift <= 8.:
        return 0.
    return round(min(1.5, .7 * (drift - .5), -median(s for _,s in curve)), 2)


def process(samples, rate, reduction, ffmpeg, runner):
    import numpy as np
    # Rapid Rubber Band parameter updates made speech sound hollow. Preserve
    # the model's contour with a fixed rate, compensating the duration once.
    shifted = round(rate * 2**(-reduction/12))
    filters = 'asetrate=%d,aresample=%d,atempo=%.8f' % (shifted, rate, rate/shifted)
    fmt = ['-ar',str(rate),'-ac','1','-f','f32le']
    data = runner([ffmpeg,'-nostdin','-loglevel','error','-filter_threads','1',*fmt,'-i','pipe:0',
                   '-af',filters,*fmt,'pipe:1'],timeout=8,input_data=samples.astype('<f4').tobytes())
    out = np.frombuffer(data,dtype='<f4')
    if abs(len(out)-len(samples))>rate*.04 or not np.isfinite(out).all():
        return None
    if len(out)>len(samples) and np.max(np.abs(out[len(samples):]))>.04*np.max(np.abs(out)):
        return None  # Never cut a voiced tail to hide a timing change.
    out = np.pad(out[:len(samples)],(0,max(0,len(samples)-len(out))))
    scale = math.sqrt(float(np.sum(samples*samples))/max(1e-16,float(np.sum(out*out))))
    if not .65 < scale < 1.55:
        return None
    return out * min(scale,.98/max(1e-8,float(np.max(np.abs(out)))))


def stabilize(path, receipt, *, target, pitch, ffmpeg, runner):
    import soundfile as sf
    import numpy as np
    from .process import Cancelled
    from .resource_budget import ResourceYield
    if not target or receipt.get('singing') or receipt.get('tone_fit'):
        return path,receipt
    try:
        samples,sr = sf.read(str(path),dtype='float32')
        if sr!=48000 or samples.ndim!=1 or not .8<=len(samples)/sr<=18 or not np.isfinite(samples).all():
            return path,receipt
        track=[]
        hz=pitch(samples,sr,track=track)
        burst=high_register_burst(samples,sr,track,hz,target)
        if burst:
            receipt=dict(receipt,pitch_burst=burst)
        if not hz or hz < target*2**(2/12) or float((receipt.get('fit') or {}).get('factor') or 1)>1.10:
            return path,receipt
        curve=envelope(track,len(samples)/sr,hz,target)
        reduction=sustained_reduction(curve,hz,target)
        if not reduction:
            return path,receipt
        out=process(samples,sr,reduction,ffmpeg,runner)
        if out is None:
            return path,receipt
        after_track=[]
        after=pitch(out,sr,track=after_track)
        if not after or abs(math.log2(after/target))>=abs(math.log2(hz/target))-.025:
            return path,receipt
        folder=Path(path).parent
        with tempfile.NamedTemporaryFile(dir=folder,suffix='.wav',delete=False) as f:
            temp=Path(f.name)
        try:
            sf.write(str(temp),out,sr,subtype='FLOAT',format='WAV')
            digest=hashlib.sha256(temp.read_bytes()).hexdigest()
            result=folder/('tone-'+digest+'.wav')
            os.replace(temp,result)
        finally:
            temp.unlink(missing_ok=True)
        updated=dict(receipt,sha256=digest,tone_fit=dict(before_hz=hz,after_hz=after,
            target_hz=round(target,1),max_reduction_st=reduction,method='fixed-rate',
            input_sha256=receipt['sha256']))
        updated.pop('pitch_burst',None)
        burst=high_register_burst(out,sr,after_track,after,target)
        if burst:
            updated['pitch_burst']=burst
        if 'audio' in receipt:updated['audio']=str(result)
        return result,updated
    except (Cancelled,ResourceYield):
        raise
    except (OSError,ValueError,RuntimeError):
        return path,receipt
