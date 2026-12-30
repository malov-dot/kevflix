"""Reduce sustained pitch drift in dry, solo E1 speech, before word verification."""
import hashlib
import math
import os
from pathlib import Path
import tempfile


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


def process(samples, rate, curve, ffmpeg, runner):
    import numpy as np
    commands = ';'.join('%.2f rubberband pitch %.6f'%(t,2**(st/12)) for t,st in curve[1:])
    filters = ("asetnsamples=n=%d:p=0,asendcmd=c='%s',"% (rate//50,commands) +
               'rubberband=pitch=%.6f:formant=preserved:pitchq=consistency:transients=mixed'%(2**(curve[0][1]/12)))
    fmt = ['-ar',str(rate),'-ac','1','-f','f32le']
    data = runner([ffmpeg,'-nostdin','-loglevel','error','-filter_threads','1',*fmt,'-i','pipe:0',
                   '-af',filters,*fmt,'pipe:1'],timeout=8,input_data=samples.astype('<f4').tobytes())
    out = np.frombuffer(data,dtype='<f4')
    if abs(len(out)-len(samples))>rate*.04 or not np.isfinite(out).all():
        return None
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
        curve=envelope(track,len(samples)/sr,hz,target)
        if not curve:
            return path,receipt
        out=process(samples,sr,curve,ffmpeg,runner)
        if out is None:
            return path,receipt
        after=pitch(out,sr)
        if not after or abs(math.log2(after/target))>abs(math.log2(hz/target))+.04:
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
            target_hz=round(target,1),max_reduction_st=-min(s for _,s in curve),
            input_sha256=receipt['sha256']))
        if 'audio' in receipt:updated['audio']=str(result)
        return result,updated
    except (Cancelled,ResourceYield):
        raise
    except (OSError,ValueError,RuntimeError):
        return path,receipt
