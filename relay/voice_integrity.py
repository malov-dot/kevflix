"""Check dry cloned speech against its own conditioning sample, before mixing.

CPU only. This detects severe changes in voicing and bandwidth, not speaker
identity. It neither runs a second model nor adjusts the pitch of the voice.
"""
import math

from .dialogue_units import non_english_source


def profile(samples, rate):
    """Gain-independent measurements from up to six seconds of active speech."""
    import numpy as np
    from scipy.signal import resample_poly, butter, sosfilt
    if not 16000 <= rate <= 192000:
        return None
    data = np.asarray(samples[:6*rate], dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if data.ndim != 1 or len(data) < .8*rate or not np.isfinite(data).all():
        return None
    pcm = resample_poly(data, 16000, rate)
    # 40 ms blocks. Ignore room tone, pauses and the quiet ends of words.
    frames = pcm[:len(pcm)//640*640].reshape(-1,640).astype(float)
    frames -= frames.mean(axis=1, keepdims=True)
    energy = np.mean(frames**2, axis=1)
    frames = frames[energy >= max(1.e-7, .05*np.quantile(energy,.9))]
    if len(frames) < 8:
        return None
    power = (abs(np.fft.rfft(frames*np.hanning(640)))**2).mean(axis=0)
    def band(lo, hi):
        return float(10*np.log10(1.e-14 + power[lo//25:hi//25].sum()))
    middle = band(525,2400)
    # Repetition of low harmonics, independent of the note being spoken.
    # 40..235 samples at 16 kHz covers approximately 68..400 Hz.
    # Normalize by the energy shared at each lag, as in a musical pitch
    # detector. Otherwise deep voices score worse simply for longer periods.
    body = sosfilt(butter(3,[65,1950],btype='bandpass',fs=16000,output='sos'),frames)
    ac = np.fft.irfft(abs(np.fft.rfft(body,1024))**2)[:,26:236]
    sums = np.pad(np.cumsum(body**2,axis=1),((0,0),(1,0)))
    lag = np.arange(26,236)
    ac *= 2/(sums[:,640-lag]+sums[:,640,None]-sums[:,lag]+1.e-15)

    def periods(first):
        # Prefer the first strong peak to avoid counting a second cycle.
        region = ac[:,first-26:]
        strength = region.max(axis=1)
        peaks = ((region[:,1:-1] >= region[:,:-2]) & (region[:,1:-1] > region[:,2:])
                 & (region[:,1:-1] >= np.maximum(.65,.90*strength[:,None])))
        return strength, 16000/(first+1+np.argmax(peaks[peaks.any(axis=1)],axis=1))

    # Retain the original lag range for every hard check. The wider search
    # catches sustained high notes which can look like half their true pitch.
    strength, frequencies = periods(40)
    _, wide = periods(26)
    minimum = max(7,len(frames)*.38)
    hz = float(np.median(frequencies)) if len(frequencies) >= minimum else None
    centre, upper = map(float, np.quantile(wide, [.5,.75])) if len(wide) >= minimum else (None,None)
    # A spectral peak at the same frequency provides independent support
    # for a large change. Do not count an isolated harmonic as a new voice.
    fundamental = None
    if hz and 80 <= hz <= 365:
        first = int(round(hz/25))
        lo,hi = max(3,first-1),min(16,first+2)
        peak = lo+int(np.argmax(power[lo:hi]))
        if (abs(peak*25-hz) <= max(14,hz*.08) and power[peak] >= .4*power[3:17].sum()
                and power[peak] > 4*power[max(1,round(first/2))]):
            fundamental = peak*25
    return dict(low=band(75,425)-middle, high=band(4500,7100)-middle,
                pitch=hz,fundamental=fundamental, voiced_fraction=len(wide)/len(frames),
                review_pitch=centre, review_upper=upper,
                regular=float(np.median(strength)), strong=float(np.quantile(strength,.8)),
                weak=float(np.mean(strength < .44)))


def narrow(p):
    # Both ends must be missing. A high voice alone has little bass.
    return bool(p and p['low'] < -16 and p['high'] < -44)


def defect(ref, take):
    if not ref or not take:
        return None
    lost_body = ref['low']-take['low']
    if narrow(take) and lost_body > 12 and ref['high']-take['high'] > 18:
        return 'bandwidth_loss'
    # Distinguish a raspy or muffled clone from an expressive pitch change:
    # require a strongly voiced reference, lost periodicity AND spectral loss.
    if (ref['regular'] > .78 and ref['weak'] <= .25 and take['weak'] >= .30
            and take['regular'] < .55 and ref['regular']-take['regular'] > .32
            and (ref['high']-take['high'] > 8 or lost_body > 10)):
        return 'irregular_spectral_loss'
    # Base delivery only. Do not use apparent octaves as evidence on
    # their own, since a harmonic can be mistaken for the fundamental.
    if ref.get('pitch') and take.get('pitch') and take['regular'] >= .53:
        gap = abs(12*math.log2(take['pitch']/ref['pitch']))
        if (gap>9 and ref.get('fundamental') and take.get('fundamental')
                and min(ref['regular'],take['regular']) >= .76
                and abs(12*math.log2(take['fundamental']/ref['fundamental'])) > 8
                and min(ref['pitch'],take['pitch']) < 180 < max(ref['pitch'],take['pitch'])):
            return 'register_shift'
        if (6 <= gap <= 9 and ref['regular'] >= .68 and ref['strong'] >= .83
                and ref['pitch'] > 230 and take['pitch'] < 200):
            return 'register_shift'
        if ref['regular'] >= .72 and 4.75 <= gap <= 9 and (take['pitch'] > 275 or gap >= 6
                                or (ref['pitch'] >= 190 and take['pitch'] < 160)):
            return 'register_shift'
    if (ref.get('pitch') and not take.get('pitch') and ref['regular'] > .80
            and take['regular'] < .50 and ref['regular']-take['regular'] > .33
            and (take['weak'] >= .35 or take['strong'] < .60)):
        return 'lost_voicing'
    if ref['regular'] < .60 or ref['weak'] > .20:
        return None
    if (take['weak'] >= .57 and take['regular'] < .40 and take['strong'] < .60
            and ref['strong']-take['strong'] > .17):
        return 'lost_voicing'
    if (take['low'] < -16 and lost_body > 11 and take['weak'] >= .30
            and ref['regular']-take['regular'] > .21 and ref['strong']-take['strong'] > .15):
        return 'thin_irregular_voice'
    return None


def retry_voicing(ref, take):
    """A reason to compare a second take, never evidence for suppressing speech."""
    if not ref or not take or not ref.get('review_pitch') or ref['strong'] < .8:
        return False
    # A periodic reference can still have many unvoiced consonants. Require
    # near-total loss in the take, not just an uncertain median.
    if (take['voiced_fraction'] <= .1 and take['weak'] >= .75
            and take['regular'] < .4 and take['strong'] < .5):
        return True
    # A mostly voiced reference can become gravelly for part of a take
    # without losing every pitched frame. Compare independent changes in
    # periodicity, voiced coverage and register before spending another seed.
    if ref['regular'] >= .75 and ref['voiced_fraction'] >= .65:
        coverage_loss = ref['voiced_fraction'] - take['voiced_fraction']
        regularity_loss = ref['regular'] - take['regular']
        pitch = take.get('review_pitch')
        if (take['regular'] < .65 and regularity_loss >= .25 and take['weak'] >= .25
                and (coverage_loss >= .30 or (coverage_loss >= .20 and pitch
                                              and pitch < ref['review_pitch'] * .77))):
            return True
        # The upper quartile must fall too. A single subharmonic or a
        # naturally low source should not trigger a register comparison.
        if (pitch and ref['review_pitch'] >= 190 and pitch < min(185, .67 * ref['review_pitch'])
                and take['review_upper'] < .78 * ref['review_upper']):
            return True
        # Loss of treble alone can just reflect different consonants.
        if (ref['high'] - take['high'] > 14 and take['high'] < -15
                and regularity_loss > .08 and coverage_loss > .08):
            return True
    # Relative lift as well as an absolute high register. A bright original
    # delivery or an isolated high frame should not trigger a retry.
    return bool(take.get('review_pitch') and ref['regular'] >= .6
                and take['review_pitch'] >= max(310, 1.05 * ref['review_pitch'])
                and take['review_upper'] >= max(340, 2**(2.5/12) * ref['review_upper']))


def solo_after_overlap(cue, voice):
    """Only use a proven, trimmed own reference outside every disputed span."""
    if (cue.get('overlap_relaxed') != 'no_second_transcribed_line'
            or not cue.get('overlap_intervals') or not isinstance(voice,dict)):
        return False
    meta=voice.get('line_reference')
    if (not isinstance(meta,dict) or not cue.get('id') or meta.get('cue_id')!=cue['id']
            or voice.get('actor_id')!='line-'+cue['id'] or meta.get('raw_turn') is not None
            or meta.get('transcript_basis')!='reference-only-expanded-or-trimmed'):
        return False
    try:
        a,b=meta['source_interval']
        if (voice.get('source_intervals') != [[a,b]] or not cue['start']<=a<b<=cue['end']
                or b-a < 1. - 1e-7):
            return False
        return all(x<y and (x>=b or y<=a) for x,y in cue['overlap_intervals'])
    except (TypeError,ValueError,KeyError):
        return False


class VoiceCheck:
    """One render window. Cache measurements only, never PCM or actor state."""
    def __init__(self, language):
        self.language = language
        self.profiles = {}
        self.unmeasured = set()

    def read(self, path, digest):
        import soundfile as sf
        key = str(path), digest
        if key not in self.profiles:
            try:
                with sf.SoundFile(str(path)) as audio:
                    sr = audio.samplerate
                    if not 16000 <= sr <= 192000 or audio.channels > 2:
                        self.profiles[key] = None
                        return None
                    if audio.frames > sr*6:
                        import numpy as np
                        parts = []
                        for pos in (0, (audio.frames-2*sr)//2, audio.frames-2*sr):
                            audio.seek(pos)
                            parts.append(audio.read(sr*2,dtype='float32'))
                        data = np.concatenate(parts)
                    else:
                        data = audio.read(dtype='float32')
                    self.profiles[key] = profile(data, sr)
            except (RuntimeError, OSError, ValueError):
                self.profiles[key] = None
        return self.profiles[key]

    def _pair(self, cue, path, receipt):
        if (receipt.get('engine') != 'VoxCPM2/audio.cpp' or receipt.get('canonical_id')
                or receipt.get('singing') or not non_english_source(cue.get('language') or self.language)
                or (cue.get('voice_source') or {}).get('delivery','base') != 'base'
                or any(cue.get(k) for k in ('singing','nonverbal','unclear','overlapped','turn_overlap'))
                or ((cue.get('overlap_intervals') or cue.get('overlap_relaxed'))
                    and not solo_after_overlap(cue,receipt.get('voice')))):
            return None
        voice = receipt.get('voice')
        if not isinstance(voice,dict) or not voice.get('reference') or not path:
            return None
        ref = self.read(voice['reference'], voice.get('reference_sha256'))
        take = self.read(path, receipt.get('sha256')) if ref else None
        return ref, take

    def review(self, cue, path, receipt):
        pair = self._pair(cue, path, receipt)
        return bool(pair and retry_voicing(*pair))

    def issue(self, cue, path, receipt):
        pair = self._pair(cue, path, receipt)
        if not pair:
            return None
        ref, take = pair
        if not ref or not take:
            self.unmeasured.add(cue['id'])
            return None
        return defect(ref,take)

    def measured(self, path, receipt):
        voice = receipt.get('voice')
        if not isinstance(voice,dict):
            return False
        return bool(self.profiles.get((str(voice.get('reference')), voice.get('reference_sha256')))
                    and self.profiles.get((str(path), receipt.get('sha256'))))

    def protect(self, cues, lines, fallback):
        # Also check cached takes and the final PCM after any tempo changes.
        # after_takes expands the existing original-audio protection intervals.
        by_id = {c['id']:c for c in cues}
        for line in lines:
            ident = line['cue']
            reason = self.issue(by_id[ident], line.get('audio'), line)
            if not line.get('canonical_id') and line.get('voice_retry_unsafe'):
                reason = reason or 'no_clear_retry'
            if reason:
                fallback.setdefault(ident, []).append('voice_quality:'+reason)

    def preserve(self, cue, timed, processed):
        """Undo optional filtering if it damaged a previously clear take."""
        if (timed[1].get('sha256') != processed[1].get('sha256')
                and self.issue(cue,*processed) and not self.issue(cue,*timed)
                and self.measured(*timed)):
            return timed[0],dict(timed[1],voice_filter_bypassed=True)
        return processed
