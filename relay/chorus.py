"""Detect scored, repeated vocal phrases when the isolated stem sounds like speech."""
import re
from collections import defaultdict
from statistics import median


def repeat_period(cues):
    # Use word timings because a recognizer can put two verses in one cue,
    # or split an echoed phrase across several cues.
    words = [(re.sub(r'[\W_]', '', (w.get('text') or '').casefold()), float(w['start']))
             for cue in cues for w in cue.get('words') or () if w.get('start') is not None]
    seen, matches = defaultdict(list), []
    for i in range(len(words)-2):
        key = tuple(w for w, _ in words[i:i+3])
        times = [t for _, t in words[i:i+3]]
        if not all(key) or len(set(key)) < 3 or times[-1]-times[0] > 3:
            continue
        for prev in seen[key]:
            lags = [b-a for a,b in zip(prev, times)]
            period = median(lags)
            if 1.5 <= period <= 12 and max(lags)-min(lags) <= .32:
                matches.append((period, prev[0], times[-1], key))
        seen[key].append(times)
    for lag, start, stop, _ in sorted(matches):
        group = [m for m in matches if abs(m[0]-lag) < .18]
        # Overlapping triples from one short repeated sentence are weak evidence.
        if len({m[3] for m in group}) >= 2 and max(m[1] for m in group)-min(m[1] for m in group) >= 1.1:
            return median(m[0] for m in group), min(m[1] for m in group), max(m[2] for m in group)


def scored_repeat(cues, background, rate, origin):
    """The musical backing must beat in time with the repeated words."""
    if background is None or not rate or len(background) < 8*rate:
        return None
    match = repeat_period(cues)
    if not match:
        return None
    import numpy as np
    period, start, stop = match
    # A repeated sentence over a rhythmic score is insufficient. Check that
    # at least five separate vocal entries lock to the same musical meter.
    beat = period / 2
    starts = np.asarray([c['start'] for c in cues])
    nearby = (starts >= start-2*period) & (starts <= stop+2*period)
    if np.count_nonzero(nearby) < 5:
        return None
    phases = np.exp((2j*np.pi/beat)*starts[nearby])
    if abs(phases.mean()) < .72:
        return None
    delta = np.abs(np.angle(phases / phases.mean())) * beat / (2*np.pi)
    locked = set(np.flatnonzero(nearby)[delta <= min(.23, beat*.17)].tolist())
    if len(locked) < 5 or starts[max(locked)]-starts[min(locked)] < 4*beat:
        return None
    left = max(0,round((starts[min(locked)]-origin)*rate))
    right = round((min(cues[max(locked)]['end'],stop+2*period)-origin)*rate)
    # Keep the 10 ms energy blocks on the soundtrack's sample clock. A
    # millisecond of recognition jitter must not move every beat between
    # blocks. Start at the next full block inside the selected phrase.
    step = max(1, round(rate*.01))
    left += (-(round(origin*rate) + left)) % step
    background = background[left:right]
    if len(background) < 2.5*period*rate:
        return None
    x = np.asarray(background, dtype=np.float32).reshape(len(background),-1).mean(1)
    x = x[:len(x)//step*step].reshape(-1,step)
    rise = np.maximum(0, np.diff(np.log1p(500*np.sqrt(np.mean(x*x,axis=1)))))
    rise -= rise.mean()

    def correlation(lag):
        k = round(lag*rate/step)
        return max((float(np.dot(rise[:-n],rise[n:]) /
                    (np.linalg.norm(rise[:-n])*np.linalg.norm(rise[n:])+1.e-9))
                    for n in range(max(1,k-12),min(k+13,len(rise)//2))), default=0.)

    strong, weak = correlation(period), correlation(beat)
    off = median(correlation(beat*f) for f in (.64,.83,1.17,1.36))
    if strong >= .11 and weak >= .10 and (strong+weak)/2 > off+.015:
        # An unusually long sung cue may be followed by a short final
        # fragment. Test its phase independently of the meter estimate.
        nxt = max(locked)+1
        if nxt < len(cues):
            phase = np.exp(2j*np.pi*starts[nxt]/beat)
            if abs(np.angle(phase / phases.mean())) * beat / (2*np.pi) <= min(.3, beat*.2):
                locked.add(nxt)
        return start, stop, locked, period


def metered_stanzas(cues, evidence):
    """Recover a rhymed verse even if the isolated voice was labeled speech.
    Require regular entrances, held vocal tones and near-equal syllable counts.
    The caller independently checks accompaniment for every line.
    """
    for i in range(len(cues)-3):
        rows = cues[i:i+4]
        if any(c.get('unclear') or c.get('language') not in ('ru','rus')
               or not 1.1 <= c['end']-c['start'] <= 4.5 for c in rows):
            continue
        beats = [b['start']-a['start'] for a,b in zip(rows, rows[1:])]
        if not 1.4 <= min(beats) or max(beats)-min(beats) > .18:
            continue
        if any(not .08 <= b['start']-a['end'] <= 1.2 for a,b in zip(rows,rows[1:])):
            continue
        verses = [re.findall('[а-яё]+', c['text'].lower()) for c in rows]
        if any(len(v)<2 for v in verses):
            continue
        syllables = [len(re.findall('[ауоыиэяюёе]', ''.join(v))) for v in verses]
        if min(syllables)<5 or max(syllables)-min(syllables)>1:
            continue
        tails = {v[-1] for v in verses if len(v[-1]) >= 4}
        if not any(sum(t.endswith(w[-3:]) for t in tails)>=3 for w in tails):
            continue
        features = [(evidence.get(c['id']) or {}).get('features') or {} for c in rows]
        if all((f.get('tone_run_s') or 0)>=.28 and (f.get('tone_share') or 0)>=.35 for f in features):
            yield range(i,i+4)
