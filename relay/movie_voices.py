"""Per-movie delivery references for confidently identified YouTube dialogue.

A role is a SpeakerBank identity, never a diarizer label. The base sample
belongs to that identity. Alternate deliveries have their own exact PCM,
source receipts and hashes, but cannot enter the identity search as actors.
"""
from __future__ import annotations

from collections import defaultdict
import math
import re
from statistics import median

VARIANT = re.compile(r'(speaker-[0-9]+)-(whisper|yell)')


def stored_voice(known, ident):
    match = VARIANT.fullmatch(ident)
    if match:
        return known.get(match[1], {}).get('deliveries', {}).get(match[2])
    return known.get(ident, {}).get('voice')


def measure(samples, rate, pitch):
    """Level of active 40 ms frames and robust pitch, before any gain or speed fit."""
    import numpy as np
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 2:
        data = data[:, np.argmax(np.mean(data**2, axis=0))]
    n = round(rate * .04)
    if len(data) < .4*rate or not np.isfinite(data).all():
        return None
    frames = data[:len(data)//n*n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = rms[rms > max(.0005, float(rms.max())*.08)]
    if len(active) < .25*len(frames):
        return None
    return dict(db=round(20*math.log10(float(np.median(active))), 2),
                hz=pitch(data[:6*rate], rate), clipped=bool(np.mean(np.abs(data) >= .999) > .002))


def distance(hz, ref):
    if not hz or not ref:
        return None
    return 12*math.log2(hz/ref)


def delivery(voice, baseline, events):
    """Low volume alone may be distance. Require a second sign of changed delivery."""
    db = voice['db'] - baseline['db']
    delta = distance(voice['hz'], baseline['hz'])
    if events.get('Whispering', 0) >= .12 or (db <= -9 and delta is None and baseline['hz']):
        return 'whisper'
    if (max(events.get(k, 0) for k in ('Shout', 'Yell', 'Bellow')) >= .12
            or (db >= 6 and delta is not None and 2 <= delta <= 8)):
        return 'yell'
    return 'base'


def pitch_target(source_hz, reference_hz):
    """Let the model vary naturally. A noisy source pitch cannot steer an entire octave."""
    delta = distance(source_hz, reference_hz)
    if delta is None:
        return reference_hz or source_hz
    return reference_hz * 2**(max(-2., min(2., delta))/12)


def classify(cue, evidence):
    from .nonverbal import _events_dict, SING_LABELS
    rows = [evidence.get(k) or {} for k in cue.get('source_cue_ids') or [cue['id']]]
    events = [_events_dict(row.get('events'))[0] for row in rows]
    if any(not e or e.get('Music', 0) >= .35 or any(e.get(k, 0) >= .05 for k in SING_LABELS)
           for e in events) or any(row.get('reason') for row in rows):
        return None
    return {k:max(e.get(k, 0) for e in events) for k in set().union(*events)}


def reference_match(ident, probe, known, *, short, anchor=None):
    """Require acoustic support beyond the local label, especially for brief replies."""
    from .speakers import cosine
    if not probe:
        return False
    ranked = []
    for key, value in known.items():
        vectors = list(value.get('reference_vectors') or ())
        if key == ident and anchor:
            vectors.append(anchor)
        if not vectors:
            continue
        ranked.append((max(cosine(probe, v) for v in vectors), key))
    ranked.sort(reverse=True)
    score, margin = (.72, .12) if short else (.60, .08)
    return bool(ranked and ranked[0][1] == ident and ranked[0][0] >= score
                and (len(ranked) == 1 or ranked[0][0]-ranked[1][0] >= margin))


def assign(cues, bank, evidence, turns, speech, rate, origin, pitch, probe, report, minimum, limit, *, all_cues=None):
    """Select a clean base or delivery from one source. Return eligible cuts for admission."""
    import soundfile as sf
    from .speakers import cosine
    from .actor_reference import excerpt_solo_label
    from .dialogue_units import non_english_source
    groups, cuts, audit = defaultdict(list), {}, {}
    for cue in cues:
        src = cue.get('voice_source') or {}
        ident = src.get('bank_ident')
        if (not ident or src.get('mode') != 'line-own' or src.get('line_reason') == 'merged_label'
                or src.get('bind_reason') not in ('bound_existing', 'known_ok', 'new_identity')
                or not non_english_source(cue.get('language')) or (cue.get('probability') or 0) < .7
                or any(cue.get(k) for k in ('singing','unclear','nonverbal','overlapped','overlap_relaxed',
                                            'turn_overlap','overlap_intervals','caption_fallback','isolated_reply'))):
            continue
        a, b = cue['start'], cue['end']
        if b-a < .4 or a < origin or b > origin+len(speech)/rate:
            continue
        raw = excerpt_solo_label(turns, (a,b), (a,b))
        events = classify(cue, evidence)
        if not raw or events is None:
            continue
        info = measure(speech[round((a-origin)*rate):round((b-origin)*rate)], rate, pitch)
        if info and not info['clipped']:
            groups[ident].append((cue, info, events, raw))

    for ident, rows in groups.items():
        base = bank.voice(ident)
        if base.get('reference'):
            try:
                samples, sr = sf.read(base['reference'], dtype='float32')
                baseline = measure(samples, sr, pitch)
            except (OSError, RuntimeError):
                continue
            if not baseline or not baseline['hz']:
                continue
        else:
            pitched = [info for _,info,_,_ in rows if info['hz']]
            if not pitched:
                continue
            baseline = {k:median(f[k] for f in pitched) for k in ('db','hz')}
        buckets = defaultdict(list)
        for cue, info, events, raw in rows:
            mode = delivery(info, baseline, events)
            delta = distance(info['hz'], baseline['hz'])
            if mode == 'base' and (delta is None or abs(delta) > 5 or abs(info['db']-baseline['db']) > 9):
                continue
            buckets[mode].append((cue, info, events, raw))
        for mode in ('base', 'whisper', 'yell'):
            items = buckets[mode]
            if not items or (mode != 'base' and not base.get('reference')):
                continue
            key = ident if mode == 'base' else ident+'-'+mode
            sample = stored_voice(bank.known, key)
            seed, anchor, raw_seed = None, baseline, None
            if sample and sample.get('reference'):
                if mode != 'base':
                    try:
                        samples, sr = sf.read(sample['reference'], dtype='float32')
                        anchor = measure(samples, sr, pitch)
                    except (OSError, RuntimeError):
                        continue
                    if not anchor:
                        continue
            else:
                eligible = []
                for c, f, events, raw in items:
                    a, b = c.get('speech_start'), c.get('speech_end')
                    if (a is None or b is None or not minimum <= b-a <= limit-.12
                            or (mode == 'base' and events.get('Speech',0) < .45)
                            or (mode == 'base' and not -40 <= f['db'] <= -11)
                            or any(other['id'] != c['id'] and other['start'] < b+.06 and other['end'] > a-.06
                                   for other in (all_cues or cues))
                            or any(t['speaker'] != raw and t['start'] < b+.06 and t['end'] > a-.06 for t in turns)):
                        continue
                    if mode == 'base' and max(events.get(k,0) for k in
                            ('Whispering','Shout','Yell','Bellow','Screaming')) >= .035:
                        continue
                    eligible.append((c,f,raw))
                if not eligible:
                    continue
                eligible.sort(key=lambda row: (
                    abs(distance(row[1]['hz'], baseline['hz']) or 0) + abs(row[1]['db']-baseline['db'])/4,
                    -min(row[0]['end']-row[0]['start'], 5)))
                if mode != 'base':
                    labels = ('Whispering',) if mode == 'whisper' else ('Shout', 'Yell', 'Bellow')
                    confidence = {c['id']:max(ev.get(k, 0) for k in labels) for c, _, ev, _ in items}
                    eligible.sort(key=lambda row: -confidence[row[0]['id']])
                for candidate, features, raw in eligible[:3]:
                    vector = probe(candidate)
                    if not vector:
                        continue
                    if not base.get('reference'):
                        # Never freeze an actor from one possibly atypical line.
                        # Corroborate it on independent speech in the same register.
                        support = [c for c,f,ev,label in items if label == raw and c is not candidate
                                   and (c['end'] <= candidate['start'] or c['start'] >= candidate['end'])
                                   and c['end']-c['start'] >= 1.2 and ev.get('Speech',0) >= .45
                                   and abs(f['db']-features['db']) <= 5
                                   and abs(distance(f['hz'], features['hz'])) <= 3]
                        if not any((peer := probe(c)) and cosine(vector, peer) >= .60
                                   and reference_match(ident, vector, bank.known, short=False, anchor=peer)
                                   for c in support[:3]):
                            continue
                    elif not reference_match(ident, vector, bank.known, short=False):
                        continue
                    seed, anchor, raw_seed = candidate, features, raw
                    cuts[key] = [seed]
                    break
                if seed is None:
                    continue
            for cue, info, _, raw in items:
                short = cue['end'] - cue['start'] < 1.5
                gap = distance(info['hz'], anchor['hz'])
                if cue is not seed:
                    if gap is not None and abs(gap) > (3 if short else 5):
                        continue
                    if seed is not None:
                        vector = probe(cue)
                        if (raw != raw_seed or not vector or cosine(vector, probe(seed)) < (.72 if short else .62)
                                or not reference_match(ident, vector, bank.known, short=short, anchor=probe(seed))):
                            continue
                    elif not reference_match(ident, probe(cue), bank.known, short=short):
                        continue
                cue['speaker'] = key
                cue['voice_source'].update(mode='bank', delivery=mode, line_reason=None,
                                            reference_pitch=anchor['hz'])
                audit[cue['id']] = dict(actor=ident, delivery=mode, sample=key,
                                         source_hz=info['hz'], reference_hz=anchor['hz'],
                                         origin='current' if seed else 'frozen')
    if audit:
        report['movie_voices'] = audit
    return cuts
