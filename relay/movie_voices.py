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
    """Distance, mixing and pitch tracking can mimic a delivery change.

    Require the acoustic event itself. Ordinary lines still have to pass
    the base voice's pitch, level and identity checks in assign().
    """
    if events.get('Whispering', 0) >= .12:
        return 'whisper'
    if max(events.get(k, 0) for k in ('Shout', 'Yell', 'Bellow')) >= .12:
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


def confirmed_base(cue, ident, vector, bank, report, anchor=None, *, consensus=False):
    """A second path for a returning actor with independent line and movie evidence.

    A local diarizer label can cover two actors. Require the individual clip to
    beat all rivals both against the movie embeddings and the clean voice samples.
    Nothing learned from a rescued line is used to admit the next one.
    """
    from .speakers import cosine
    source = cue.get('voice_source') or {}
    local = source.get('local_speaker')
    decision = report.get('speaker_binding_evidence', {}).get('local_decisions', {}).get(local) or {}
    duration = cue['end'] - cue['start']
    if (not vector or not local or duration < .9 or len(cue.get('source_cue_ids') or ()) > 1
            or cue.get('separate_reply') or decision.get('decision') != ident
            or source.get('bind_reason') != decision.get('reason')):
        return None
    if decision.get('reason') == 'bound_existing':
        if (decision.get('best') or 0) < .72 or (decision.get('margin') or 0) < .08:
            return None
    elif decision.get('reason') != 'known_ok' or local != 'KNOWN::'+ident:
        return None
    embeddings, references = {}, {}
    for key, row in bank.known.items():
        if row.get('embedding_space') != bank.known[ident].get('embedding_space'):
            continue
        identity = row.get('embedding')
        if identity and len(identity) == len(vector):
            embeddings[key] = cosine(vector, identity)
        samples = [v for v in row.get('reference_vectors') or () if len(v) == len(vector)]
        if key == ident and anchor:
            samples.append(anchor)
        if samples:
            references[key] = max(cosine(vector, v) for v in samples)
    identity = embeddings.pop(ident, -1.)
    voice = references.pop(ident, -1.)
    if consensus and embeddings and not references and decision.get('reason') == 'bound_existing':
        from .scene_consensus import frozen_match
        return frozen_match(cue, ident, vector, bank.known, decision)
    if not embeddings or not references:
        return None  # No independent runner-up for this secondary admission.
    margin = identity - max(embeddings.values())
    lead = voice - max(references.values())
    if not all(math.isfinite(x) for x in (identity, voice, margin, lead)):
        return None
    if duration < 1.5:
        ok = identity >= .55 and margin >= .16 and voice >= .57 and lead >= .18
    else:
        ok = (identity >= .60 and margin >= .12 and voice >= .48 and lead >= .15
              or identity >= .60 and margin >= .03 and voice >= .60 and lead >= .2)
    if ok:
        return dict(identity=round(identity, 3), margin=round(margin, 3),
                    reference=round(voice, 3), lead=round(lead, 3))
    return None


def _paired_base(parts, items, ident, known, probe, minimum, limit):
    """Two bounded solo cuts, each corroborated by the same third line.

    Never count padding or the reference builder's separator toward the
    speech minimum. Both contributors must win against competing voices.
    """
    from itertools import combinations
    from .speakers import cosine
    for (a, fa, raw), (b, fb, label) in combinations(parts, 2):
        seconds = sum(c['speech_end']-c['speech_start'] for c in (a,b))
        local = a['voice_source'].get('local_speaker')
        if (not fa.get("hz") or not fb.get("hz") or not local or local != b['voice_source'].get('local_speaker') or raw != label
                or not minimum <= seconds <= limit-.36
                or max(a['speech_start'], b['speech_start'])-min(a['speech_end'], b['speech_end']) < .12
                or (a['start'] < b['end'] and b['start'] < a['end'])
                or abs(distance(fa['hz'], fb['hz'])) > 5 or abs(fa['db']-fb['db']) > 5):
            continue
        for c, fc, events, other in items:
            if (not fc.get('hz') or other != raw or local != c['voice_source'].get('local_speaker')
                    or c.get('separate_reply') or c['end']-c['start'] < 1.5
                    or len(c.get('source_cue_ids') or ()) > 1 or events.get('Speech', 0) < .45
                    or any(c['start'] < line['end'] and c['end'] > line['start'] for line in (a,b))
                    or any(abs(distance(fc['hz'], f['hz'])) > 3 or abs(fc['db']-f['db']) > 5
                           for f in (fa,fb))):
                continue
            x, y, peer = probe(a), probe(b), probe(c)
            if (x and y and peer and cosine(x,y) >= .72
                    and all(cosine(v,peer) >= .62
                            and reference_match(ident, v, known, short=False, anchor=peer)
                            and reference_match(ident, peer, known, short=False, anchor=v)
                            for v in (x,y))
                    and reference_match(ident, x, known, short=True, anchor=y)
                    and reference_match(ident, y, known, short=True, anchor=x)):
                return a, b, fa, raw
    return None


def _split_events(cue, evidence, turns, report, ident, raw):
    """Recover event labels for one exact piece of an isolated ASR utterance.

    Boundary splits deliberately replace the cue ID. The original event
    classification may exclude a child, but cannot establish its identity.
    """
    source = cue['voice_source']
    binding = report.get('speaker_binding_evidence', {}).get('local_decisions', {}).get(source.get('local_speaker')) or {}
    if (binding.get('decision') != ident or binding.get('reason') != source.get('bind_reason')
            or binding.get('reason') not in ('known_ok', 'bound_existing')):
        return None
    return parent_events(cue, evidence, turns, report, raw)


def parent_events(cue, evidence, turns, report, raw, *, prefix_guard=None):
    """Events of the one solo utterance a boundary split was cut from. Says nothing about the actor.

    With ``prefix_guard`` another speaker may follow in the rest of the parent.
    The cue must then open the parent, and be solo until that many seconds
    after the split. Such events can only exclude the cue.
    """
    from .actor_reference import excerpt_solo_label
    local = cue['voice_source'].get('local_speaker')
    if (not raw or not local or cue.get('language') not in ('ru', 'rus')
            or cue.get('split_reason') not in ('window_clause', 'prepared_prefix', 'committed_prefix')
            or cue.get('source_cue_ids') or cue['id'] in evidence or cue.get('separate_reply')
            or cue.get('basis') != 'audio' or cue.get('caption_index') is not None):
        return None
    parents = [row for row in report.get('dialogue_raw_cues') or () if row['id'] == cue['split_parent']]
    if len(parents) != 1:
        return None
    parent = parents[0]
    if (parent.get('speaker') != local or parent.get('basis') != 'audio'
            or parent.get('language') != cue['language'] or parent.get('caption_index') is not None
            or (parent.get('probability') or 0) < .7
            or any(parent.get(k) for k in ('singing', 'unclear', 'nonverbal', 'overlapped', 'overlap_relaxed',
                                          'turn_overlap', 'overlap_intervals', 'caption_fallback', 'isolated_reply',
                                          'separate_reply', 'source_cue_ids'))):
        return None
    words, original = cue.get('words'), parent.get('words')
    span = solo = parent['start'], parent['end']
    if prefix_guard is not None:
        if not words or not original or words != original[:len(words)] or abs(cue['start']-span[0]) > .001:
            return None
        solo = cue['start'], cue['end']+prefix_guard
    if (not words or not original or len(words) >= len(original)
            or words not in (original[:len(words)], original[-len(words):])
            or cue['start'] != words[0]['start'] or cue['end'] != words[-1]['end']
            or not span[0] <= cue['start'] < cue['end'] <= span[1]
            or excerpt_solo_label(turns, solo, solo) != raw):
        return None
    events = classify(parent, evidence)
    if (not events or not all(math.isfinite(v) for v in events.values()) or events.get('Speech', 0) < .4
            or any(events.get(k, 0) >= .06 for k in ('Whispering', 'Shout', 'Yell', 'Bellow', 'Screaming'))):
        return None
    return events


def _saved_match(cue, ident, report):
    if cue.get('split_parent'):
        parents = [c for c in report.get('dialogue_raw_cues') or () if c['id'] == cue['split_parent']]
        if len(parents) != 1:
            return False
        cue = parents[0]
    rows = [r for r in report.get('speaker_evidence') or ()
            if (r.get('start'),r.get('end')) == (cue['start'],cue['end'])]
    if len(rows) != 1:
        return False
    r = rows[0]
    scores = r.get('candidates') or []
    return (r.get('resolved') and r.get('basis') == 'saved-actor-reference'
            and r.get('speaker') == 'KNOWN::'+ident and scores and scores[0][1] == ident
            and .70 <= scores[0][0] <= 1.00001
            and all(scores[0][0]-s >= .18 for s,_ in scores[1:]))


def _solo_continuation(cue, ident, raw, events, vector, known, report, all_cues, turns):
    """Corroborate a single frozen sample before other actors have clean samples.

    A KNOWN binding's 1.0 score is for the stored reference itself. Use the
    actual utterance comparison instead. For a diarizer-only line require
    both immediate neighbours to have independently matched the same actor.
    Never use a recovered assignment as evidence.
    """
    from .actor_reference import excerpt_solo_label
    from .scene_consensus import comparisons, unit
    row = known.get(ident, {})
    voice = row.get('voice') or {}
    spans = voice.get('source_intervals') or []
    digest = voice.get('reference_sha256')
    refs = row.get('reference_vectors') or []
    src = cue['voice_source']
    local = src.get('local_speaker')
    decisions = report.get('speaker_binding_evidence', {}).get('local_decisions', {})
    binding = decisions.get(local) or {}
    raw_binding = decisions.get(raw) or {}
    if (not raw or not local or not vector or cue.get('basis') != 'audio'
            or cue.get('language') not in ('ru','rus') or cue.get('caption_index') is not None
            or cue.get('separate_reply') or len(cue.get('source_cue_ids') or ()) > 1
            or cue['end']-cue['start'] < 2 or events.get('Speech',0) < .60
            or not all(math.isfinite(v) for v in events.values())
            or any(events.get(k,0) >= .035 for k in ('Whispering','Shout','Yell','Bellow','Screaming'))
            or binding.get('decision') != ident or binding.get('reason') != src.get('bind_reason')
            or raw_binding.get('decision') != ident or raw_binding.get('reason') != 'bound_existing'
            or not (raw_binding.get('best') or 0) >= .75 or not (raw_binding.get('margin') or 0) >= .25
            or not digest or digest != row.get('reference_vectors_sha256')
            or row.get('reference_vectors_space') != row.get('embedding_space')
            or row.get('reference_vectors_version') != 4 or len(refs) < 3 or len(spans) != 1
            or any(key != ident and value.get('reference_vectors') for key,value in known.items())
            or any(c['id'] != cue['id'] and c['start'] < cue['end'] and c['end'] > cue['start']
                   for c in all_cues)):
        return None
    span = spans[0]
    if (not isinstance(span,(tuple,list)) or len(span) != 2
            or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in span)
            or not span[0]+3 <= span[1] <= cue['start']):
        return None
    anchor, rivals = comparisons(known, ident)
    v = unit(vector)
    samples = [unit(x) for x in refs]
    if (v is None or anchor is None or len(v) != len(anchor)
            or any(x is None or len(x) != len(v) for x in samples)):
        return None
    identity = float(v@anchor)
    full = float(v@samples[0])
    portions = sorted((float(v@x) for x in samples[1:]), reverse=True)
    if any(float(v@x) > min(identity,full)-.25 for x in rivals):
        return None

    if binding.get('reason') == 'known_ok':
        if (local != 'KNOWN::'+ident or not _saved_match(cue, ident, report)
                or identity < .72 or full < .65 or portions[1] < .55):
            return None
        support = 'saved_utterance'
    elif binding.get('reason') == 'bound_existing':
        if (local != raw or cue.get('split_parent') or not (binding.get('best') or 0) >= .80
                or identity < .65 or full < .57 or portions[1] < .52):
            return None
        index = next((i for i,c in enumerate(all_cues) if c['id'] == cue['id']), None)
        if not index or index+1 >= len(all_cues):
            return None
        left, right = all_cues[index-1], all_cues[index+1]
        extent = left['start'], right['end']
        if (not 0 <= cue['start']-left['end'] <= .5 or not 0 <= right['start']-cue['end'] <= .5
                or excerpt_solo_label(turns,extent,extent) != raw
                or any(c.get('separate_reply') or c.get('split_parent') or c['end']-c['start'] < 2
                       or len(c.get('source_cue_ids') or ()) > 1 or not _saved_match(c, ident, report)
                       for c in (left,right))):
            return None
        support = 'saved_neighbours'
    else:
        return None
    return dict(identity=round(identity,3), reference=round(full,3), corroboration=support)


def continued_run(rows, ident, known, report, all_cues, turns, reference_hz):
    """Keep a frozen voice through consecutive lines when the audio itself agrees.

    Rows carry vectors already measured by assign(). At least two lines must
    have matched the frozen sample on their own. Every other line must beat
    all known rivals and match each of those lines. One disputed line rejects
    the run, since a shared label may then cover two actors. A recovered line
    is never evidence, and a pitch difference is refused, not corrected.
    """
    from .scene_consensus import comparisons, unit
    row = known.get(ident, {})
    voice = row.get('voice') or {}
    spans = voice.get('source_intervals') or []
    digest = voice.get('reference_sha256')
    refs = row.get('reference_vectors') or []
    anchor, rivals = comparisons(known, ident)
    if (not rivals or not refs or not spans or not digest or digest != row.get('reference_vectors_sha256')
            or row.get('reference_vectors_space') != row.get('embedding_space')
            or row.get('reference_vectors_version') != 4
            or any(not isinstance(s,(tuple,list)) or len(s) != 2
                   or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in s) for s in spans)):
        return {}
    sample = unit(refs[0])
    if sample is None or len(sample) != len(anchor):
        return {}
    decisions = report.get('speaker_binding_evidence', {}).get('local_decisions', {})
    eligible = {}
    for c, f, ev, raw, vector, direct in rows:
        src = c['voice_source']
        local = src.get('local_speaker')
        binding = decisions.get(local) or {}
        bound = (binding.get('reason') == 'bound_existing' and (binding.get('best') or 0) >= .72
                 and (binding.get('margin') or 0) >= .08
                 or binding.get('reason') == 'known_ok' and local == 'KNOWN::'+ident)
        v = unit(vector)
        if (not raw or not bound or binding.get('decision') != ident or binding.get('reason') != src.get('bind_reason')
                or v is None or len(v) != len(anchor) or not f.get('hz') or c['end']-c['start'] < 1.2
                or c.get('separate_reply') or c.get('split_parent') or len(c.get('source_cue_ids') or ()) > 1
                or not ev.get('Speech',0) >= .4
                or any(not ev.get(k,0) < .035 for k in ('Whispering','Shout','Yell','Bellow','Screaming'))):
            continue
        eligible[c['id']] = c, f, raw, v, direct
    runs, run = [], []
    for c in sorted(all_cues, key=lambda x:x['start']):
        item = eligible.get(c['id'])
        if item is None:
            run = []  # An unverified line or a reply ends the run.
        elif run and run[-1][2] == item[2] and -.001 <= c['start']-run[-1][0]['end'] <= 1.6:
            run.append(item)
        else:
            run = [item]
            runs.append(run)
    accepted = {}
    for run in runs:
        direct = [item for item in run if item[4]]
        a, b = run[0][0]['start'], run[-1][0]['end']
        ids = {item[0]['id'] for item in run}
        if (len(direct) < 2 or len(direct) == len(run) or b-a > 20 or any(s[1] > a for s in spans)
                or any(t['speaker'] != run[0][2] and t['start'] < b and t['end'] > a for t in turns)
                or any(c['id'] not in ids and c['start'] < b and c['end'] > a for c in all_cues)):
            continue
        proofs = {}
        for c, f, _, v, matched in run:
            if matched:
                continue
            identity, full = float(v@anchor), float(v@sample)
            runner = max(float(v@x) for x in rivals)
            support = min(float(v@item[3]) for item in direct)
            floor, lead = (.57, .18) if c['end']-c['start'] < 1.5 else (.50, .15)
            if (not (identity >= .65 and identity-runner >= .20 and full >= floor and full-runner >= lead
                     and support >= .62 and support-runner >= .15)
                    or any(abs(distance(f['hz'], hz)) > 3 for hz in (reference_hz, *(item[1]['hz'] for item in direct)))
                    or any(abs(f['db']-item[1]['db']) > 6 for item in direct)):
                break
            proofs[c['id']] = dict(identity=round(identity,3), margin=round(identity-runner,3),
                                   reference=round(full,3), support=round(support,3),
                                   corroboration='matched_run', matched_cue_ids=[item[0]['id'] for item in direct])
        else:
            accepted.update(proofs)
    return accepted


def assign(cues, bank, evidence, turns, speech, rate, origin, pitch, probe, report, minimum, limit, *,
           all_cues=None, review=False, consensus=False):
    """Select a clean base or delivery from one source. Return eligible cuts for admission."""
    import soundfile as sf
    from .speakers import cosine
    from .actor_reference import excerpt_solo_label
    from .dialogue_units import non_english_source
    groups, cuts, audit = defaultdict(list), {}, {}
    split_reviews = set()
    trimmed = {}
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
        if (events is None and cue.get('split_parent')
                and (review or (consensus and src.get('bind_reason') == 'known_ok' and b-a >= 2
                                and len(split_reviews) < 2 and _saved_match(cue, ident, report)))
                and (stored_voice(bank.known, ident) or {}).get('reference')):
            events = _split_events(cue, evidence, turns, report, ident, raw)
            if events:
                split_reviews.add(cue['id'])
        if not raw and events and consensus:
            # Disagreement at an edge cannot supply a seed. Only re-use a
            # corroborated voice if both the admitted solo excerpt and the
            # full clip independently support it.
            span = (cue.get('line_reference') or {}).get('source_interval')
            if span and a<=span[0]<span[1]<=b and span[1]-span[0]>=max(2.,.8*(b-a)):
                label=excerpt_solo_label(turns,span,span)
                if label and label==src.get('local_speaker'):
                    trimmed[cue['id']]=(cue,ident,span,events)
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
            if not baseline or baseline['clipped'] or not baseline['hz']:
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
            if mode == 'base' and (delta is None or abs(delta) > (7 if base.get('reference') else 5) or abs(info['db']-baseline['db']) > 9):
                continue
            buckets[mode].append((cue, info, events, raw))
        for mode in ('base', 'whisper', 'yell'):
            items = buckets[mode]
            if not items or (mode != 'base' and not base.get('reference')):
                continue
            key = ident if mode == 'base' else ident+'-'+mode
            sample = stored_voice(bank.known, key)
            seed, partner, anchor, raw_seed = None, None, baseline, None
            agreement = set()
            if sample and sample.get('reference'):
                if mode != 'base':
                    try:
                        samples, sr = sf.read(sample['reference'], dtype='float32')
                        anchor = measure(samples, sr, pitch)
                    except (OSError, RuntimeError):
                        continue
                    if not anchor or anchor['clipped']:
                        continue
            else:
                eligible, parts = [], []
                for c, f, events, raw in items:
                    a, b = c.get('speech_start'), c.get('speech_end')
                    if (a is None or b is None or not min(1.5, minimum) <= b-a <= limit-.12
                            or (mode == 'base' and events.get('Speech',0) < .45)
                            or (mode == 'base' and not -40 <= f['db'] <= -11)
                            or any(other['id'] != c['id'] and other['start'] < b+.06 and other['end'] > a-.06
                                   for other in (all_cues or cues))
                            or any(t['speaker'] != raw and t['start'] < b+.06 and t['end'] > a-.06 for t in turns)):
                        continue
                    if mode == 'base' and max(events.get(k,0) for k in
                            ('Whispering','Shout','Yell','Bellow','Screaming')) >= .035:
                        continue
                    if b-a >= minimum:
                        eligible.append((c,f,raw))
                    elif (mode == 'base' and not base.get('reference') and not c.get('separate_reply')
                          and len(items) >= 3 and len(parts) < 4 and a >= origin and b <= origin+len(speech)/rate
                          and c['end']-c['start'] >= 1.5 and len(c.get('source_cue_ids') or ()) <= 1):
                        from .voice_integrity import narrow, profile
                        quality = profile(speech[round((a-origin)*rate):round((b-origin)*rate)], rate)
                        if quality and not narrow(quality):
                            parts.append((c,f,raw))
                eligible.sort(key=lambda row: (
                    abs(distance(row[1]['hz'], baseline['hz']) or 0) + abs(row[1]['db']-baseline['db'])/4,
                    -min(row[0]['end']-row[0]['start'], 5)))
                if mode != 'base':
                    labels = ('Whispering',) if mode == 'whisper' else ('Shout', 'Yell', 'Bellow')
                    confidence = {c['id']:max(ev.get(k, 0) for k in labels) for c, _, ev, _ in items}
                    eligible.sort(key=lambda row: -confidence[row[0]['id']])
                probes = 0
                for candidate, features, raw in eligible:
                    if probes >= 3:
                        break
                    # Do not turn a narrow, telephone-like line into the
                    # persistent voice of the actor for the rest of the film.
                    from .voice_integrity import narrow, profile
                    lo = max(0, round((candidate['speech_start']-origin)*rate))
                    hi = round((candidate['speech_end']-origin)*rate)
                    if narrow(profile(speech[lo:hi], rate)):
                        continue
                    probes += 1
                    vector = probe(candidate)
                    if not vector:
                        continue
                    if not base.get('reference'):
                        # Never freeze an actor from one possibly atypical line.
                        # Corroborate it on independent speech in the same register.
                        support = [(c,abs(distance(f['hz'],features['hz'])))
                                   for c,f,ev,label in items if label == raw and c is not candidate
                                   and (c['end'] <= candidate['start'] or c['start'] >= candidate['end'])
                                   and c['end']-c['start'] >= 1.2 and ev.get('Speech',0) >= .45
                                   and abs(f['db']-features['db']) <= 5
                                   and abs(distance(f['hz'], features['hz'])) <= 3.5]
                        support.sort(key=lambda pair: pair[1] > 3)
                        # Extra range requires long independent speech and a stronger voice match.
                        if not any((gap <= 3 or (len(items) >= 3 and c['end']-c['start'] >= 3
                                                and candidate['end']-candidate['start'] >= 3))
                                   and (peer := probe(c)) and cosine(vector, peer) >= (.60 if gap <= 3 else .65)
                                   and reference_match(ident, vector, bank.known, short=False, anchor=peer)
                                   for c,gap in support[:3]):
                            continue
                    elif not reference_match(ident, vector, bank.known, short=False):
                        continue
                    seed, anchor, raw_seed = candidate, features, raw
                    cuts[key] = [seed]
                    break
                if not eligible and len(parts) >= 2:
                    pair = _paired_base(parts, items, ident, bank.known, probe, minimum, limit)
                    if pair:
                        seed, partner, anchor, raw_seed = pair
                        cuts[key] = [seed, partner]
                if seed is None and mode=='base' and consensus and not base.get('reference') and len(items)>=3:
                    from .scene_consensus import confirmed_group
                    group=confirmed_group(items,ident,bank.known,probe,minimum,limit,speech,rate,origin,all_cues or cues,turns)
                    if group:
                        seed,partner,anchor,raw_seed,agreement=group
                        cuts[key]=[seed,partner]
                if seed is None:
                    continue
            # A reviewed child must win its own probe. It cannot contribute
            # evidence to a run, seed a voice or borrow a sibling's score.
            peers = [row for row in items if row[0]['id'] not in split_reviews]
            supported = (supported_run(peers, ident, bank, probe, report, all_cues or cues)
                         if mode=='base' and seed is None and len(peers)>=3 else set())
            measured = []
            for cue, info, events, raw in items:
                short = cue['end'] - cue['start'] < 1.5
                gap = distance(info['hz'], anchor['hz'])
                proof = None
                if cue is not seed and cue is not partner and cue['id'] not in agreement:
                    if seed is not None and raw != raw_seed:
                        continue
                    normal = gap is None or abs(gap) <= (3 if short else 5)
                    if not normal and (mode != 'base' or abs(gap) > (4 if short else 7)):
                        continue
                    seed_vector = probe(seed) if seed is not None else None
                    vector = probe(cue) if cue['id'] not in supported else None
                    matched = (cue['id'] in supported or
                               (reference_match(ident, vector, bank.known, short=short, anchor=seed_vector)
                                and (seed is None or cosine(vector, seed_vector) >= (.72 if short else .62))))
                    if cue['id'] in split_reviews and not matched:
                        continue
                    if mode == 'base' and consensus and seed is None and normal and vector:
                        measured.append((cue, info, events, raw, vector, matched))
                    strict_child = cue['id'] in split_reviews and not review
                    if strict_child or not (normal and matched):
                        if (mode != 'base' or events.get('Speech', 0) < .4
                                or any(events.get(k, 0) >= .06 for k in
                                       ('Whispering','Shout','Yell','Bellow','Screaming'))):
                            continue
                        if not strict_child:
                            proof = confirmed_base(cue, ident, vector or probe(cue), bank, report, seed_vector, consensus=consensus and seed is None)
                        if (not proof and consensus and seed is None
                                and (not cue.get('split_parent') or cue['id'] in split_reviews)):
                            proof = _solo_continuation(cue, ident, raw, events, vector, bank.known,
                                                       report, all_cues or cues, turns)
                        if not proof:
                            continue
                cue['speaker'] = key
                cue['voice_source'].update(mode='bank', delivery=mode, line_reason=None,
                                            reference_pitch=anchor['hz'])
                audit[cue['id']] = dict(actor=ident, delivery=mode, sample=key,
                                         source_hz=info['hz'], reference_hz=anchor['hz'],
                                         origin='current' if seed else 'frozen', supported_run=cue['id'] in supported)
                if cue['id'] in agreement:
                    audit[cue['id']]['independent_group_match'] = True
                if proof:
                    audit[cue['id']]['confirmed_base'] = proof
                if cue['id'] in split_reviews:
                    audit[cue['id']]['event_parent'] = cue['split_parent']
                if partner is not None:
                    audit[cue['id']]['base_cue_ids'] = [seed['id'], partner['id']]
            continued = (continued_run(measured, ident, bank.known, report, all_cues or cues, turns, anchor['hz'])
                         if len(measured) >= 3 else {})
            for cue, info, *_ in measured:
                if cue['id'] not in continued or cue['id'] in audit:
                    continue
                cue['speaker'] = key
                cue['voice_source'].update(mode='bank', delivery=mode, line_reason=None,
                                            reference_pitch=anchor['hz'])
                audit[cue['id']] = dict(actor=ident, delivery=mode, sample=key,
                                         source_hz=info['hz'], reference_hz=anchor['hz'],
                                         origin='frozen', supported_run=False,
                                         confirmed_base=continued[cue['id']])
    if trimmed and audit:
        from .scene_consensus import verify_trimmed
        for cid,(cue,ident,span,events) in trimmed.items():
            if ident not in cuts or len(cuts[ident])!=2:
                continue
            first=cuts[ident][0]
            if (not audit.get(first['id'],{}).get('independent_group_match')
                    or cue['voice_source']['local_speaker']!=first['voice_source']['local_speaker']):
                continue
            hz=audit[first['id']]['reference_hz']
            info=measure(speech[round((span[0]-origin)*rate):round((span[1]-origin)*rate)],rate,pitch)
            if not info or not info['hz'] or info['clipped'] or abs(distance(info['hz'],hz))>3:
                continue
            if verify_trimmed(cue,span,ident,events,cuts[ident],bank.known,probe):
                cue['speaker']=ident
                cue['voice_source'].update(mode='bank',delivery='base',line_reason=None,reference_pitch=hz)
                audit[cid]=dict(actor=ident,delivery='base',sample=ident,reference_hz=hz,source_hz=info['hz'],
                                origin='current',verified_trimmed_span=span)
    if audit:
        if review:
            report.setdefault('movie_voices', {}).update(audit)
        else:
            report['movie_voices'] = audit
    return cuts


def mark_replies(cues, evidence, probe, can_clone):
    """Do not put an acoustically different question inside the preceding actor's prompt."""
    from .speakers import cosine
    from .dialogue_units import non_english_source
    if not evidence:
        return
    for left, right in zip(cues, cues[1:]):
        gap = right['start']-left['end']
        # A question and a short answer can be mistaken for one sentence.
        # Require a pause and two independent acoustic differences before
        # splitting an unfinished fragment without punctuation.
        pitch_gap = distance(left.get('f0_median_hz'), right.get('f0_median_hz'))
        exchange = (.6 < gap <= 1.4 and pitch_gap is not None and abs(pitch_gap) >= 5
                    and .5 <= left['end']-left['start'] <= 2.5
                    and .5 <= right['end']-right['start'] <= 2.5)
        ordinary = (left['text'].rstrip().endswith(('.', '!','…')) and -.001 <= gap <= .6
                    and left['end']-left['start'] >= 1 and .7 <= right['end']-right['start'] <= 2.5)
        answer = (left['text'].rstrip().endswith('?') and -.001 <= gap <= 1.4
                  and left['end']-left['start'] >= .5 and .5 <= right['end']-right['start'] <= 2.5)
        if (not left.get('speaker') or right.get('speaker')
                or not (answer or ((ordinary or exchange) and right['text'].rstrip().endswith('?')))
                or not non_english_source(left.get('language')) or left.get('language') != right.get('language')
                or any(c.get(k) for c in (left,right) for k in
                       ('unclear','singing','nonverbal','overlapped','turn_overlap','caption','overlap_intervals'))
                or any((c.get('probability') or 0) < .7 or (classify(c,evidence) or {}).get('Speech',0)<.3
                       for c in (left,right))):
            continue
        a,b = probe(left),probe(right)
        if (a and b and cosine(a,b) < (.25 if exchange or answer else .30)
                and (exchange or can_clone(left)) and (answer or can_clone(right))):
            right['separate_reply'] = True


def supported_run(items, ident, bank, probe, report, all_cues):
    """Extend an independently verified base only across corroborated speech.
    Require agreement with both the fixed movie reference and the actor's
    independent embedding. A leave-one-out test prevents self-confirmation.
    """
    import numpy as np
    from .speakers import cosine
    decisions = report.get('speaker_binding_evidence', {}).get('local_decisions', {})
    positions = {c['id']:i for i,c in enumerate(all_cues)}
    groups = []
    for c, f, ev, raw in sorted(items, key=lambda x:x[0]['start']):
        local = c.get('local_speaker')
        decision = decisions.get(local) or {}
        if (decision.get('decision') != ident or decision.get('reason') != 'bound_existing'
                or (decision.get('best') or 0)<.73 or (decision.get('margin') or 0)<.15
                or c['end']-c['start']<1.2 or ev.get('Speech',0)<.4
                or len(c.get('source_cue_ids') or [])>1 or c.get('separate_reply')):
            continue
        if groups:
            prev, label = groups[-1][-1]
            between = all_cues[positions[prev['id']]+1:positions[c['id']]]
            if (label == raw and prev.get('local_speaker') == local
                    and -.001 <= c['start']-prev['end'] <= (1.6 if between else .4)
                    and (not between or len(between)==1 and between[0].get('separate_reply'))
                    and c['end']-groups[-1][0][0]['start']<=14):
                groups[-1].append((c,raw))
                continue
        groups.append([(c,raw)])
    accepted = set()
    for group in groups:
        if len(group)<3:
            continue
        vectors = [probe(c) for c,_ in group]
        if not all(vectors) or not any(reference_match(ident, v, bank.known, short=False)
                                       for v,(c,_) in zip(vectors,group) if c['end']-c['start']>=1.5):
            continue
        data = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.min(norms)<=0:
            continue
        total = (data / norms).sum(axis=0)
        if not reference_match(ident, total.tolist(), bank.known, short=False):
            continue
        def agrees(vec, floor, margin):
            scores = {k:cosine(vec,row['embedding']) for k,row in bank.known.items()
                      if row.get('embedding') and len(row['embedding'])==len(vec)}
            best = scores.pop(ident, -1.)
            return best>=floor and best>=max(scores.values(),default=-1.)+margin
        if not agrees(total.tolist(), .70, .15):
            continue
        if not all(agrees(v,.44,.12) and cosine(v,(total-u).tolist())>=.5
                   and max(cosine(v,ref) for ref in bank.known[ident]['reference_vectors'])>=.35
                   for v,u in zip(vectors,data/norms)):
            continue
        accepted.update(c['id'] for c,_ in group)
    return accepted
