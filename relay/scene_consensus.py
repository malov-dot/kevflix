"""Establish one admitted movie voice from independently matching solo lines."""

from itertools import combinations
import math


def unit(x):
    import numpy as np
    try:
        v = np.asarray(x, dtype=float)
        if v.ndim != 1 or not v.size or not np.isfinite(v).all():
            return None
        norm = np.linalg.norm(v)
        return v/norm if norm > 1e-7 and math.isfinite(norm) else None
    except (TypeError, ValueError, OverflowError):
        return None


def comparisons(known, ident):
    target = known.get(ident, {})
    space = target.get('embedding_space')
    anchor = unit(target.get('embedding'))
    if not space or anchor is None:
        return None, []
    rivals = []
    for key, data in known.items():
        if key == ident or data.get('embedding_space') != space:
            continue
        refs = data.get('reference_vectors') or []
        if refs and data.get('reference_vectors_space', space) != space:
            return None, []
        for value in [data.get('embedding'), *refs]:
            v = unit(value)
            if v is None or len(v) != len(anchor):
                return None, []
            rivals.append(v.tolist())
    return anchor.tolist(), rivals


def confirmed_group(items, ident, known, probe, minimum, limit, speech, rate, origin, all_cues, turns):
    """Three separated lines must identify one another without casting a vote for themselves.

    Use two of them for the reference. Never use a short or disputed line to
    select the actor, or let a subsequently matched reply confirm another.
    """
    import numpy as np
    from .speakers import cosine
    from .voice_integrity import profile, narrow

    def normal(c, f, ev):
        return (f.get('hz') and -40 <= f['db'] <= -11 and ev.get('Speech',0) >= .4
                and not any(ev.get(k,0) >= .035 for k in
                            ('Whispering','Yell','Shout','Bellow','Screaming'))
                and not any(c.get(k) for k in ('separate_reply','split_parent','isolated_reply'))
                and len(c.get('source_cue_ids') or ()) <= 1)

    def compatible(a,b):
        return (a[3]==b[3] and a[0]['voice_source'].get('local_speaker')==b[0]['voice_source'].get('local_speaker')
                and abs(a[1]['db']-b[1]['db'])<=6
                and abs(12*math.log2(a[1]['hz']/b[1]['hz']))<=4)

    anchor, rivals = comparisons(known, ident)
    if not rivals:
        return None
    def clean(row):
        c,f,ev,raw=row
        a,b=c.get('speech_start'),c.get('speech_end')
        if (not normal(c,f,ev) or not raw or a is None or b is None or b<=a
                or a!=c['start'] or b!=c['end'] or a<origin or b>origin+len(speech)/rate
                or any(c.get(k) for k in ('overlapped','overlap_relaxed','turn_overlap','overlap_intervals'))
                or any(other['id']!=c['id'] and other['start']<b and other['end']>a for other in all_cues)
                or any(t['speaker']!=raw and t['start']<b and t['end']>a for t in turns)):
            return False
        quality=profile(speech[round((a-origin)*rate):round((b-origin)*rate)],rate)
        return bool(quality and not narrow(quality))
    eligible=[]
    for row in items:
        c,f,ev,raw=row
        a,b=c.get('speech_start'),c.get('speech_end')
        if (not normal(c,f,ev) or not raw or not c['voice_source'].get('local_speaker')
                or a is None or b is None or not 1.5 <= b-a <= limit-.12
                or a<origin or b>origin+len(speech)/rate
                or any(other['id']!=c['id'] and other['start']<b+.06 and other['end']>a-.06
                       for other in all_cues)
                or any(t['speaker']!=raw and t['start']<b+.06 and t['end']>a-.06 for t in turns)):
            continue
        if clean(row):
            eligible.append(row)
    if len(eligible)<3:
        return None
    scores={}
    def vector(row):
        c=row[0]
        key = (c['start'],c['end'])
        if key not in scores:
            scores[key]=unit(probe(c))
        return scores[key]
    def margin(v,score):
        return score-max(cosine(v.tolist(), x) for x in rivals)
    # Select the strongest three-way agreement, not the longest utterance.
    best=None
    for trio in combinations(eligible[:8],3):
        if not all(compatible(a,b) and max(a[0]['start'],b[0]['start'])-min(a[0]['end'],b[0]['end'])>=.12
                   for a,b in combinations(trio,2)):
            continue
        vs=[vector(row) for row in trio]
        if any(v is None or len(v)!=len(anchor) or cosine(v.tolist(),anchor)<.60
               or margin(v,cosine(v.tolist(),anchor))<.15 for v in vs):
            continue
        if min(float(a@b) for a,b in combinations(vs,2)) < .55:
            continue
        confidence=[]
        for i,v in enumerate(vs):
            other=sum(u for j,u in enumerate(vs) if j!=i)
            score=float(v@other/np.linalg.norm(other))
            if score<.62 or margin(v,score)<.12:
                break
            confidence.append(score)
        if len(confidence)!=3:
            continue
        pairs=[(a,b) for a,b in combinations(trio,2)
               if minimum<=sum(c['speech_end']-c['speech_start'] for c,*_ in (a,b))<=limit-.36]
        if not pairs:
            continue
        if best is None or min(confidence)>best[0]:
            best=min(confidence),trio,max(pairs,key=lambda pair:float(vector(pair[0])@vector(pair[1])))
    if best is None:
        return None
    confidence,trio,pair=best
    center=sum(vector(row) for row in trio)
    center/=np.linalg.norm(center)
    verified={row[0]['id'] for row in trio}
    for row in items:
        c,f,ev,_=row
        if (c['id'] in verified or not normal(c,f,ev) or c['end']-c['start']<.9
                or not all(compatible(row,t) for t in trio) or not clean(row)):
            continue
        v=vector(row)
        if (v is None or len(anchor)!=len(v) or cosine(v.tolist(),anchor)<.60
                or margin(v,cosine(v.tolist(),anchor))<.15):
            continue
        score=float(v@center)
        floor=min(float(v@vector(t)) for t in trio)
        if score>=.55 and margin(v,score)>=.15 and floor>=.40:
            verified.add(c['id'])
        elif c['end']-c['start']<1.5 and score>=.48 and floor>=.37 and margin(v,score)>=.17:
            if margin(v,cosine(v.tolist(),anchor))>=.25:
                verified.add(c['id'])
    return pair[0][0],pair[1][0],pair[0][1],pair[0][3],verified


def verify_trimmed(cue, span, ident, events, pair, known, probe):
    from .speakers import cosine
    anchor, rivals = comparisons(known, ident)
    if (cue['end']-cue['start'] > 6 or not rivals or not span or len(span) != 2 or len(pair) != 2
            or not cue['start'] <= span[0] < span[1] <= cue['end']
            or (cue['start'], cue['end']) == tuple(span)
            or len(cue.get('source_cue_ids') or ()) > 1
            or any(cue.get(k) for k in ('overlapped','overlap_relaxed','overlap','turn_overlap',
                'overlap_intervals','separate_reply','isolated_reply','split_parent','unclear','caption_fallback'))
            or not events.get('Speech',0) >= .5
            or any(not events.get(k,0) < .035 for k in ('Whispering','Shout','Yell','Bellow','Screaming'))):
        return False
    solo = dict(cue,start=span[0],end=span[1],speech_start=span[0],speech_end=span[1])
    vectors = [unit(probe(c)) for c in (cue,solo,*pair)]
    if any(v is None or len(v) != len(anchor) for v in vectors):
        return False
    whole, trimmed, *donors = (v.tolist() for v in vectors)
    if cosine(whole,trimmed)<.88:
        return False
    for v in (whole,trimmed):
        score = cosine(v,anchor)
        if (score < .74 or min(cosine(v,u) for u in donors)<.52
                or any(cosine(v,rival)>score-.2 for rival in rivals)):
            return False
    return True


def frozen_match(cue, ident, vector, known, decision):
    """Require both actual donor clips to beat other actors when only one voice is frozen."""
    row = known.get(ident, {})
    voice = row.get('voice') or {}
    intervals = voice.get('source_intervals') or []
    refs = row.get('reference_vectors') or []
    parts = row.get('reference_vectors_components') or []
    digest = voice.get('reference_sha256')
    if (decision.get('decision') != ident or decision.get('reason') != 'bound_existing'
            or not (decision.get('best') or 0) >= .78 or not (decision.get('margin') or 0) >= .40
            or cue['end']-cue['start'] < .9 or cue.get('split_parent') or cue.get('separate_reply')
            or not digest or digest != row.get('reference_vectors_sha256')
            or not all(isinstance(x,(list,tuple)) for x in (intervals,refs,parts))
            or len(intervals) != 2 or len(refs) < 3 or len(parts) != 2
            or row.get('reference_vectors_space') != row.get('embedding_space')
            or any(k != ident and v.get('reference_vectors') for k,v in known.items())):
        return None
    for i, (span,part) in enumerate(zip(intervals,parts)):
        if (not isinstance(span,(tuple,list)) or len(span) != 2
                or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in span)
                or not span[0] < span[1] <= cue['start']
                or part != dict(interval=span,index=i+1)):
            return None
    if intervals[0][1] > intervals[1][0]:
        return None
    anchor,rivals = comparisons(known,ident)
    v = unit(vector)
    donors = [unit(x) for x in refs[:3]]
    if (not rivals or v is None or len(v) != len(anchor)
            or any(x is None or len(x) != len(v) for x in donors)):
        return None
    runner = max(float(v@x) for x in rivals)
    identity = float(v@anchor)
    full,a,b = [float(v@x) for x in donors]
    if (identity >= .70 and identity-runner >= .40 and full >= .62
            and min(a,b) >= .55 and min(a,b)-runner >= .25):
        return dict(identity=round(identity,3), margin=round(identity-runner,3),
                    reference=round(full,3), donor_scores=[round(a,3),round(b,3)],
                    donor_intervals=intervals)
    return None
