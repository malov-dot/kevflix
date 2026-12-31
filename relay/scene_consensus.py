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


def local_continuity(cues, all_cues, turns, voices, picks, evidence, pitch, similarity):
    """Unknown film ID, but repeated clean solo turns in this one conversation.

    Never write an ambiguous identity into the movie bank. Work only with
    references already admitted for the speaker's own lines in this window.
    """
    from .borrowed_reference import contaminated_reference, DONOR_PITCH_SEMITONES
    from collections import defaultdict
    groups=defaultdict(list)
    occupied=set(picks) | {p['donor']['id'] for p in picks.values()}
    for c in cues:
        src=c.get('voice_source') or {}
        local=c.get('local_speaker')
        if (not local or src.get('local_speaker')!=local or src.get('mode')!='line-own'
                or src.get('bind_reason')!='ambiguous' or src.get('bank_ident')
                or src.get('line_reason')!='every_line_own' or c.get('language') not in ('ru','rus')
                or not 1.5<=c['end']-c['start']<=5. or c['id'] in occupied
                or c.get('speaker')!='line-'+c['id'] or c['speaker'] not in voices
                or any(c.get(k) for k in ('unclear','turn_overlap','overlapped','overlap_intervals',
                        'overlap_relaxed','singing','nonverbal','split_parent','isolated_reply','separate_reply'))):
            continue
        span=(c.get('line_reference') or {}).get('source_interval')
        if (not span or tuple(span)!=(c['start'],c['end']) or contaminated_reference(c,all_cues,turns)):
            continue
        labels={t['speaker'] for t in turns if t['start']<span[1] and t['end']>span[0]}
        ids=c.get('source_cue_ids') or [c['id']]
        if len(labels)!=1 or len(ids)!=1:
            continue
        row=evidence.get(ids[0]) or {}
        ev=row.get('events') or {}
        db=(row.get('features') or {}).get('rms_active_db')
        if (not ev.get('Speech',0)>=.45 or db is None or not -38<=db<=-14 or row.get('reason')
                or any(ev.get(k,0)>=.035 for k in ('Whispering','Shout','Yell','Bellow','Screaming','Singing'))):
            continue
        groups[(local,next(iter(labels)))].append((c,db))
    audit={}
    for (label,raw),items in groups.items():
        if not 3<=len(items)<=7:
            continue
        items.sort(key=lambda item:item[0]['start'])
        if (items[-1][0]['end']-items[0][0]['start']>20 or max(x[1] for x in items)-min(x[1] for x in items)>5
                or any(a[0]['end']>b[0]['start'] for a,b in zip(items,items[1:]))):
            continue
        hz=[pitch(c) for c,_ in items]
        if not all(h and 75<h<350 for h in hz):
            continue
        scores={(i,j):similarity(items[i][0],items[j][0]) for i,j in combinations(range(len(items)),2)}
        if not all(v is not None and .52<=v<=1.00001 for v in scores.values()):
            continue
        # At least three different sources must agree in both timbre and
        # register. A raised final phrase cannot select the reference.
        choices=[]
        for triple in combinations(range(len(items)),3):
            if (12*math.log2(max(hz[t] for t in triple)/min(hz[t] for t in triple))>2
                    or min(scores[p] for p in combinations(triple,2))<.57):
                continue
            for i in triple:
                votes=[v for pair,v in scores.items() if i in pair]
                if (min(votes)>=.55 and max(abs(12*math.log2(h/hz[i])) for h in hz)<=7
                        and items[i][0]['end']-items[i][0]['start']>=2.):
                    choices.append((min(votes),sum(votes),i))
        if not choices:
            continue
        _,_,i=max(choices)
        donor=items[i][0]
        for j,(c,_) in enumerate(items):
            if j==i:
                continue
            gap=max(0.,c['start']-donor['end'],donor['start']-c['end'])
            delta=abs(12*math.log2(hz[j]/hz[i]))
            picks[c['id']]=dict(donor=donor,same_raw_label=True,gap_seconds=round(gap,3),
                pitch_delta=delta,pitch_mismatch=delta>DONOR_PITCH_SEMITONES,label_relation='local-consensus',adjacent=gap<=2,
                borrower_local_speaker=label,donor_local_speaker=label)
            audit[c['id']]=dict(donor=donor['id'],source_hz=hz[j],reference_hz=hz[i],
                minimum_cosine=round(min(scores.values()),3),lines=len(items))
    return audit


RUN_MATCH_LIMIT = 6                # lines per window compared with an agreed scene voice (one new embedding each)


def extend_scene_voice(cues, all_cues, turns, voices, picks, decisions, evidence, pitch, similarity, spare):
    """Carry an agreed scene voice to the other lines of one uninterrupted speaker.

    stabilize_scene only lends to short lines, so longer lines of the same
    monologue still choose a reference each. Require the donor and at least
    two of its existing scene loans to match the line. A line added here never
    counts as evidence, and existing loans are never changed.

    Every line of the run needs the donor's own window label, bound to the
    same actor. A line matched to the actor's saved sample (known_ok) ends the
    run: it can still open with another speaker's brief answer.
    """
    from .borrowed_reference import contaminated_reference, DONOR_ADJACENT_SECONDS, DONOR_PITCH_SEMITONES
    loans={}
    for cid,pick in picks.items():
        if pick['label_relation']=='scene':
            loans.setdefault(pick['donor']['id'],(pick['donor'],set()))[1].add(cid)
    occupied=set(picks) | {p['donor']['id'] for p in picks.values()}
    order=sorted(all_cues,key=lambda c:c['start'])

    def actor(c):
        """(window label, actor) of a clean line whose label is firmly bound to a known actor, else None."""
        src=c.get('voice_source') or {}
        local,ident=c.get('local_speaker'),src.get('bank_ident')
        row=decisions.get(local) or {}
        if (not local or not ident or src.get('local_speaker')!=local or row.get('decision')!=ident
                or row.get('reason')!='bound_existing' or src.get('bind_reason')!='bound_existing'
                or not (row.get('best') or 0)>=.75 or not (row.get('margin') or 0)>=.15
                or c.get('language') not in ('ru','rus')
                or any(c.get(k) for k in ('unclear','turn_overlap','overlapped','overlap_intervals','overlap_relaxed',
                        'singing','nonverbal','split_parent','isolated_reply','separate_reply','caption_fallback'))):
            return None
        return local,ident

    def level(c):
        """Active level of a normally spoken line with its own clean, admitted voice, else None."""
        ids=c.get('source_cue_ids') or [c['id']]
        row=evidence.get(ids[0]) or {}
        ev=row.get('events') or {}
        db=(row.get('features') or {}).get('rms_active_db')
        if (len(ids)!=1 or c.get('speaker')!='line-'+c['id'] or c['speaker'] not in voices
                or c['end']-c['start']<1 or row.get('reason') or db is None or not -40<=db<=-11
                or not ev.get('Speech',0)>=.4
                or any(not ev.get(k,0)<.035 for k in ('Whispering','Shout','Yell','Bellow','Screaming','Singing'))
                or not (c.get('line_reference') or {}).get('source_interval')
                or contaminated_reference(c,all_cues,turns)):
            return None
        return db

    def labels(a,b):
        return {t['speaker'] for t in turns if t['start']<b and t['end']>a}

    def speaker_run(donor,who,raw):
        at=next(i for i,c in enumerate(order) if c['id']==donor['id'])
        ids={donor['id']}
        for side in (order[at+1:],order[:at][::-1]):
            last=donor
            for c in side:
                a,b=sorted((last,c),key=lambda x:x['start'])
                if (actor(c)!=who or not -.04<=b['start']-a['end']<=DONOR_ADJACENT_SECONDS
                        or labels(a['start'],b['end'])!=raw):
                    break
                ids.add(c['id'])
                last=c
        return ids

    audit={}
    probes=0
    for donor,borrowers in sorted(loans.values(),key=lambda row:-len(row[1])):
        # level() also refuses a contaminated donor, before anything is compared with it.
        who,raw,base=actor(donor),labels(donor['start'],donor['end']),level(donor)
        if len(borrowers)<2 or not who or len(raw)!=1 or base is None:
            continue
        run=speaker_run(donor,who,raw)
        peers=[c for c in cues if c['id'] in borrowers and c['id'] in run and level(c) is not None]
        if len(peers)<2:
            continue
        tones=[pitch(c) for c in (donor,*peers)]
        if not all(tones):
            continue
        for c in cues:
            if c['id'] in occupied or c['id'] not in run:
                continue
            db=level(c)
            gap=max(0.,c['start']-donor['end'],donor['start']-c['end'])
            if (db is None or abs(db-base)>6 or gap>20
                    or (c.get('film_speaker') and donor.get('film_speaker') and c['film_speaker']!=donor['film_speaker'])):
                continue
            if probes>=RUN_MATCH_LIMIT or not spare():
                return audit
            probes+=1
            hz=pitch(c)
            if not hz:
                continue
            delta,*others=[abs(12*math.log2(hz/tone)) for tone in tones]
            if delta>3 or max(others)>DONOR_PITCH_SEMITONES:
                continue
            scores=[similarity(c,other) for other in (donor,*peers)]
            if (any(s is None or not .52<=s<=1.00001 for s in scores) or scores[0]<.60
                    or sum(scores)/len(scores)<.57):
                continue
            picks[c['id']]=dict(donor=donor,same_raw_label=True,gap_seconds=round(gap,3),pitch_mismatch=False,
                label_relation='scene',adjacent=gap<=2,borrower_local_speaker=who[0],donor_local_speaker=who[0])
            occupied.add(c['id'])
            audit[c['id']]=dict(donor=donor['id'],source_hz=hz,donor_hz=tones[0],cosine=round(scores[0],4),
                peer_cosines={p['id']:round(s,4) for p,s in zip(peers,scores[1:])})
    return audit


NEW_VOICE_MIN_SECONDS = 3.         # shorter lines are left to stabilize_scene
NEW_VOICE_GAP_SECONDS = .5         # a longer pause ends the passage
NEW_VOICE_LINE_LIMIT = 6           # lines per window compared in new-actor passages (at most two new embeddings each)
NEW_VOICE_EDGE_SECONDS = .06       # the match must also hold without the sounds next to the neighboring line
NEW_VOICE_SPLIT_GUARD_SECONDS = 1. # same solo speaker needed after a split whose parent ends with someone else
NEW_VOICE_MATCH = .70
QUOTE_MARKS = '"«»„“”'


def continue_new_voice(cues, all_cues, turns, voices, lending, evidence, report, measure, similarity):
    """One clean own reference for the long consecutive lines of an actor first heard in this window.

    A new identity has no saved voice to compare with, so only the lines
    themselves can agree. Every line of the passage must match the audio that
    would be lent. One disputed line rejects the whole passage, since a shared
    label may then cover two actors.

    A boundary split may take its events from its parent, but never lends.
    If another speaker is heard later in that parent, its exact opening clause
    can still end a passage: one raw turn must cover the whole passage and a
    guard after the split, and the label must be bound to the same actor.
    ``lending`` are cues that already lend their reference: they never borrow.
    Returns (picks, audit). Nothing is written to a cue or to the movie bank.
    """
    from .borrowed_reference import contaminated_reference, _touches_other_dialogue
    from .movie_voices import classify, parent_events
    decisions=report.get('speaker_binding_evidence',{}).get('local_decisions',{})
    selected={c['id'] for c in cues}
    speech={}
    prefixes=set()  # opening clauses of a parent that is not solo to its end

    def labels(a,b):
        return {t['speaker'] for t in turns if t['start']<b and t['end']>a}

    def one_turn(a,b,raw):
        return labels(a,b)=={raw} and any(t['speaker']==raw and t['start']<=a and t['end']>=b for t in turns)

    def speaker(c):
        """(window label, new actor, raw label) of a clear solo line with its own exact, admitted voice, else None."""
        src=c.get('voice_source') or {}
        local,ident=c.get('local_speaker'),src.get('bank_ident')
        span=(c.get('line_reference') or {}).get('source_interval')
        text=c.get('text') or ''
        if (c['id'] not in selected or not local or not ident or src.get('local_speaker')!=local
                or src.get('mode')!='line-own' or src.get('line_reason')=='merged_label'
                or src.get('bind_reason')!='new_identity' or (decisions.get(local) or {}).get('reason')!='new_identity'
                or c.get('language') not in ('ru','rus') or not (c.get('probability') or 0)>=.7
                or not text.strip() or any(mark in text for mark in QUOTE_MARKS)
                or text.lstrip().startswith(('-','–','—'))
                or any(c.get(k) for k in ('unclear','turn_overlap','overlapped','overlap_intervals','overlap_relaxed',
                        'singing','nonverbal','isolated_reply','separate_reply','caption_fallback'))
                or len(c.get('source_cue_ids') or ())>1 or c.get('speaker')!='line-'+c['id'] or c['speaker'] not in voices
                or c['end']-c['start']<NEW_VOICE_MIN_SECONDS
                or not span or len(span)!=2 or not max(abs(span[0]-c['start']),abs(span[1]-c['end']))<=.001
                or contaminated_reference(c,all_cues,turns)):
            return None
        raw=labels(c['start'],c['end'])
        if len(raw)!=1 or None in raw:
            return None
        raw=next(iter(raw))
        events=parent_events(c,evidence,turns,report,raw) if c.get('split_parent') else classify(c,evidence)
        if not events and c.get('split_parent') and decisions[local].get('decision')==ident:
            events=parent_events(c,evidence,turns,report,raw,prefix_guard=NEW_VOICE_SPLIT_GUARD_SECONDS)
            if events:
                prefixes.add(c['id'])
        if (not events or not events.get('Speech',0)>=.45
                or any(not events.get(k,0)<.035 for k in ('Whispering','Shout','Yell','Bellow','Screaming','Singing'))):
            return None
        speech[c['id']]=events['Speech']
        return local,ident,raw

    runs,run,last=[],[],None
    for c in sorted(all_cues,key=lambda c:c['start']):
        who=speaker(c)
        follows=(who and who==last and -.04<=c['start']-run[-1]['end']<=NEW_VOICE_GAP_SECONDS
                 and len(labels(run[-1]['start'],c['end']))==1)
        if c['id'] in prefixes:
            # It can only end a passage. A failed guard leaves the earlier lines as they were.
            if follows and one_turn(run[0]['start']-NEW_VOICE_EDGE_SECONDS,c['end']+NEW_VOICE_SPLIT_GUARD_SECONDS,who[2]):
                run.append(c)
            run,last=[],None
            continue
        if follows:
            run.append(c)
            continue
        run,last=[c],who
        if who:
            runs.append(run)

    def inner(c):
        a,b=c['line_reference']['source_interval']
        return dict(c,line_reference=dict(c['line_reference'],
            source_interval=[a+NEW_VOICE_EDGE_SECONDS,b-NEW_VOICE_EDGE_SECONDS]))

    def matches(score):
        return score is not None and NEW_VOICE_MATCH<=score<=1.00001

    picks,audit={},{}
    compared=0
    for run in runs:
        donors=[c for c in run if not c.get('split_parent')]
        if (len(run)<2 or not donors or compared+len(run)>NEW_VOICE_LINE_LIMIT
                or len({c['film_speaker'] for c in run if c.get('film_speaker')})>1):
            continue
        # An existing lender cannot borrow. Otherwise use the cleanest sample.
        donor=min(donors,key=lambda c:(c['id'] not in lending,bool(_touches_other_dialogue(c,all_cues)),
                                       -speech[c['id']],c['start']-c['end'],c['id']))
        borrowers=[c for c in run if c is not donor and c['id'] not in lending]
        if not borrowers:
            continue
        sound={c['id']:measure(c) for c in run}
        if not all(m and m['hz'] and not m['clipped'] for m in sound.values()):
            continue
        hz,db=([m[k] for m in sound.values()] for k in ('hz','db'))
        if 12*math.log2(max(hz)/min(hz))>2 or max(db)-min(db)>6:
            continue
        compared+=len(run)
        scores={}
        for c in run:
            if c is donor:
                continue
            full=similarity(c,donor)
            trimmed=similarity(inner(c),inner(donor)) if matches(full) else None
            if not matches(trimmed):
                break
            scores[c['id']]=full,trimmed
        else:
            for c in borrowers:
                gap=max(0.,c['start']-donor['end'],donor['start']-c['end'])
                label=c['local_speaker']
                picks[c['id']]=dict(donor=donor,same_raw_label=True,gap_seconds=round(gap,3),pitch_mismatch=False,
                    label_relation='scene',adjacent=gap<=2,borrower_local_speaker=label,donor_local_speaker=label)
                full,trimmed=scores[c['id']]
                audit[c['id']]=dict(donor=donor['id'],source_hz=sound[c['id']]['hz'],donor_hz=sound[donor['id']]['hz'],
                    cosine=round(full,4),trimmed_cosine=round(trimmed,4),event_parent=c.get('split_parent'),lines=len(run))
                if c['id'] in prefixes:
                    audit[c['id']]['parent_prefix_only']=True
    return picks,audit
