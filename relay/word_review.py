"""Look for missing words between timed anchors using available playback lead."""

import re

from .movie_faults import MovieContentFallback


def token(word):
    return word['text'].strip().casefold().strip('.,?!…:;')


def isolated(turns, a, b):
    inside = [turn for turn in turns if turn['start'] < b and turn['end'] > a]
    return (len(inside) == 1 and inside[0].get('speaker')
            and inside[0]['start'] <= a+.04 and inside[0]['end'] >= b-.04)


def between(rows, offset, left, right):
    if any(row.get(k) for row in rows for k in ('singing','nonverbal','overlapped','unclear')):
        return []
    if any((row.get('no_speech_probability') or 0) > .4 for row in rows):
        return []
    words = [dict(w,start=w['start']+offset,end=w['end']+offset)
             for row in rows for w in row.get('words') or []]
    before = [i for i,w in enumerate(words) if token(w)==token(left)
              and abs(w['end']-left['end'])<.13]
    after = [i for i,w in enumerate(words) if token(w)==token(right)
             and abs(w['start']-right['start'])<.13]
    if len(before)!=1 or len(after)!=1 or not 2 <= after[0]-before[0] <= 4:
        return []
    part = words[before[0]:after[0]+1]
    middle = part[1:-1]
    if (any((w.get('probability') or 0)<.75 or w['end']-w['start']<.05 for w in part)
            or any(not re.fullmatch('[а-яё-]+',token(w)) or token(w) in (token(left),token(right))
                   for w in middle)
            or any(a['end']>b['start'] for a,b in zip(part,part[1:]))
            or middle[0]['start']<left['end'] or middle[-1]['end']>right['start']):
        return []
    return middle


def recover(segments, turns, origin, render_start, render_end, duration, reread, available):
    """Confirm each insertion with two different crops. Never replace an original word."""
    checks = []
    result = list(segments)
    for i, seg in enumerate(segments):
        words = seg.get('words') or []
        if (len(words)<2 or any(seg.get(k) for k in ('singing','unclear','overlapped','nonverbal'))
                or seg.get('language','ru') not in ('ru','rus')
                or (seg.get('no_speech_probability') or 0)>.4
                or ' '.join(seg['text'].split())!=' '.join(w['text'].strip() for w in words)):
            continue
        updated = []
        for left,right in zip(words,words[1:]):
            updated.append(left)
            gap = right['start']-left['end']
            a,b = origin+left['start'],origin+right['end']
            if (not .26<=gap<=1.45 or not render_start<=a<b<=render_end
                    or not isolated(turns,a,b) or b-a>5
                    or any(not re.fullmatch('[а-яё-]+',token(w)) for w in (left,right))):
                continue
            candidates = []
            check = dict(kind='interior_words', start=left['end'],end=right['start'],added=0)
            checks.append(check)
            previous = None
            for pad in (.15,.52):
                start,stop=max(0.,left['start']-pad),min(duration,right['end']+pad)
                if previous==(start,stop) or not available():
                    break
                previous = start,stop
                try:
                    fresh = between(reread(start,stop,False),start,left,right)
                except MovieContentFallback:
                    break
                if not fresh:
                    break
                candidates.append(fresh)
            if (len(candidates)==2 and list(map(token,candidates[0]))==list(map(token,candidates[1]))
                    and all(abs(u[k]-v[k])<.10 for u,v in zip(*candidates) for k in ('start','end'))):
                updated.extend(candidates[0])
                check['added']=len(candidates[0])
        updated.append(words[-1])
        if len(updated)>len(words):
            result[i]=dict(seg,words=updated,text=' '.join(w['text'].strip() for w in updated),
                           recognition_pass='verified-interior-words')
    return result, checks
