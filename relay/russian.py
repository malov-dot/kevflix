"""Russian dialogue boundaries and source-only context for English dubbing."""
import re

_HUNDREDS = ('','сто','двести','триста','четыреста','пятьсот','шестьсот','семьсот','восемьсот','девятьсот')

def _lexical_evidence(rows, offset, word, hundred):
    tokens = [w for row in rows for w in row.get('words',())]
    return any(_word(a) == 'тысяч' and _word(b) == hundred
               and b.get('probability',0) >= .80
               and a['start'] + offset < word['end'] and b['end'] + offset > word['start']
               for a,b in zip(tokens,tokens[1:]))

def _overlapping_echo(segments, index, word, hundred, read_full):
    """A short ASR segment overlapping the corrected number can be a
    misaligned echo. Realign only when a wider reading actually hears the
    same quantity twice, with the second wholly inside the available gap."""
    if index+1 >= len(segments):
        return None
    current, following = segments[index:index+2]
    if (len(following.get('words') or []) != 1 or following['start'] >= word['end']
            or following['start'] < word['start'] or following['end']-following['start'] > .8
            or following['words'][0].get('probability',1) >= .9):
        return None
    limit = min(following['end']+1.5,segments[index+2]['start'] if index+2 < len(segments) else float('inf'))
    wide = read_full()
    if not _lexical_evidence(wide,0,word,hundred):
        return None
    for row in wide:
        ws = row.get('words') or []
        if (len(ws)==2 and [_word(t) for t in ws]==['тысяч',hundred]
                and current['end'] <= row['start'] < row['end'] <= limit
                and row['start'] <= following['end']+1
                and ws[0].get('probability',0)>=.55 and ws[1].get('probability',0)>=.90):
            return dict(row,recognition_pass='confirmed-number-echo')
    return None

def _recheck_split_hundred(segments, duration, reread, checks):
    """A filler plus a spoken hundred can be misheard as one word plus 100.
    Only restore a previously mentioned value when two aligned re-decodes agree
    on the filler, the number and the words on both sides. Keep timestamps."""
    for i, seg in enumerate(segments):
        words = seg.get('words') or []
        for j in range(2, len(words)-1):
            lead, num = words[j-1:j+1]
            if (_word(num) != '100' or num.get('probability',1) >= .75
                    or lead.get('probability',1) >= .55 or _word(lead) in {'ну','около','примерно'}
                    or num['end']-lead['start'] > .7):
                continue
            recent = {_word(w) for row in segments[:i+1] for w in row.get('words',[])
                      if 0 <= lead['start'] - w['end'] <= 15}
            if not any(str(k*100) in recent for k in range(2,10)):
                continue
            left, right = _word(words[j-2]), _word(words[j+1])
            if not left or not right:
                continue
            votes = []
            for pad in (2.1, 2.5):
                start, stop = max(0.,num['start']-pad), min(duration,num['end']+1.2)
                if votes and abs(start-votes[0][0]) < .25:
                    break
                alt = [w for row in reread(start,stop) for w in row.get('words',[])]
                found = set()
                for k in range(2,len(alt)-1):
                    value = _word(alt[k])
                    if (value in _HUNDREDS[2:] and str(100*_HUNDREDS.index(value)) in recent
                            and [_word(alt[m]) for m in (k-2,k-1,k+1)] == [left,'ну',right]
                            and abs(alt[k]['start']+start-num['start']) < .25
                            and abs(alt[k]['end']+start-num['end']) < .25):
                        found.add(value)
                votes.append((start,stop,next(iter(found)) if len(found)==1 else None))
                if not votes[-1][2]:
                    break
            accept = len(votes)==2 and votes[0][2]==votes[1][2] and bool(votes[0][2])
            checks.append(dict(kind='split_hundred',before=lead['text']+num['text'],votes=votes,taken=accept))
            if accept:
                fixed = list(words)
                fixed[j-1] = dict(lead,text=' ну')
                fixed[j] = dict(num,text=num['text'].replace('100',str(100*_HUNDREDS.index(votes[0][2]))))
                segments = list(segments)
                segments[i] = dict(seg,words=fixed,text=''.join(w['text'] for w in fixed).strip())
            return segments
    return segments


def edge_question(segments, cut, duration, reread, *, next_pause=None):
    """Recheck a possible new question straddling a chunk cut by a few frames.

    Both windows can hear the same short prefix. Require a timed word match
    and an independent question boundary before splitting. Never move a
    sentence already under way. Only the receiving window reads past the cut
    to a speaker pause, using audio already separated for that window.
    """
    if cut <= 0 or duration-cut < 2.95:
        return segments, []
    words = [w for row in segments for w in row.get('words', ())]
    questions = {'сколько','как','кто','что','где','почему','когда','зачем','какой','какая','куда'}
    for i, w in enumerate(words[:-2]):
        if not cut-.12 <= w['start'] <= cut+.12 or w['end'] <= cut+.10:
            continue
        if _word(w) not in questions and not (_word(w) == 'а' and _word(words[i+1]) in questions):
            continue
        if i and words[i-1]['end'] > cut+.12:
            continue
        def read(stop):
            return [x for row in reread(cut,stop) for x in row.get('words',())]
        short = read(min(duration,cut+3.))
        n = next((k+1 for k,x in enumerate(short) if x['text'].rstrip().endswith('?')),0)
        if n < 3 or i+n > len(words) or short[0]['start'] > .45:
            continue
        def matches(x,y):
            return (_word(x) == _word(y) and abs(x['end']-cut-y['end']) <= .22)
        if not all(matches(x,y) for x,y in zip(words[i:i+n], short[:n])):
            continue
        # Keep existing times, except the onset earlier than the independently
        # confirmed question. Split on both sides of the question before grouping.
        changes = {id(x):dict(x,text=y['text']) for x,y in zip(words[i:i+n],short[:n])}
        changes[id(w)].update(start=max(cut,w['start']),ru_new_turn=True)
        record = dict(kind='edge_question',cut=cut,taken=True,words=n)
        if next_pause and cut+3.1 < next_pause <= cut+8:
            longer = read(min(duration,next_pause+.30))
            # Only transfer punctuation to time-aligned words. A common
            # exception is a spoken hundred after a filler, which must be
            # heard independently in both decodes with matching neighbours.
            for k in range(n,min(len(longer),len(words)-i)):
                x,y = words[i+k],longer[k]
                if matches(x,y) or (_word(x) in ('наверно','наверное') and
                                    _word(y) in ('наверно','наверное') and abs(x['end']-cut-y['end'])<.2):
                    changes[id(x)] = dict(x,text=y['text'])
                    if y['text'].rstrip().endswith(('.', '!', '?')):
                        record['through'] = x['end']
                        break
                elif (k==n and k+2 < min(len(short),len(longer),len(words)-i)
                      and _word(words[i+k+1])=='100' and words[i+k+1].get('probability',1)<.75
                      and _word(y)=='ну' and _word(longer[k+1]) in _HUNDREDS[2:]
                      and all(_word(short[j])==_word(longer[j]) for j in (k,k+1,k+2))
                      and all(abs(words[i+k+1]['end']-cut-r[k+1]['end'])<.2 and
                              matches(words[i+k+2],r[k+2]) for r in (short,longer))):
                    changes[id(x)] = dict(x,text=y['text'])
                    amount = str(100*_HUNDREDS.index(_word(longer[k+1])))
                    changes[id(words[i+k+1])] = dict(words[i+k+1],text=' '+amount+',')
                    record['amount'] = amount
                elif k==n+1 and 'amount' in record:
                    continue
                else:
                    break
        result=[]
        for row in segments:
            if not any(id(x) in changes for x in row.get('words',())):
                result.append(row)
                continue
            edited=[changes.get(id(x),x) for x in row['words']]
            result.append(dict(row,words=edited,start=edited[0]['start'],
                               text=''.join(x['text'] for x in edited).strip()))
        return result,[record]
    return segments,[]


def restore_gaps(segments, turns, origin, render_start, render_end, reread):
    """Re-listen to continuous solo speech with a hole between two short utterances.

    Reading just the hole clips words. Require both flanks to match in full,
    keep their original words and times, and accept only new interior words.
    """
    out = list(segments)
    checks = []
    used = set()
    for i,(left,right) in enumerate(zip(segments,segments[1:])):
        if len(checks) >= 2:
            break
        first, last = left.get('words'), right.get('words')
        if (i in used or not first or not last or len(first)+len(last)<3
                or any(s.get(k) for s in (left,right) for k in ('singing','unclear','nonverbal','overlapped'))
                or any((s.get('no_speech_probability') or 0) > .5 for s in (left,right))
                or not .85 <= right['start']-left['end'] <= 2.2):
            continue
        a,b = origin+left['start'],origin+right['end']
        overlapping = [t for t in turns if t['start'] < b and t['end'] > a]
        if len(overlapping)!=1 or not render_start <= a < b <= render_end:
            continue
        t = overlapping[0]
        if (not t.get('speaker') or t['start'] > a+.15 or t['end'] < right['start']+origin-.10
                or t['end']-t['start'] > 6 or a-t['start']>.6 or t['end']-b>.6):
            continue
        start = max(0.,round(t['start']-origin-.16,2))
        stop = min(render_end-origin,round(max(b,t['end'])-origin+.06,2))
        check = dict(kind='continuous_speech_gap',start=start,end=stop,added=0)
        checks.append(check)
        decoded = reread(start,stop,False)
        if any((row.get('no_speech_probability') or 0) > .5 or row.get('singing') for row in decoded):
            continue
        fresh = [w for row in decoded for w in row.get('words',())]
        if (len(fresh)<len(first)+len(last)+2
                or any(not _word(w) or (w.get('probability') or 0)<.70 for w in fresh)
                or list(map(_word,first)) != list(map(_word,fresh[:len(first)]))
                or list(map(_word,last)) != list(map(_word,fresh[-len(last):]))):
            continue
        middle = fresh[len(first):-len(last)]
        if (len(middle)>6 or any(_word(w).isdigit() for w in middle)
                or any(u['end']>v['start'] for u,v in zip(fresh,fresh[1:]))
                or abs(start+fresh[len(first)-1]['end']-left['end'])>.20
                or abs(start+fresh[-len(last)]['start']-right['start'])>.20):
            continue
        inserted = [dict(w,start=max(left['end'],start+w['start']),
                         end=min(right['start'],start+w['end'])) for w in middle]
        if any(w['end']-w['start']<.04 for w in inserted):
            continue
        # If the detector ends before the second phrase, keep the new
        # words as a separate cue. No borrowed syllables across the edge.
        separate = t['end'] < b-.22
        words = inserted if separate else inserted+last
        found = dict(right,start=words[0]['start'],end=words[-1]['end'],words=words,
                     text=' '.join(w['text'].strip() for w in words),
                     recognition_pass='continuous_speech_gap')
        out[i+1] = (found,right) if separate else found
        check['added'] = len(inserted)
        used.add(i+1)
    return [row for entry in out for row in (entry if isinstance(entry,tuple) else (entry,))],checks


def restore_turns(segments, turns, origin, render_start, render_end, reread):
    """Recover fast alternating speakers where unpunctuated ASR ran across pauses.

    Use two clean, bounded turns at most. Reuse the existing recognizer on the
    separated track. Only replace a continuous word span with anchored timings,
    matching numbers and strong agreement. Never cross the playback cut.
    """
    from difflib import SequenceMatcher
    regions = sorted(turns,key=lambda t:t['start'])
    candidates = []
    for prev,turn,nxt in zip(regions,regions[1:],regions[2:]):
        a,b = turn['start'],turn['end']
        if (not render_start+.3 <= a < b <= render_end-.3 or not 1.8 <= b-a <= 7
                or a-prev['end']<.45 or nxt['start']-b<.45
                or prev['speaker']==turn['speaker'] or nxt['speaker']==turn['speaker']):
            continue
        if any(t is not turn and t['start']<b and t['end']>a for t in regions):
            continue
        candidates.append((a-origin,b-origin))
    if len(candidates)<2:
        return segments,[]
    checks=[]
    for a,b in candidates:
        if len(checks)>=2:
            break
        flat = [(i,j,w) for i,row in enumerate(segments) for j,w in enumerate(row.get('words') or [])]
        if any(y[2]['end']<x[2]['end'] for x,y in zip(flat,flat[1:])):
            continue  # overlapping recoveries must never be removed by a span replacement
        span = [(i,j,w) for i,j,w in flat if a-.1 < w['end'] <= b+.26]
        if len(span)<4 or any(re.search(r'[.!?…]',w['text']) for _,_,w in span):
            continue
        first,last = span[0][2],span[-1][2]
        if first['start']>a+.4 or last['end']<b-.55 or first['start']+origin<render_start:
            continue
        start,stop=round(a-.25,2),round(b+.28,2)
        rec = dict(kind='speaker_turn',start=start,stop=stop,taken=False)
        checks.append(rec)
        local = reread(start,stop,False)
        fresh=[dict(w,start=w['start']+start,end=w['end']+start) for r in local for w in r.get('words',())]
        if not fresh or not re.search(r'[.!?]$',fresh[-1]['text'].strip()):
            continue
        before=[_word(w) for _,_,w in span]
        after=[_word(w) for w in fresh]
        # A stretched filler can belong to the next speaker. Leave it there.
        if before[-1] in ('ну','а','вот','и') and before[-1]!=after[-1] and last['end']>b:
            span.pop()
            before.pop()
        if (before[0]!=after[0] or SequenceMatcher(None,before,after,autojunk=False).ratio()<.83
                or [w for w in before if w.isdigit()]!=[w for w in after if w.isdigit()]
                or [w for w in before if w in ('не','нет','ни','без')]!=[w for w in after if w in ('не','нет','ни','без')]
                or sum(w.get('probability',0) for w in fresh)/len(fresh)<.65):
            continue
        lo,j,_=span[0]
        hi,k,_=span[-1]
        if any(not row.get('words') for row in segments[lo:hi+1]):
            continue
        left,right=segments[lo]['words'][:j],segments[hi]['words'][k+1:]
        if (left and left[-1]['end']>fresh[0]['start']+.06) or (right and right[0]['end']<=fresh[-1]['end']):
            continue
        if right and right[0]['start']<fresh[-1]['end']:
            right=[dict(right[0],start=fresh[-1]['end'])]+right[1:]
        rebuilt=[]
        for row,ws in ((segments[lo],left),(local[0],fresh),(segments[hi],right)):
            if ws:
                rebuilt.append(dict(row,start=ws[0]['start'],end=ws[-1]['end'],
                                    text=''.join(w['text'] for w in ws).strip(),words=ws))
        rec.update(taken=True,before=' '.join(before),after=' '.join(after))
        segments=segments[:lo]+rebuilt+segments[hi+1:]
    if len(checks)==2 and all(c['taken'] for c in checks):
        segments=_exchange_after_turns(segments,regions,origin,render_end,reread,checks)
    return segments,checks


def _exchange_after_turns(segments, regions, origin, render_end, reread, checks):
    """Recheck one remaining run-on exchange after confirmed alternating turns.

    Stop at the first sentence end. Only use a punctuated read corroborated
    by a second crop with matching word times, quantities and negations.
    """
    from difflib import SequenceMatcher
    flat = [(i,j,w) for i,row in enumerate(segments) for j,w in enumerate(row.get('words') or [])
            if w['start'] >= checks[-1]['stop']-.5]
    if not flat or flat[0][1]!=0:
        return segments
    start=flat[0][2]['start']
    last=next((n for n,(_,_,w) in enumerate(flat) if re.search(r'[.!?…]$',w['text'].strip())),0)
    if last<17 or last+1>=len(flat):
        return segments
    end=flat[last][2]['end']
    if end-start>15 or end+origin>render_end or end+.15>flat[last+1][2]['start']:
        return segments
    local=[r for r in regions if start<=r['start']-origin<end and r['end']-r['start']>.3]
    if len(local)<4 or len({r['speaker'] for r in local})<2:
        return segments
    other=local[0]['start']-origin-.25
    if not start+.2<=other<=start+.85:
        return segments
    def read(a,b):
        return [dict(w,start=w['start']+a,end=w['end']+a)
                for row in reread(a,b,False) for w in row.get('words',())]
    first=read(start,end+.23)
    second=read(other,end+.26)
    before=[_word(r[2]) for r in flat[:last+1]]
    after=[_word(w) for w in first]
    if (not first or len(first)!=len(second) or before[0]!=after[0] or before[-1]!=after[-1]
            or first[-1]['end']>flat[last+1][2]['start'] or abs(first[-1]['end']-end)>.25
            or sum(w['text'].rstrip().endswith(('.','?','!')) for w in first)<3
            or SequenceMatcher(None,before,after,autojunk=False).ratio()<.72):
        return segments
    def protected(tokens):
        return [w for w in tokens if re.search(r'\d',w) or w in ('не','ни','нет','без')]
    if protected(before)!=protected(after) or protected(after)!=protected([_word(w) for w in second]):
        return segments
    mismatches=[i for i,(x,y) in enumerate(zip(first,second)) if _word(x)!=_word(y)]
    if len(mismatches)>1 or any(abs(x['end']-y['end'])>.22 for x,y in zip(first,second)):
        return segments
    if mismatches:
        # A lone disputed word is accepted only with two agreeing local readings.
        k=mismatches[0]
        if k<2 or k+1>=len(first):
            return segments
        prev=[r for r in local if r['start']-origin < first[k]['end']]
        if len(prev)<2:
            return segments
        stop=prev[-1]['end']-origin
        if abs(stop-first[k]['end'])>.3:
            return segments
        votes=[]
        for a,b in ((prev[-2]['start']-origin,stop+.27),(start,stop+.32)):
            sample=read(a,b)
            if (len(sample)<3 or abs(sample[-1]['end']-first[k]['end'])>.2
                    or [_word(w) for w in sample[-3:-1]]!=after[k-2:k]):
                return segments
            votes.append(_word(sample[-1]))
        if not votes[0] or votes[0]!=votes[1] or protected(votes):
            return segments
        first[k]=dict(first[k],text=' '+votes[0]+'.')
    lo=flat[0][0]
    hi,j,_=flat[last]
    if any(not row.get('words') for row in segments[lo:hi+1]):
        return segments
    def segment(template,ws):
        return dict(template,start=ws[0]['start'],end=ws[-1]['end'],words=ws,
                    text=''.join(w['text'] for w in ws).strip())
    rebuilt=[segment(segments[lo],first)]
    tail=segments[hi]['words'][j+1:]
    if tail:
        rebuilt.append(segment(segments[hi],tail))
    checks.append(dict(kind='exchange',start=start,end=end,taken=True,disputed=len(mismatches)))
    return segments[:lo]+rebuilt+segments[hi+1:]


def review(segments, duration, reread):
    """Bounded re-decodes, on the existing recognizer, with an audit record."""
    checks = []
    original = ' '.join(s['text'] for s in segments)
    if len(original.split()) >= 18 and not re.search('[.!?…]',original):
        alternate = reread()
        text = ' '.join(s['text'] for s in alternate)
        # VAD sometimes strips sentence endings in a music bed. Only accept
        # identical words, except a stranded modifier at the far context edge.
        before, after = [re.findall(r'\w+',s.lower()) for s in (original,text)]
        edge = (before[-1:] in (['много'],['немного'],['очень'],['слишком'])
                and segments[-1]['end'] > duration-.5 and before[:-1] == after)
        taken = (before == after or edge) and len(re.findall('[.!?]',text)) >= 2
        checks.append(dict(kind='punctuation',before=original,after=text,taken=taken))
        if taken:
            segments = alternate
    # "тысяч двести" (roughly 200 thousand) and "тысяча двести" (1200)
    # sound similar. Never infer a multiplier from the salary topic alone.
    for i,seg in enumerate(segments):
        for j,w in enumerate(seg.get('words') or []):
            value = _word(w)
            if not re.fullmatch('1[1-9]00',value) or w.get('probability',1) >= .8:
                continue
            if seg['end']-seg['start'] > 6 or re.search(r'\b(?:год\w*|лет)\b',seg['text'],re.I):
                continue
            if not re.search(r'\b(?:зарплат\w*|доход\w*|зарабат\w*|бюджет\w*)\b',original,re.I):
                continue
            hundred = _HUNDREDS[int(value[1])]
            votes = []
            for left,right in ((.45,.45),(.52,1.40)):
                a,b = max(0,seg['start']-left),min(duration,seg['end']+right)
                if votes and votes[0][:2] == (a,b):
                    break
                rows = reread(a,b)
                votes.append((a,b,_lexical_evidence(rows,a,w,hundred)))
            ok = len(votes)==2 and all(v[2] for v in votes)
            phrase = 'тысяч '+hundred
            checks.append(dict(kind='spoken_number',before=value,after=phrase,votes=votes,taken=ok))
            if ok:
                words = list(seg['words'])
                words[j] = dict(w,text=w['text'].replace(value,phrase))
                segments = list(segments)
                segments[i] = dict(seg,words=words,text=''.join(t['text'] for t in words).strip())
                echo = _overlapping_echo(segments,i,w,hundred,lambda:reread(0,duration))
                if echo:
                    checks.append(dict(kind='number_echo',before=segments[i+1]['text'],
                                       after=echo['text'],taken=True))
                    segments[i+1] = echo
            return segments,checks  # at most one uncertain number per window
    return _recheck_split_hundred(segments,duration,reread,checks),checks

# Keep timestamps and recognition evidence intact. Only move a boundary between
# contiguous words with the same resolved speaker, before IDs/ownership exist.
_OPEN = {'в', 'во', 'на', 'к', 'ко', 'с', 'со', 'по', 'из', 'за', 'для', 'от', 'об', 'о', 'про', 'под', 'без'}
_INTRO = re.compile(r'(?:возьм[её]м|бер[её]м|посмотрим|перейд[её]м|верн[её]мся|начн[её]м|поговорим|расскажем|представим|обратимся)')
_REPLY = re.compile(r'(?:хвата\w*|хватит|може\w*|знае\w*|знаю|хочу|хотите|буду|сможе\w*|получилось|понравилось|соглас\w*)')

def _word(w):
    return w['text'].strip().casefold().strip('.,?!…:;')

def _group(key, words, **flags):
    return dict(key=key, words=words, start=min(w['start'] for w in words),
                end=max(w['end'] for w in words), **flags)

def boundaries(groups):
    """Repair cut-off introductions and unpunctuated question/negative echoes."""
    split = []
    for g in groups:
        words = g['words']
        edges = [i for i,w in enumerate(words) if w.get('ru_new_turn')]
        if not edges:
            split.append(g)
            continue
        start = 0
        for stop in edges+[len(words)]:
            if stop > start:
                split.append(_group(g['key'],words[start:stop],
                                    **({'boundary_before':'question'} if start in edges else {})))
            start = stop
    groups = split
    result = []
    for index,g in enumerate(groups):
        key, words = g['key'], g['words']
        if key[0] is None or key[1:] != (None, False):
            result.append(g)
            continue
        if result and result[-1]['key'] == key and 0 <= g['start'] - result[-1]['end'] <= .18:
            prior = result[-1]
            left = prior['words']
            if (prior.get('boundary_before') == 'answer' and _word(left[-1]) in _OPEN
                    and len(words)==2 and _word(words[1])=='да' and index+1<len(groups)
                    and groups[index+1].get('boundary_before')=='question'):
                result[-1] = _group(key,left+words,boundary_before='answer',boundary_after='tag')
                continue
            if (prior.get('boundary_before') == 'answer' and _word(left[-1]) in _OPEN
                    and len(words) >= 4 and _word(words[1]) == 'да' and _word(words[2]) == 'а'
                    and _word(words[3]) in {'что','сколько','когда','где','как'}):
                result[-1] = _group(key,left+words[:2],boundary_before='answer',boundary_after='tag')
                result.append(_group(key,words[2:]))
                continue
            if (len(left) >= 5 and _word(left[-1]) in _OPEN and
                    _INTRO.fullmatch(_word(left[-2])) and
                    not re.search(r'[.!?…]$', left[-1]['text'].strip()) and
                    left[-3]['end'] <= left[-2]['start'] and g['end'] - left[-2]['start'] <= 12):
                result[-1] = _group(key, left[:-2], boundary_after='phrase')
                words = left[-2:] + words
                g = _group(key, words)
        tokens = [_word(w) for w in words]
        # Repeated noun with a change of case ("воду много воды") often
        # marks a new sentence. Otherwise a pre-roll cue can own both lines
        # and the warning in the current window never reaches translation.
        for i in range(2,len(tokens)-2):
            noun = tokens[i-1].rstrip('ауяю')
            if (tokens[i] in {'много','слишком','мало','больше','меньше'} and len(noun)>=3
                    and tokens[i+1] in {noun+suffix for suffix in ('а','ы','и','я','ов')}
                    and words[i-1]['end'] <= words[i]['start']):
                result.append(_group(key,words[:i],boundary_after='new_clause'))
                words = words[i:]
                tokens = tokens[i:]
                g = _group(key,words)
                break
        # When the normal 12 s merge limit would strand a conditional's
        # conclusion, break before the conjunction, not halfway through it.
        if (result and result[-1]['key']==key and len(tokens)>=10
                and 0 <= g['start']-result[-1]['end'] <= .6):
            for i in range(3,len(tokens)-5):
                if (tokens[i:i+2] in (['и','если'],['но','если'],['а','если'])
                        and 'то' in tokens[i+2:] and words[i-1]['end'] <= words[i]['start']):
                    result.append(_group(key,words[:i],boundary_after='conditional'))
                    words = words[i:]
                    tokens = tokens[i:]
                    g = _group(key,words)
                    break
        for i in range(4, len(words)-1):
            # e.g. "... хватало бы ... не хватало". A repeated predicate
            # alone is insufficient evidence. Require an interrogative cue.
            if (tokens[i] == 'не' and _REPLY.fullmatch(tokens[i+1])
                    and tokens[i+1] in tokens[max(0,i-9):i-1]
                    and {'бы','ли','сколько','как','что','когда'}.intersection(tokens[:i])
                    and 'не' not in tokens[:i] and words[i-1]['end'] <= words[i]['start']):
                result.append(_group(key, words[:i], boundary_after='question'))
                g = _group(key, words[i:], boundary_before='answer')
                break
        result.append(g)
    return result

def stop_join(previous, following):
    if previous.get('language') not in ('ru', 'rus'):
        return False
    if previous.get('boundary_after') or following.get('boundary_before'):
        return True
    if (re.search(r'[.!…][»"”]*$',previous['text'].strip()) and
            previous.get('end',0) > following.get('start',0)+.10):
        return True
    # Two finished thoughts with their own usable spans need separate
    # translation budgets. Otherwise a shortened take can drop one of them.
    if (re.search(r'[.!…][»"”]*$',previous['text'].strip())
            and re.search(r'[.!?…][»"”]*$',following['text'].strip())
            and ('?' in following['text']
                 or not previous.get('speaker') or not following.get('speaker')
                 or (min(len(previous['text'].split()),len(following['text'].split()))>=3
                     and all(c.get('end',0)-c.get('start',0)>=1 for c in (previous,following))))):
        return True
    # Never treat a short reply as a continuation just because it was
    # too short to resolve a separate speaker embedding.
    return bool(re.search(r'\?[»"”]*$', previous['text'].strip()))

# A topic hint contains no dialogue, so a model cannot substitute another
# speaker's words for a short answer. Keep the vocabulary closed at the RPC.
CALL = 'discussing an incoming phone call'
WORK = 'an interviewer asking people what they do for a living'
EXPENSES = 'an interview about the cost of living and basic expenses'
TOPICS = {
    CALL: r'\b(?:кто (?:по)?звонил|(?:по)?звонили|звонок)\b',
    'ordering food at a restaurant': r'бизнес\s*-?\s*ланч|меню|закаж\w+|официант\w*',
    'a street interview about living costs': r'зарплат\w*|зарабатыва\w*|прожиточн\w+ минимум',
    'cooking instructions': r'творог\w*|рецепт\w*|отмер\w+|разогрейте|замеси\w*',
    'a weather broadcast': r'прогноз\w*|осадк\w*|погод\w*|мороз\w*',
    WORK: r'\b(?:из какой сферы|в какой сфере (?:вы |ты )?работа\w+|кем (?:вы |ты )?работа\w+)\b',
    EXPENSES: r'\bна базовые потребности\b',
}

BEFORE_CHARS, AFTER_CHARS = 420, 200

def add_neighbours(rows, active):
    """What was said just before and after each Russian line, for understanding only. A line cut out of its sentence was
    translated blind: praise became criticism ("не стыдно" -> "shamefully bad") and names lost their second half."""
    by_id = {c['id']: c for c in active}
    texts = [str(r['text']) for r in rows]
    for i, row in enumerate(rows):
        if row['language'] not in ('ru', 'rus'):
            continue
        def speech(order, limit, gap):
            found, edge, me = [], by_id[row['id']], by_id[row['id']].get('speaker_label') or by_id[row['id']].get('local_speaker')
            for j in order:
                other = by_id[rows[j]['id']]
                if max(edge['start'], other['start']) - min(edge['end'], other['end']) > gap:
                    break
                who = other.get('speaker_label') or other.get('local_speaker')
                text = texts[j] if not me or not who or who == me else '— ' + texts[j]
                if sum(map(len, found)) + len(text) > limit:
                    break
                found.append(text); edge = other
            return found
        before = ' '.join(reversed(speech(range(i - 1, -1, -1), BEFORE_CHARS, 6)))
        after = ' '.join(speech(range(i + 1, len(rows)), AFTER_CHARS, 3))
        if before: row['before'] = before
        if after: row['after'] = after
        # A standalone imperative can otherwise be returned as Latin 'Na'.
        # Never expand a preposition at a cut or across an omitted word.
        if (texts[i].strip() in ('На', 'На!', 'На.') and 0 < i < len(rows)-1
                and (texts[i].strip() != 'На' or texts[i+1].lstrip()[:1].isupper())
                and re.search(r'[.!?…]$', texts[i-1].strip())):
            cue = by_id[row['id']]
            left, right = by_id[rows[i-1]['id']], by_id[rows[i+1]['id']]
            if (cue['start']-left['end'] >= 1 and right['start']-cue['end'] >= 1
                    and .2 <= cue['end']-cue['start'] <= .9 and (cue.get('probability') or 0) >= .85
                    and not any(c['id'] != cue['id'] and c['end'] > left['end'] and c['start'] < right['start']
                                for c in active)):
                row['text'] = 'Держи!'


def add_context(rows, active):
    """Infer a topic from nearby recognized speech in the same window."""
    by_id = {c['id']: c for c in active}
    for i, row in enumerate(rows):
        if row['language'] not in ('ru','rus'):
            continue
        cue = by_id[row['id']]
        if cue.get('boundary_after') == 'question':
            row['text'] = row['text'].rstrip(' ,') + '?'
        elif cue.get('boundary_after') == 'tag':
            row['text'] = re.sub(r'^(не \S+) (.+) да$',r'\1. \2, да?',row['text'],flags=re.I)
        nearby = [row['text']]
        for j in (i-1, i+1, i-2, i+2):
            if not 0 <= j < len(rows) or rows[j]['language'] != row['language']:
                continue
            other = by_id[rows[j]['id']]
            gap = max(cue['start'], other['start']) - min(cue['end'], other['end'])
            if 0 <= gap < 8:
                nearby.append(other['text'])
        topic = next((t for line in nearby for t,p in TOPICS.items() if t != CALL and re.search(p,line,re.I)),None)
        if topic is None:
            # Require a phone and a call within earshot. A lone "звонили"
            # could just as easily be somebody ringing the doorbell.
            local = ' '.join(r['text'] for r in rows if r['language']==row['language']
                             and abs(by_id[r['id']]['start'] - cue['start']) < 18)
            if re.search(r'\bтелефон\w*',local,re.I) and re.search(TOPICS[CALL],local,re.I):
                topic = CALL
        # Follow a job question across short replies, but never infer an
        # occupation from a location unless an earlier question supports it.
        if topic == WORK and not any(re.search(TOPICS[WORK],prior['text'],re.I)
                for prior in rows[max(0,i-3):i+1] if prior['language']==row['language']
                and 0 <= cue['start']-by_id[prior['id']]['start'] < 10):
            topic = None
        if topic:
            row['context'] = topic

def says_more(source, english):
    """True when the English holds more than the line: the translator went on with the lines around it ("How does coffee affect the
    heart?" came back with the answer of the next speaker). 129 good pairs stayed within twice the words plus 3."""
    count = lambda text: len(re.findall(r"[\w’'-]+", str(text)))
    return count(english) > 2 * count(source) + 6


_LOCATION = re.compile(
    r"\b(?:in|into|on|onto|at|under|behind|beside|inside|outside|across|near|past|through) "
    r"(?:the|my|your|his|her|our|their|its) ([a-z]+)\b(?=\s*(?:[.!?…—]|$))")


def lost_detail(english, shorter):
    """Catch a clipped clause in a timing retry. Leave genuine rephrasings alone."""
    full, brief = (' '.join(s.lower().replace('’', "'").split()) for s in (english, shorter))
    # An address followed by a command and a separate thought. Only reject
    # a deletion: the retry goes straight from the address to the remaining
    # thought, without retaining the action, its object, or any new wording.
    command = re.fullmatch(
        r"([a-z]+), (bring|take|leave|keep|send|call|tell|give|show|move|open|close) "
        r"(?:my|your|his|her|our|their|the) ([a-z]+)(?: [a-z]+)?, (.+)", full)
    if command and brief.startswith(command[1] + ', '):
        rest = re.findall(r"[\w']+", brief[len(command[1])+2:])
        tail = re.findall(r"[\w']+", command[4])
        if (rest and tail and rest[0] == tail[0] and set(rest) <= set(tail)
                and command[2] not in rest and command[3] not in rest):
            return True
    # A whole location or target vanished after the same lead-in. Compare
    # through the clause boundary so a moved object or paraphrase can pass.
    for match in _LOCATION.finditer(full):
        lead = full[:match.start()].rstrip()
        if (lead and match[1] not in ('end', 'meantime', 'moment', 'time', 'way')
                and re.match(re.escape(lead) + r'(?=[.!?…—]|$)', brief)
                and not re.search(r'\b' + match[1] + r'\b', brief)):
            return True
    # "Everyone needs it" -> "Everyone needs." is an unfinished thought.
    original = re.fullmatch(r"(.+\b(?:need|needs|needed|want|wants|wanted)) "
                            r"(?:it|them|one|something|someone)[.!?…]*", full)
    return bool(original and brief.rstrip('.!?…') == original[1])


def short_question(source, english, shorter):
    """Repair a literal fragment only when the full question supplies the grammar."""
    ru, full, brief = (' '.join(s.replace('’', "'").split()) for s in (source, english, shorter))
    # A bare "want" cannot stand in for the omitted infinitive. Require the
    # same auxiliary and subject, with no explicit object or further clause.
    if (re.fullmatch(r'(?:а )?(?:за)?(?:хочу|хочешь|хочет|хотим|хотите|хотят) ли '
                     r'(?:я|ты|он|она|вона|мы|вы|они)\?', ru, re.I)
            and re.fullmatch(r'(?:Will|Would|Do|Does|Did) (?:I|you|he|she|we|they) want\?', brief)
            and full in (brief[:-1] + ' to?', brief[:-1] + ' to, though?')):
        return brief[:-1] + ' to?'
    # A negative echo repeats the speaker's auxiliary. Do not turn a
    # how-to question, a named object or a second clause into an echo.
    if (brief.lower() == 'how not?' and re.fullmatch(
            r'(?:а |ну )?как(?: же)?,? не (?:надо|нужно|[а-яё]+(?:ешь|ёшь|ишь|ете|ёте|ите)(?:ся|сь)?)\?',
            ru, re.I)):
        echo = re.fullmatch(
            r"How come (you (?:don't|won't|can't|couldn't|wouldn't)) "
            r"[a-z]+(?: (?:it|that|this))?\?", full)
        if echo:
            return echo[1].capitalize() + '?'
    # A first-person question about purpose, with an implicit object.
    # Keep third-party questions and explicit objects with the translator.
    purpose = re.fullmatch(r'(?:а |ну )?(?:на что|зачем)(?: же)? (мне|нам)\?', ru.lower())
    if purpose:
        subject, obj = ('I', 'me') if purpose[1] == 'мне' else ('we', 'us')
        if (brief.lower() == 'what for ' + obj + '?' and
                re.fullmatch(r'What (?:do|would) ' + subject + r' (?:need|want) (?:it|that|this) for\?', full)):
            return 'What for?'
    return shorter


def alone(row):
    """The request for a line without its neighbours: nothing to go on with."""
    prepared = request(row)
    return {k: prepared[k] for k in ('text', 'language') if k in prepared}


def request(row, **budgets):
    result = {k:row[k] for k in ('text','language','context','before','after') if k in row} | budgets
    # Do not leak the interviewee's answer into a question. A short
    # elliptical question can still need the preceding line ("Why?").
    if result.get('language') in ('ru','rus') and '?' in result.get('text',''):
        result.pop('after',None)
        if (len(result['text'].split()) >= 3
                and not re.search(r'\b(?:он[аои]?|н?е(?:го|му|й|ё|е)|н?и(?:х|м|ми)|нём|нем|ней)\b', result['text'], re.I)
                and re.match(r'^(?:(?:а|ну)\s+)?(?:где|что|как|когда|кто|сколько|куда|почему|откуда)\b',
                         result['text'], re.I)):
            result.pop('before',None)
            result.pop('context',None)
    # Resolve malformed ASR only when an oath precedes the conditional and
    # the reply asks about belief. Keep the recorded words for the audit.
    if (result.get('language') in ('ru','rus')
            and re.fullmatch(r'если (?:я )?пришу[.!…]*', result.get('text',''), re.I)
            and re.search(r'\b(?:клянусь|присягаю|поклянись|покарает|покарают|присягни(?:сь)?)\b',
                          result.get('before') or '', re.I)
            and re.search(r'\b(?:верю|веришь|верите|поверил[аи]?)\b', result.get('after') or '', re.I)):
        result['text'] = re.sub(r'пришу', 'вру', result['text'], flags=re.I)
    return result

_NEGATIVE = re.compile(r"\b(?:no|not|never|cannot|without|insufficient|nope|avoid|against|disagree\w*|"
                       r"disapprov\w*|skip|omit|refrain|stop|leave out|hold off|keep from)\b|n['’]t\b", re.I)
_NEG_COMMAND = re.compile(r'^(?:пожалуйста,\s*)?не\s+(?:[а-яё]+(?:йте|ьте|ай|уй)|'
                          r'(?:клад|бер|говор|звон|включ|выключ|уход|спеш|сол)ите)\b', re.I)
_PRICE_RANGE = re.compile(r'\bот\s+(\d+)\s+до\s+(\d+)\s+тысяч[аи]?\b', re.I)
_CORRECTION = re.compile(r'\bв\s+(\w+),?\s+(?:а\s+)?не\s+в\s+(\w+)\b', re.I)
_HOURS = dict(zip('час два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать'.split(),
                  'one two three four five six seven eight nine ten eleven twelve'.split()))
_CHANGE = dict(zip('ста двухсот трехсот четырехсот пятисот шестисот семисот восьмисот девятисот'.split(),
                   'one two three four five six seven eight nine'.split()))
_KEEP_CHANGE = re.compile(r'^(?:спасибо[,.!]?\s+)?сдачи\s+не\s+(?:надо|нужно)(?=[.! …,]*$)',re.I)


def _facts(text):
    """Source-derived constraints for a short retry. Don't include previous model responses."""
    facts = []
    if re.search(r'\bполтор[аы]\b', text, re.I):
        facts.append('one and a half')
    for low, high in _PRICE_RANGE.findall(text):
        facts.append('from %s,000 to %s,000' % (low, high))
    for sign, n in re.findall(r'\b(минус|плюс)\s+(\d+)\b', text, re.I):
        facts.append(('minus ' if sign.lower() == 'минус' else 'plus ') + n)
    for n, unit in re.findall(r'\b(\d+)\s+(тысяч[аи]?|грамм(?:а|ов)?|минут[уы]?)\b', text, re.I):
        facts.append(n + ' ' + ('thousand' if unit.lower().startswith('тыс') else
                                'grams' if unit.lower().startswith('гр') else 'minutes'))
    if _NEG_COMMAND.match(text) and not text.rstrip().endswith('?'):
        facts.append("a prohibition (do not)")
    if re.search(r'\bне соглас(?:ен|на|ны)\b', text, re.I):
        facts.append('disagreement')
    for yes, no in _CORRECTION.findall(text.lower()):
        if yes in _HOURS and no in _HOURS:
            facts.append('at %s, not %s' % (_HOURS[yes], _HOURS[no]))
    for amount in re.findall(r'\bсдач[ауи]\s+с[о]?\s+(\w+)\b', text.lower().replace('ё','е')):
        if amount in _CHANGE:
            facts.append('change for %s hundred' % _CHANGE[amount])
    return facts


def _number_problem(source, english):
    text = normalize(source).lower().replace('ё','е')
    plain = re.sub(r'(?<=\d)[, \u00a0](?=\d{3}\b)', '', english.lower())
    for n in re.findall(r'\bплюс\s+(\d+)\b', text):
        if re.search(r'(?:\bminus\s+|[-−]\s*)'+n+r'\b|\b'+n+r'\s*(?:degrees )?below zero',plain):
            return 'changed_sign'
    for low, high in _PRICE_RANGE.findall(text):
        if not re.search(r'\b'+low+r'(?:000|\s*(?:thousand|k))?\s*(?:to|and|[-–—])\s*'
                         r'(?:[$€£₽]\s*)?'+high+r'(?:000|\s*(?:thousand|k))\b',plain):
            return 'changed_range'
    for amount in re.findall(r'\bсдач[ауи]\s+с[о]?\s+(\w+)\b', text):
        if amount in _CHANGE:
            digit = list(_CHANGE).index(amount)+1
            if not re.search(r'\b(?:%d00|%s hundred)\b' % (digit, _CHANGE[amount]), plain):
                return 'changed_amount'
    # Compare explicit quantities by unit. Leave spelled-out English, conversions,
    # fractions and ranges alone when the corresponding value is uncertain.
    for ru, en in ((r'грамм(?:а|ов)?',r'g(?:rams?)?'), (r'минут[уы]?',r'min(?:ute)?s?'),
                   (r'руб(?:ль|ля|лей)',r'rou?bles?|rub'), (r'килограмм(?:а|ов)?',r'kg|kilograms?')):
        wanted = re.findall(r'(?<![\d.,-])\b(\d+)\s*(?:'+ru+r')\b',text)
        got = re.findall(r'(?<![\d.,-])\b(\d+)\s*(?:'+en+r')\b',plain)
        if wanted and len(wanted)==len(got) and sorted(wanted)!=sorted(got):
            return 'changed_quantity'
    for yes, no in _CORRECTION.findall(text):
        if yes in _HOURS and no in _HOURS:
            correct = r'(?:'+_HOURS[yes]+'|'+str(list(_HOURS).index(yes)+1)+r')\b'
            if re.search(r"\bnot\s+(?:at\s+)?"+correct, plain):
                return 'reversed_correction'
    return None


# In Russian the person feeling affection is dative. The verb agrees with
# the person being liked. Restrict deterministic wording to complete clauses
# with unambiguous agreement. Modifiers and compound sentences stay neural.
_LIKED = {
    'нравлюсь': ('я', 'me'), 'нравишься': ('ты', 'you'),
    'нравимся': ('мы', 'us'), 'нравитесь': ('вы', 'you'),
}
_WHO_LIKES = re.compile(
    r'(?:а |ну )?кому (?:же |ж )?(?:(я|ты|мы|вы) )?(не )?(по)?(нравлюсь|нравишься|нравимся|нравитесь)\s*[?!]*', re.I)
_PROPOSAL = re.compile(
    r'(?:(?P<lead>.+?)(?P<separator>[,;:!…—.])\s*)?(?:я\s+)?'
    r'(?:прошу (?:у (?:тебя|вас) |(?:вас|тебя) )?(?:(?:вашей|твоей) руки|руки|руку) и сердц[ае]'
    r'|предлагаю (?:вам |тебе )?(?:свою )?руку и сердце)[.!…]*', re.I)


def spoken_clause(source):
    """Return (text still needing translation, protected English ending) or None."""
    text = ' '.join(source.split())
    match = _WHO_LIKES.fullmatch(text.lower())
    if match:
        subject, negative, future, verb = match.groups()
        expected, obj = _LIKED[verb]
        if subject and subject != expected:
            return None
        phrase = ("Who wouldn't like " if negative else "Who will like ") if future else (
            "Who doesn't like " if negative else "Who likes ")
        return '', phrase + obj + '?'
    proposal = _PROPOSAL.fullmatch(text)
    if proposal:
        prefix = (proposal['lead'] or '').strip()
        # A quoted proposal belongs to the person being quoted. Let the
        # translator handle the complete utterance and its reporting verb.
        if (proposal['separator'] in (':', '—') or
                re.search(r'\b(?:не|ни|если|что|будто|якобы|никогда|говор\w*|сказ\w*|спрос\w*|'
                          r'ответ\w*|повтор\w*|крикн\w*|шепн\w*)\b', prefix, re.I)):
            return None
        return prefix, 'Will you marry me?'
    return None


def spoken_problem(source, english):
    clause = spoken_clause(source)
    if not clause:
        return None
    _, ending = clause
    if ending == 'Will you marry me?':
        if not re.search(r'\b(?:marry me|hand in marriage|marriage proposal|propose to you)\b', english, re.I):
            return 'lost_marriage_proposal'
    else:
        if bool(_NEGATIVE.search(ending)) != bool(_NEGATIVE.search(english)):
            return 'changed_polarity'
        obj = ending.split()[-1].rstrip('?')
        if not re.search(r'\blikes?\s+' + obj + r'\b', english, re.I):
            return 'reversed_liking'
    return None


def performed_french(text):
    """Protect a performed French passage transcribed phonetically in Cyrillic.

    Require three different French anchors, including an address or greeting.
    Normal Russian conversation containing an occasional loanword stays eligible.
    """
    words = set(re.findall(r'[а-яё]+', text.lower()))
    greeting = words & {'мадемуазель','мадмуазель','мамзель','манмазель','месье','мадам','бонжур','бонжюр','манжур'}
    markers = words & {'мерси','пардон','муа','боку','месье','мадемуазель','мадмуазель','манмазель',
                       'мадам','мамзель','бонжур','бонжюр','манжур','сильвупле','оревуар'}
    if not greeting or len(markers) < 3 or len(words) > 16:
        return False
    return not (words & {'я','ты','вы','мы','он','она','они','не','нет','мне','вам','вас','что','как','это','и','но','да',
                         'говорит','сказал','сказала','перевод','означает','значит','будет','только','по','за','на','для'})


# An ASR comma can separate the verb from its object. Across a comma
# require a demonstrative phrase qualified by a subordinate clause. A
# literal reference to death followed by a new sentence stays untouched.
_LOVE_INTENSIFIER = re.compile(
    r'\b(я|ты|мы|вы|он|она|они)\s+смерть\s+(?:как\s+)?(люб(?:лю|ишь|ит|им|ите|ят))'
    r'(?=\s+[а-яё]|,\s+(?:такие|такое|такую)\s+[а-яё-]+'
    r'(?:\s+(?:о|об|про|с|из|для)\s+(?:[а-яё-]+\s+)?[а-яё-]+)?,\s*чтобы?\b),?', re.I)


def answered_question(source, english):
    """A standalone question turned into a first-person reply is unsafe."""
    return (bool(re.fullmatch(r'[^.!?…]+\?[!?…]*', source.strip())) and '?' not in english
            and bool(re.match(r"^[\s\"“—-]*(?:(?:well|oh|actually)[, ]+)?(?:yes|no|i|we)\b",english,re.I))
            and not re.match(r"^(?:no (?:one|more|other)|i wonder\b)",english,re.I))


# A translator can write a mark and then its name ("..., comma."). "Period",
# "full stop", "dash" and "colon" are ordinary words too, so they stay.
_MARKS = r'(?:comma|semicolon|question mark|exclamation (?:mark|point)|ellipsis)'
_POINTS = r'[,;:.!?…—–]'
# How a Russian speaker names a mark. A line that does so keeps its wording.
_NAMED_MARK = re.compile(
    r'запят|многоточ|троеточ|три точки|вопросительн|восклицательн|препинан|пунктуац|'
    r'\bзнак\w* (?:вопрос|восклиц)|\bкомм[аеуы]\b|'
    r'\bcomma|semicolon|question mark|exclamation|ellipsis', re.I)


def _marks_unsaid(source, language):
    """A Russian line that names no punctuation mark. Other languages are never checked."""
    return language in ('ru', 'rus') and not _NAMED_MARK.search(source)


def spoken_marks(source, english, language='ru'):
    """Drop the name of a punctuation mark that stands alone between marks. Any other wording stays untouched."""
    if not _marks_unsaid(source, language):
        return english
    def closing(match):
        lead, before, said, after = match.groups()
        if re.search(r'[.!?…]', before) or (after and not re.search(r'[.!?…]', after)):
            return lead + before
        if '?' in after:
            return after
        if said.lower().endswith('question mark'):
            return '?'
        if re.search(r'exclamation \w+$', said, re.I):
            return '!'
        return after or lead + before
    repaired = re.sub(r'(\s*)(%s+)((?:\s*\b%s\b\s*%s+)*\s*\b%s\b)\s*(%s+|(?=["”’)]|$))' %
                      (_POINTS, _MARKS, _POINTS, _MARKS, _POINTS), closing, english, flags=re.I)
    return repaired if re.search(r'\w', repaired) else english


def stray_mark(source, english, language='ru'):
    """A mark's name that spoken_marks cannot safely remove: nothing else is left, or it is run into the line."""
    if _marks_unsaid(source, language) and re.search(
            r'^\W*%s\W*$|^\W*comma\s*%s|\bcomma\W*$' % (_MARKS, _POINTS), spoken_marks(source, english, language), re.I):
        return 'spoken_punctuation'
    return None


def problem(source, english):
    """Reject definite errors before budgeting a second take or speaking it."""
    if answered_question(source, english):
        return 'answered_question'
    issue = stray_mark(source, english)
    if issue:
        return issue
    if _LOVE_INTENSIFIER.search(source) and re.search(r'\bloves?\s+death\b', english, re.I):
        return 'literal_intensifier'
    issue = spoken_problem(source, english)
    if issue:
        return issue
    # A single spoken turn should never contain a separate explanatory paragraph.
    # Reject instead of splitting it and guessing which part is the dialogue.
    if re.search(r'\n\s*\n', english) and '\n' not in source:
        return 'translator_meta_text'
    if _KEEP_CHANGE.match(source) and re.search(r'\b(?:to change|changing) (?:any|some)thing\b',english,re.I):
        return 'wrong_sense_of_change'
    if re.search(r'\bполтор[аы]\b', source, re.I) and re.search(
            r'\b(?:just|a little|slightly) (?:over|more than) (?:a|one)\b', english, re.I):
        return 'lost_fraction'
    if re.match(r'^(?:ты|вы)\s+же\s+не\s+забыл[аи]?\b',source,re.I) and re.match(
            r"^didn['’]t you forget\b",english,re.I):
        return 'reversed_question'
    if re.search(r'(?i)\b(?:here(?: is|.s) (?:the |your )?(?:english |translated )?(?:line|translation)|'
                 r'idiomatic spoken english|output only the translation|context only:|^translation:)', english):
        return 'translator_meta_text'
    for _, expected in names(source):
        if not re.search(r'(?<!\w)'+re.escape(expected).replace(r'\-',r'[- ‑]')+r'(?!\w)',english,re.I):
            return 'place_name_changed'
    reason = _number_problem(source, english)
    if reason:
        return reason
    # Check unambiguous negative temperatures and amounts in thousands.
    # Allow both "200 thousand" and "200,000" without guessing a currency.
    for n in re.findall(r'\bминус\s+(\d+)\b',source,re.I):
        if not re.search(r'(?:\b(?:minus|negative)\s+|[-−]\s*)'+n+r'\b|\b'+n+r'\s*(?:degrees )?below zero',english,re.I):
            return 'lost_negative_number'
    for n in re.findall(r'(?<![.,\d])\b(\d{2,})\s+тысяч[аи]?\b',normalize(source),re.I):
        if not re.search(r'\b'+n+r'(?:[ ,]?000\b|\s*(?:thousand|k)\b)',english,re.I):
            return 'changed_thousands'
    if re.search(r'\bне соглас(?:ен|на|ны)\b',source,re.I) and re.search(r'\b(?:i|we|they|he|she)\s+agree(?:s|d)?\b',english,re.I) and not _NEGATIVE.search(english):
        return 'reversed_agreement'
    if ((_NEG_COMMAND.match(source.strip()) and not source.rstrip().endswith('?')) or
            re.match(r'^\s*(?:нет\b|не (?:хват|буд|мог(?!ли бы)|надо|нуж|рекоменд))',source,re.I)
            or re.search(r'\bне (?:рекомендую|будем делать)\b',source,re.I)):
        if not _NEGATIVE.search(english):
            return 'lost_negative'
    return None

# Use case-insensitive inflections, without rewriting the stored transcript.
# The two recognition variants are only accepted with geographic evidence.
_NAMES = (
    (r'уф[аеуы]|уфой', 'Ufa'),
    (r'омск[аеу]?', 'Omsk'),
    (r'чит[аеуы]|читой', 'Chita'),
    (r'улан\s*[-‑ ]\s*удэ', 'Ulan-Ude'),
    (r'владивосток[аеу]?', 'Vladivostok'),
    (r'приамурь[еяю]|приамури[еяюи]|приамурьем', 'Amur region'),
    (r'приморь[еяю]|приморск\w+ кра[йяею]', 'Primorsky Krai'),
    (r'оймякон[аеу]?', 'Oymyakon'),
    (r'эвенки[яиую]', 'Evenkia'),
)

def names(text):
    terms = list(_NAMES)
    if re.search(r'якутии|полюс\w* холода',text,re.I):
        terms.append((r'имикон[аеу]?', 'Oymyakon'))
    if re.search(r'красноярск\w+ кра',text,re.I):
        terms.append((r'ивенки[яиую]', 'Evenkia'))
    return [(m.group(), en) for pat,en in terms
            for m in [re.search(r'\b(?:'+pat+r')\b',text,re.I)] if m]

INSTRUCTION = ('Dub this Russian speech into English: say it the way a native speaker really would, natural and idiomatic, with '
               'contractions where appropriate. Match the speaker’s level of formality. Avoid adding slang or enthusiasm. '
               'Use plain standard English, never an invented dialect or nonstandard grammar. '
               'Translate only the current line. A reply may be spoken by a different person. Keep short replies brief. '
               'The text comes from a speech recognizer, so punctuation may be missing or mark only a pause, and a word '
               'may be misheard. Never write out the name of a punctuation mark unless the speaker says it. '
               'Someone being spoken to stays spoken to: keep names used as address, and keep who is I, you, he, she or they. '
               'Drop stutters, repeated words and empty fillers, but keep the whole meaning, the tone, who did what, '
               'names, brands, questions, negatives and numbers. Never turn praise into criticism or the reverse. '
               'Keep digits as digits. Do not invent missing words. Output only the translation.')

# Why the translation retry is asked, by the code of nonverbal.translation_artifact_reason. Only the code crosses the RPC.
# One line each, and no longer than the word budget it can replace in an over-long prompt (language.translate_batch).
RETRY_NOTES = {
    'cyrillic_in_english': 'The last translation contained Cyrillic. Romanize names only. '
                           'Translate all the rest, using only English letters.',
    'transliteration_not_translation': 'The last answer only spelled the words in Latin letters. Romanize names only. '
                                       'Give the meaning of the rest in English.',
}

# Calling someone by the short spoken form of a name: "Жень!" is Zhenya, not a word to translate ("Jeez!" on 2026-12-18).
_CALLED = dict(pair.split(':') for pair in (
    'Жень:Женя Надь:Надя Надюш:Надюша Коль:Коля Саш:Саша Маш:Маша Миш:Миша Паш:Паша Даш:Даша Наташ:Наташа Лёш:Лёша Леш:Лёша '
    'Кать:Катя Тань:Таня Вань:Ваня Сань:Саня Оль:Оля Юль:Юля Галь:Галя Валь:Валя Толь:Толя Петь:Петя Мить:Митя Вить:Витя '
    'Серёж:Серёжа Сереж:Серёжа Серёг:Серёга Дим:Дима Тём:Тёма Рит:Рита Нин:Нина Зин:Зина Ир:Ира Лен:Лена Вов:Вова Лар:Лара '
    'Люд:Люда Люсь:Люся Ась:Ася Ась:Ася Вер:Вера Гриш:Гриша Юр:Юра Гош:Гоша Ксюш:Ксюша Настюх:Настя Насть:Настя Лиз:Лиза '
    'Андрюх:Андрюха Андрюш:Андрюша Танюш:Танюша Катюш:Катюша Ванюш:Ванюша Мам:Мама Пап:Папа Бабуль:Бабуля Дедуль:Дедуля').split())
_CALLED_NAME = re.compile(r'(?<![\w-])(%s)(?=\s*(?:[,!?.…]|$))' % '|'.join(_CALLED))


def normalize(text):
    """Normalize spoken quantities and polite address for the translator."""
    # Older courtship dialogue. Recognition sometimes drops the ending of
    # "дочерью". Spell out the reciprocal sense for the English translator.
    text = re.sub(r'\bмы\s+любимся\s+с\s+вашей\s+(?:дочерью|дочкой|дочь)\b',
                  'мы с вашей дочерью любим друг друга', text, flags=re.I)
    # A colloquial intensifier before love + its object. Literal love of
    # death, a quoted noun, or a sentence ending at the verb stays intact.
    text = _LOVE_INTENSIFIER.sub(r'\1 очень \2', text)
    text = _CALLED_NAME.sub(lambda m: _CALLED[m.group(1)], text)
    if _KEEP_CHANGE.match(text):
        text = re.sub(r'\bсдачи\s+не\s+(?:надо|нужно)\b','оставьте сдачу себе',text,flags=re.I)
    text = re.sub(r'^(?:Девушка|Молодой человек),\s*(?:под)?скажите,\s*пожалуйста,\s*',
                  'Извините, ',text,flags=re.I)
    text = re.sub(r'^Как вы думаете,\s*','По вашему мнению, ',text,flags=re.I)
    text = re.sub(r'\bв районе (?=\d+\b(?!\s*[-‑]?[а-яё]\b|\s*[-‑]))', 'примерно ',text,flags=re.I)
    text = re.sub(r'\bне на (?:всю|широкую) ногу шиковать\b','не жить так роскошно',text,flags=re.I)
    text = re.sub(r'\bне шиковать\b','не тратить деньги на роскошь',text,flags=re.I)
    text = re.sub(r'\bхватало бы в целом на жизнь\b','можно было бы на эти деньги прожить',text,flags=re.I)
    # A reminder expects confirmation. Keep the opposite question ("didn't
    # you forget ...?") out of the source rephrasing. Only finite что-clauses.
    text = re.sub(r'^ты же не забыл[а]?(?=,?\s+что\b)','Ты ведь помнишь',text,flags=re.I)
    text = re.sub(r'^вы же не забыли(?=,?\s+что\b)','Вы ведь помните',text,flags=re.I)
    # Без запятой "да" усиливает отрицание. "Да, нет" can be a list of separate answers.
    text = re.sub(r'^да\s+нет(?=,|\s+наверное\b|[.!…]*$)','Нет',text,flags=re.I)
    text = re.sub(r'^нет,?\s*наверное(?=[.!…]*$)','Наверное, нет',text,flags=re.I)
    text = re.sub(r'^Откуда (ты|вы) знае(шь|те)\?$',r'Как \1 об этом знае\2?',text,flags=re.I)
    text = re.sub(r'\b(тысяч|миллионов)\s+(\d+)(?=[,.!?…]|$|\s+(?:минимум|максимум|рублей|долларов|евро)\b)',
                  r'около \2 \1',text,flags=re.I)
    def quantity(match):
        return 'около %d тысяч' % (100*_HUNDREDS.index(match[1].lower()))
    text = re.sub(r'\bтысяч ('+'|'.join(_HUNDREDS[1:])+r')(?=[,.!?…]|$|\s+(?:рублей|долларов|евро)\b)',
                  quantity,text,flags=re.I)
    # Rejoin a split compound. No compound continues with "это": that hyphen is a dash or a pause.
    return re.sub(r'(?<=[а-яё])\s+-\s*(?!эт(?:о|а|и|от)\b)(?=[а-яё])','-',text,flags=re.I)

def prompt(text, context='', maximum=None, minimum=None, before='', after='', note=''):
    parts = [INSTRUCTION]
    if '?' in text:
        after = ''
        parts.append("Translate each question as a question ending in a question mark. Never answer it.")
    if before or after:
        parts.append('The line may start or end in the middle of a sentence; then the English does too, and the lines join up.')
    # The recognizer writes the same dash for a definition and for a breath after a name.
    if re.search(r'[а-яё]\s*[-–—]\s*это\b',text,re.I):
        parts.append('The dash before "это" may be a real dash or only a pause. Judge by the sense and the nearby lines: if the '
                     'words before it address someone, keep them as address; if they are what is being described, keep them '
                     'as the subject.')
    if re.search(r'\b(?:по)?куражиться\b',text,re.I):
        parts.append("Use the sense of having fun or showing off, depending on the tone.")
    if re.fullmatch(r"\s*(?:ну[, ]+)?(?:пошли|поехали)(?:[, ]+(?:тебе )?говорю)?[.!… ]*",text,re.I):
        parts.append("This is a spoken invitation or an impatient command to go. Keep it brief.")
    if re.fullmatch(r"\s*класс\s*!+\s*",text,re.I):
        parts.append("As an exclamation of approval use a natural equivalent such as Great!")
    if maximum:
        parts.append("Rephrase to fit comfortably. Never cut off a sentence or pad it to fill time.")
        parts.append('Aim for %s%d words without changing meaning.' %
                     (('%d-' % minimum) if minimum else 'at most ',maximum))
        facts = ', '.join(_facts(normalize(text)))
        if facts and len(facts) <= 112:
            parts.append('Preserve these facts even if it takes more words: '+facts+'.')
    elif minimum:
        parts.append('Use at least %d words only if natural.' % minimum)
    terms = names(text)
    if terms:
        parts.append('Names: '+', '.join(src+' = '+en for src,en in terms))
    if context in TOPICS:
        parts.append('Situation: '+context+'.')
    if context == WORK:
        text = re.sub(r'\bиз банковской(?=[.!?,]| у нас|$)',
                      'из банковской сферы',text,flags=re.I)
        text = re.sub(r'^Я (?=на (?:заводе|фабрике|стройке|почте)[.!…]*$)',
                      'Я работаю ',text,flags=re.I)
    if context == EXPENSES:
        text = re.sub(r'^База(?=\s+\d+[.!…]*$)','Базовые расходы —',text,flags=re.I)
        text = re.sub(r'\bбыло бы комфортно вам\b','вам было бы комфортно жить',text,flags=re.I)
    if re.search(r'\bполтор[аы]\b', text, re.I):
        parts.append('Полтора or полторы means exactly one and a half. Preserve the quantity.')
    if context == 'ordering food at a restaurant' and re.search(r'\bвод[ауые]\s+без газа\b',text,re.I):
        parts.append('Вода без газа means still water. Use that term without further explanation.')
    if context == 'cooking instructions' and re.search(r'\bмарл[яюеи]\b',text,re.I):
        parts.append('In cooking марля is cheesecloth.')
    if context == CALL:
        parts.append('The phone is "it". For an omitted plural subject use "they" for the callers.')
        # Physical handling of a handset disambiguates the masculine
        # pronoun. A location question by itself could refer to a person.
        handling = r'(?:положить|засунуть|сунуть|спрятать|уронить|зарядить|выключить|включить|подключить)'
        if (re.search(r'\bего\s+'+handling+r'\b',text,re.I)
                and re.search(r'\bгде он\b',text,re.I)):
            text = re.sub(r'\bгде он\b','где телефон',text,flags=re.I)
        # Make unmarked third-person plural explicit only where there is
        # no Russian subject or direct address. Never change a named caller.
        if not re.search(r'\b(?:вы|мы|они|кто|ты|я)\b',text,re.I):
            text = re.sub(r'^(?:А )?что,?\s+(?=хотели\b|спрашивали\b)','Что они ',text,flags=re.I)
            text = re.sub(r'^(?:А )?что,\s+(?=звонили\?)','Они ',text,flags=re.I)
            text = re.sub(r'^(?=не сказали\b|спрашивали\b|звонили\b)','Они ',text,flags=re.I)
        if re.search(r'спрашивали (тебя|вас|меня|его|ее|её)\b',text,re.I):
            parts.append('On the phone спрашивали means asked to speak to someone.')
    if re.search(r'\bсырник[аио]\w*',text,re.I):
        parts.append('Сырники are cottage cheese pancakes.')
    if note: parts.append(note)
    if before: parts.append('\nJust before (already dubbed, only to understand): '+before[-BEFORE_CHARS:])
    if after: parts.append('Just after (comes next, only to understand): '+after[:AFTER_CHARS])
    parts.append(('\nDub only this line:\n' if before or after else '\n')+normalize(text))
    return '\n'.join(parts)
