"""Cross-check one unusually long Russian word against two readings of the source."""
from difflib import SequenceMatcher
from pathlib import Path
import re
from statistics import median
import tempfile

from .process import Cancelled
from .word_review import isolated, token


_UNSAFE = ('singing', 'nonverbal', 'overlapped', 'unclear', 'recognition_pass')
_NUMBER = re.compile(r'(?:ноль|нуль|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|'
                     r'десят|двадц|тридц|сорок|пятнадц|сто|тысяч|миллион|полтор|перв|втор|трет)')


def _lexical(word):
    text = word['text'].strip()
    return (re.fullmatch('[а-яё]+', text) and not text.startswith(('не', 'ни', 'без'))
            and not _NUMBER.match(text) and text not in ('нет', 'да', 'ли', 'но', 'или'))


def _candidates(segments, turns, origin, start, end):
    for i, seg in enumerate(segments):
        words = seg.get('words') or []
        if (len(words) < 3 or any(seg.get(k) for k in _UNSAFE) or seg.get('language', 'ru') not in ('ru', 'rus')
                or (seg.get('no_speech_probability') or 0) > .4
                or ' '.join(seg['text'].split()) != ' '.join(w['text'].strip() for w in words)):
            continue
        typical = median(w['end'] - w['start'] for w in words)
        for j in range(1, len(words)-1):
            left, word, right = words[j-1:j+2]
            width = word['end'] - word['start']
            # GigaAM assigns a constant word probability. Look for unusually
            # long tokens in otherwise quick dialogue instead of ranking it.
            if (width < .65 or (width < 1.15 and width < 2.5 * typical)
                    or len(token(word)) < 7 or not _lexical(word)):
                continue
            a, b = origin + left['start'], origin + right['end']
            if (not start <= a < b <= end or b-a > 5 or not isolated(turns, a, b)
                    or left['end'] > word['start'] or word['end'] > right['start']
                    or not all(re.fullmatch('[а-яё-]+', token(w)) for w in (left, right))
                    or token(left) == token(right) or max(len(token(left)), len(token(right))) < 3):
                continue
            yield width, i, j


def _reading(rows, offset, left, target, right):
    """Return a unique timed word or split between the same unambiguous anchors."""
    if any(any(row.get(k) for k in _UNSAFE) or (row.get('no_speech_probability') or 0) > .4
           or row.get('language', 'ru') not in ('ru', 'rus') for row in rows):
        return None
    words = [dict(w, start=w['start']+offset, end=w['end']+offset)
             for row in rows for w in row.get('words') or []]
    before = [i for i,w in enumerate(words) if token(w) == token(left) and abs(w['end']-left['end']) < .13]
    after = [i for i,w in enumerate(words) if token(w) == token(right) and abs(w['start']-right['start']) < .13]
    if len(before) != 1 or len(after) != 1 or not 2 <= after[0]-before[0] <= 4:
        return None
    part = words[before[0]:after[0]+1]
    middle = part[1:-1]
    if (abs(middle[0]['start']-target['start']) > .13 or abs(middle[-1]['end']-target['end']) > .13
            or any((w.get('probability') or 0) < .75 or w['end']-w['start'] < .05 for w in part)
            or any(a['end'] > b['start'] for a,b in zip(part,part[1:]))
            or any(not _lexical(w) or token(w) in (token(left), token(right)) for w in middle)):
        return None
    letters = ''.join(map(token, middle))
    if letters == token(target) and len(middle) == 1:
        return None
    if SequenceMatcher(None, token(target), letters).ratio() < .6:
        return None
    return middle


def _original(original, rate, start, stop, folder, client):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    clip = original[round(start*rate):round(stop*rate)].mean(axis=1)
    if not len(clip) or not np.isfinite(clip).all() or np.max(np.abs(clip)) < 1e-4:
        return []
    with tempfile.TemporaryDirectory(dir=folder, prefix='crosscheck-') as tmp:
        path = Path(tmp) / 'source.wav'
        sf.write(str(path), resample_poly(clip, 1, 3), 16000, subtype='PCM_16')
        rows, info = client.speech(path, 'ru', vad=False)
        return rows if info.get('language') == 'ru' else []


def recover(segments, turns, origin, render_start, render_end, duration, reread,
            original, rate, folder, client, available):
    """Use the current speech client and the live playback budget. Never move a segment or its neighbours."""
    if rate != 48000 or original.ndim != 2 or original.shape[1] not in (1, 2):
        return segments, []
    pick = max(_candidates(segments, turns, origin, render_start, render_end), default=None)
    if not pick or not available():
        return segments, []
    _, i, j = pick
    words = segments[i]['words']
    left, target, right = words[j-1:j+2]
    check = dict(kind='source_crosscheck', start=target['start'], end=target['end'], adopted=False)
    try:
        a, b = max(0.,left['start']-.12), min(duration,right['end']+.12)
        first = _reading(reread(a, b, False), a, left, target, right)
        if not first or not available():
            return segments, [check]
        a, b = max(0.,left['start']-.38), min(duration,right['end']+.38)
        second = _reading(_original(original, rate, a, b, folder, client), a, left, target, right)
    except Exception as error:  # optional reread; cancellation, claim fencing and resource holds still win
        seen = set()
        cause = error
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(cause, (Cancelled, MemoryError)) or getattr(cause, 'fault_kind', None) in ('cancelled','resource'):
                raise cause
            cause = cause.__cause__ or cause.__context__
        check['error'] = type(error).__name__
        return segments, [check]
    if (not second or list(map(token, first)) != list(map(token, second))
            or any(abs(u[k]-v[k]) > .1 for u,v in zip(first, second) for k in ('start','end'))):
        return segments, [check]
    # Keep the existing outer time envelope, including its exact sample boundaries.
    first[0]['start'], first[-1]['end'] = target['start'], target['end']
    if any(w['end']-w['start'] < .05 for w in first):
        return segments, [check]
    updated = words[:j] + first + words[j+1:]
    result = list(segments)
    result[i] = dict(segments[i], words=updated, text=' '.join(w['text'].strip() for w in updated),
                     recognition_pass='source-crosscheck')
    check.update(adopted=True, before=token(target), after=' '.join(map(token, first)))
    return result, [check]


def acoustic_gaps(segments, vocals, rate, origin, start, end):
    """Find uncovered vocal bursts even if speaker detection missed a turn.
    Return times relative to the analysis audio, excluding known words.
    """
    import numpy as np
    if rate <= 0 or vocals.ndim!=2 or vocals.shape[1] not in (1,2):
        return []
    left,right=max(0.,start-origin),min(end-origin,len(vocals)/rate)
    occupied=sorted((s['start']-.12,s['end']+.12) for s in segments)
    candidates=[]
    step=round(rate*.10)
    for a,b in occupied+[(right,right)]:
        stop=min(a,right)
        if stop-left>=1.4:
            lo=round(left*rate)
            samples=vocals[lo:round(stop*rate)]
            count=len(samples)//step
            rms=np.sqrt(np.mean(samples[:count*step].reshape(count,-1)**2,axis=1))
            if len(rms) and np.isfinite(rms).all():
                level=float(np.max(rms))
                hits=np.flatnonzero(rms>max(.004,level*.15))
                for group in np.split(hits,np.flatnonzero(np.diff(hits)>4)+1):
                    if len(group)<5:
                        continue
                    peak=int(group[np.argmax(rms[group])])
                    begin=max(left,left+group[0]*.1-.2,left+peak*.1-2.5)
                    finish=min(stop,left+group[-1]*.1+.4,begin+5.)
                    power=float(np.mean(rms[group]**2))
                    if finish-begin>=1.2 and power>=.00012:
                        candidates.append((power,float(begin),float(finish)))
        left=max(left,b)
        if left>=right:
            break
    return [(a,b) for _,a,b in sorted(candidates,reverse=True)]


def _gap_reading(rows, duration):
    if not rows or any(any(row.get(k) for k in _UNSAFE)
            or row.get('language','ru') not in ('ru','rus')
            or (row.get('no_speech_probability') or 0)>.32 for row in rows):
        return
    words=[w for row in rows for w in (row.get('words') or ())]
    # Some empty cuts decode to a very short token exactly at the end.
    # Demand audible room on both sides, especially for a sole word.
    if not words or words[-1]['end']>duration-.08 or words[-1]['end']-words[0]['start']<.35:
        return
    if len(words)==1:
        if (len(token(words[0]))<4 or words[0]['start']<.12 or words[-1]['end']>duration-.2
                or words[0]['end']-words[0]['start']<.4):
            return
    if (len(words)>16 or (len(words)>1 and len({token(w) for w in words})<2)
            or any(not re.fullmatch('[а-яё]+',token(w)) or (w.get('probability') or 0)<.75
                   or not 0<=w['start']<w['end']<=duration+.01 for w in words)
            or any(a['end']>b['start'] for a,b in zip(words,words[1:]))):
        return
    return words


def recover_unheard(segments, vocals, original, rate, origin, start, end, analysis_wav,
                     reread, folder, client, available):
    """Check an acoustic gap against the isolated voice AND original mix.
    Never label music or crowd noise as dialogue from one ASR response.
    """
    from .nonverbal import SING_LABELS, nonverbal_reason
    from .asr_rescue import merge_rescue
    if rate!=48000 or original is None or vocals is None or original.shape!=vocals.shape:
        return segments,[]
    gaps=acoustic_gaps(segments,vocals,rate,origin,start,end)
    if not gaps:
        return segments,[]
    checks=[]
    # Classification and both recognition passes draw from measured lead.
    # Never queue these optional requests on a cold start, seek or stall.
    def classified():
        # Bound the work between playback checks, not the number of gaps
        # that can be reviewed while the renderer is ahead.
        for offset in range(0,len(gaps),3):
            if not available():
                checks.append(dict(kind='acoustic_gap',result='low_lead',
                                   candidates=len(gaps)-offset,added=0))
                return
            intervals=gaps[offset:offset+3]
            events=client.audio_events(analysis_wav,intervals)
            if not events:
                return
            yield from zip(intervals,events)
    for (a,b),labels in classified():
        check=dict(kind='acoustic_gap',start=a,stop=b,added=0)
        checks.append(check)
        if (not labels or labels.get('Speech',0)<.40 or labels.get('Music',0)>.20
                or max(labels.get(k,0) for k in SING_LABELS)>=.08):
            check['result']='unconfirmed_speech'
            continue
        if not available():
            check['result']='low_lead'
            continue
        check.update(attempted=True,result='no_consensus')
        rows=reread(a,b,False)
        words=_gap_reading(rows,b-a)
        if not words or nonverbal_reason(' '.join(w['text'].strip() for w in words)):
            continue
        if not available():
            check['result']='low_lead'
            continue
        second=_gap_reading(_original(original,rate,a,b,folder,client),b-a)
        if not second or len(words)!=len(second) or any(
                token(x)!=token(y) or abs(x['start']-y['start'])>.24 or abs(x['end']-y['end'])>.24
                for x,y in zip(words,second)):
            continue
        segments,added=merge_rescue(segments,rows,a,label='acoustic_gap')
        check.update(result='agreed',added=added)
    return segments,checks
