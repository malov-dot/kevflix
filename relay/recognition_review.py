"""Cross-check one unusually long Russian word against two readings of the source."""
from difflib import SequenceMatcher
import math
from pathlib import Path
import re
from statistics import median
import tempfile
import time

from .process import Cancelled
from .russian_speech import SENTENCE_GAP_SECONDS, WORD_PROBABILITY
from .word_review import isolated, token


_UNSAFE = ('singing', 'nonverbal', 'overlapped', 'unclear', 'recognition_pass')
_NUMBER = re.compile(r'(?:ноль|нуль|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|'
                     r'десят|двадц|тридц|сорок|пятнадц|сто|тысяч|миллион|полтор|перв|втор|трет)')

# A long first word whose beginning was clipped. The voice of the reply starts before the word does.
_FIRST_LEAD = (.1, .35)     # seconds from the start of the detected voice to the start of the word
_FIRST_PADS = (.25, .7)     # seconds of sound around the reply in the two cuts
_FIRST_END = .35            # a last word can end this far from the end of the detected voice
_FIRST_OVERLAP = .08        # two 40 ms recognizer frames: punctuation can push the first word's end this far
_NUMERAL = re.compile(r'.*(?:дцат|десят)|двест|двое|двум|двух|трист|тр[её]х|трем|тро[ей]|четв|четыр|шест(?!в)|'
                      r'седьм|восьм|восем|девят|девян|сотн|сотый|миллиард|половин|'
                      r'пят(?:[её]р|[оыау])|сем[её]р|сентябр|октябр')
_ADDRESS = re.compile('[А-ЯЁа-яё]+[^оеёуюыиэь][,!]')     # "Name, ...": a name in the nominative
# One complete word: no digit, other script, inner mark or letter three times in a row.
_WHOLE = re.compile(r'(?!.*([а-яё])\1\1)["«(]*[а-яё]+[,.!?…:;"»)]*')
_FIRST_SECONDS = 2.         # without spare lead: at most this much of what the basic gap check left unspent
_FIRST_CALL = .15           # assumed for one reading until a slower one is measured

# A line that breaks off inside its last word ("...") while the same voice goes on.
_TAIL_BEFORE = 7.           # seconds of context before the broken word
_TAIL_AFTER = .85           # seconds after the end of the detected voice
_TAIL_ROOM = (.6, 6.)       # uncovered seconds of the same turn; a longer stretch is no lost line end
_TAIL_SOUND = .3            # of which at least this much is audible in the isolated voice
_TAIL_SHIFT = .24           # largest time difference between two readings of one word
_CUT_OFF = re.compile(r'[а-яё]{2,}(?:\.{2,}|…)')
_SPELLED = re.compile('[а-яё]+(?:-[а-яё]+)*')
_DANGLING = {'и', 'а', 'но', 'или', 'либо', 'что', 'чтобы', 'если', 'хотя', 'потому'}
# Whole numerals only: _NUMBER also matches the beginnings of ordinary words.
_NUMERIC = re.compile(r'н[оу]л[ьяюе]м?|один|одн(?:а|о|и|у|ой|ого|ому|им|их|ими|ом)|дв(?:а|е|ух|ум|умя|ое|оих|оим)|'
                      r'тр(?:и|ех|ем|емя|ое|оих|оим)|четыр(?:е|ех|ем|ьмя)|четвер(?:о|ых|ым)|'
                      r'(?:пят|шест|сем|девят)(?:ь|и|ью)|восемью?|восьми|восьмью|сорока?|девяност[оа]|ст[оа]|'
                      r'двести|триста|четыреста|(?:двух|трех|четырех|пят[ьи]|шест[ьи]|сем[ьи]|восемь|восьми|девят[ьи])сот|'
                      r'пол(?:у)?тор[аы]|(?:тысяч|миллион|миллиард|сотн|половин|перв|втор|четверт).*|трет(?:ий|ь.*)|'
                      r'(?:пят|шест|седьм|восьм|девят|сот)(?:ый|ой|ого|ому|ым|ом|ая|ую|ое|ые|ых|ыми)|'
                      r'.*(?:дцат|десят).*|.*[0-9].*')
# Parts of one spelled number below a thousand: (words, room the part needs, room it leaves for the next part).
_NUMBER_PARTS = (
    (re.compile(r'ст[оа]|двести|триста|четыреста|(?:двух|трех|четырех|пят[ьи]|шест[ьи]|сем[ьи]|восемь|восьми|девят[ьи])сот'),
     999, 99),
    (re.compile(r'(?:два|три)дцат(?:ь|и|ью)|сорока?|(?:пять|шесть|семь|восемь)десят|(?:пяти|шести|семи|восьми)десяти|'
                r'девяност[оа]'), 99, 9),
    (re.compile(r'(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцат(?:ь|и|ью)|десят(?:ь|и|ью)'), 99, 0),
    (re.compile(r'один|одн(?:а|о|у|ой|ого|ому|им|ом)|дв(?:а|е|ух|ум|умя)|тр(?:и|ех|ем|емя)|четыр(?:е|ех|ем|ьмя)|'
                r'(?:пят|шест|девят)(?:ь|и|ью)|сем[ьи]|восемь|восьми'), 9, 0))
# One thousand, million or billion can begin a number: (its form, the forms its smaller parts take after it).
# "тысячи двести" is no such number: it is the end of "две тысячи двести".
_DIRECT = (r'сто|двести|триста|четыреста|(?:пять|шесть|семь|восемь|девять)сот|сорок|девяносто|.*дцать|.*десять?|'
           r'один|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять')
_GENITIVE = (r'(?:ст|сорок|девяност)а|(?:двух|трех|четырех|пяти|шести|семи|восьми|девяти)сот|.*дцати|.*десяти|'
             r'одно(?:го|й)|двух|трех|четырех|(?:пят|шест|сем|восьм|девят)и')
_SCALES = {word: re.compile(parts) for word,parts in (
    ('тысяча', _DIRECT+'|одна'), ('тысячу', _DIRECT+'|одну|одного'),
    ('миллион', _DIRECT+'|одн(?:а|у|ого)'), ('миллиард', _DIRECT+'|одн(?:а|у|ого)'),
    ('тысячи', _GENITIVE), ('миллиона', _GENITIVE), ('миллиарда', _GENITIVE))}
_TAIL_NUMBER_SHIFT = .12    # three 40 ms recognizer frames: the readings of a number must match more closely
_TAIL_CLOSE = (.42, .48)    # seconds before the first known word and after the detected voice in a number's third reading
_TAIL_FRAMES = 25           # recognizer frames per second: a cut inside a frame can change the first word

# Basic gap check: several clips share one call of the resident recognizer (one piece of at most 22 s).
_BATCH_SECONDS = 20.
_BATCH_EDGE = .3
_BATCH_SILENCE = 1.3        # longer than the pause that ends a recognized line
_BASIC_SECONDS = 4.         # wall time for later batches when the TV has no spare lead
_ISOLATED_CALLS = 4         # extra calls per window for clips whose words got impossible times in a batch
_REPEAT_SECONDS = 2.5       # the same words this close to a recognized line are its echo

# Rest of a phrase beside an adopted gap fragment. Its softer words can stay under the burst level.
_PHRASE_CONTEXT = ((3.,5.),(1.,3.))   # seconds before and after the fragment, widest first
_PHRASE_PAUSE = .45
_PHRASE_CALLS = 5           # recognizer calls per window: both contexts on both signals, and one third reading
_PHRASE_PAD = .3            # the third reading hears the new phrase with only this much around it
_PHRASE_SHIFT = .3          # an edge must move at least this much, or it would be the same clip again
_PHRASE_FLOOR = .00126      # -58 dBFS, the level under which the recognizer input is not amplified


def _raise_hold(error):
    """An optional reading may fail. Cancellation, claim fencing and resource holds still win."""
    seen = set()
    cause = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, (Cancelled, MemoryError)) or getattr(cause, 'fault_kind', None) in ('cancelled','resource'):
            raise cause
        cause = cause.__cause__ or cause.__context__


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


def _original(original, rate, start, stop, folder, client, **options):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    clip = original[round(start*rate):round(stop*rate)].mean(axis=1)
    if not len(clip) or not np.isfinite(clip).all() or np.max(np.abs(clip)) < 1e-4:
        return []
    with tempfile.TemporaryDirectory(dir=folder, prefix='crosscheck-') as tmp:
        path = Path(tmp) / 'source.wav'
        sf.write(str(path), resample_poly(clip, 1, 3), 16000, subtype='PCM_16')
        rows, info = client.speech(path, 'ru', vad=False, **options)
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
    except Exception as error:  # optional reread
        _raise_hold(error)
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


def _plain(text):
    return _lexical(dict(text=text)) and not _NUMERAL.match(text)


def _first_candidates(segments, turns, origin, start, end, duration):
    """Short replies after quiet whose voice begins before their long first word.
    Yields (lead, segment index, free time before, free time after), times from the analysis origin.
    """
    for i,seg in enumerate(segments):
        words=seg.get('words') or []
        if (not 2<=len(words)<=4 or any(seg.get(k) for k in _UNSAFE) or seg.get('language','ru') not in ('ru','rus')
                or (seg.get('no_speech_probability') or 0)>.4
                or ' '.join(seg['text'].split())!=' '.join(w['text'].strip() for w in words)
                or len(token(words[0]))<7 or not _plain(token(words[0]))
                or not all(re.fullmatch('[а-яё-]+',token(w)) for w in words)
                or any(x['end']>y['start'] for x,y in zip(words,words[1:]))):
            continue
        first,last=words[0]['start'],words[-1]['end']
        spans=[(t['start']-origin,t['end']-origin,t.get('speaker')) for t in turns]
        inside=[t for t in spans if t[0]<last and t[1]>first]
        if len(inside)!=1 or not inside[0][2]:
            continue
        onset,stop,_=inside[0]
        lead=first-onset
        if (not _FIRST_LEAD[0]<=lead<=_FIRST_LEAD[1] or abs(last-stop)>_FIRST_END
                or not start<=origin+onset<origin+last<=end or last-first>5
                or any(w['start']>=stop for w in words)):
            continue
        others=[t for t in spans if t is not inside[0]]+[(s['start'],s['end']) for s in segments if s is not seg]
        low=max([0.]+[t[1] for t in others if t[0]<first])
        high=min([duration]+[t[0] for t in others if t[0]>=first])
        if first-_FIRST_PADS[1]>=low and last+_FIRST_PADS[0]<=high:
            yield lead,i,low,high


def _names(segments):
    """Words written with a capital inside a sentence anywhere in this window."""
    return {token(w) for s in segments for left,w in zip(s.get('words') or (),(s.get('words') or ())[1:])
            if w['text'].strip()[:1].isupper() and not re.search(r'[.!?…]["»)]*$',left['text'])}


def _first_overlaps(first, second):
    """Whether the first word really runs into the second, beyond frame rounding after punctuation."""
    over=first['end']-second['start']
    if over<=0:
        return False
    return (over>_FIRST_OVERLAP+1e-6 or not re.search('[,.!?…]$',first['text'].strip())
            or not (first['start']<second['start'] and first['end']<second['end']))


def _first_heard(rows, offset, known, lead):
    """(first word, None) when a reading repeats every other word in place, else (None, reason)."""
    words=[dict(w,start=w['start']+offset,end=w['end']+offset) for row in rows for w in row.get('words') or ()]
    if not words:
        return None,'nothing_heard'
    # A failed Russian recognizer answers through Whisper.
    if any(w.get('probability')!=WORD_PROBABILITY for w in words):
        return None,'recognizer_unavailable'
    if any(any(row.get(k) for k in _UNSAFE) or (row.get('no_speech_probability') or 0)>.4
           or row.get('language','ru') not in ('ru','rus') for row in rows):
        return None,'unclear_reading'
    if len(words)!=len(known):
        return None,'word_count'
    if list(map(token,words[1:]))!=list(map(token,known[1:])):
        return None,'other_words_changed'
    # A comma or full stop moves the end of a word by up to .3 s, but not its start.
    if (not -lead-.13<=words[0]['start']-known[0]['start']<=.13
            or any(abs(w['start']-k['start'])>.13 for w,k in zip(words[1:],known[1:]))
            or any(abs(w['end']-k['end'])>_FIRST_END or w['end']-w['start']<.05 for w,k in zip(words,known))
            or _first_overlaps(*words[:2])
            or any(x['end']>y['start'] for x,y in zip(words[1:],words[2:]))):
        return None,'timing'
    return words[0],None


def _first_refusal(before, after, names):
    """Why the new first word may not replace the old one, or None. Only a clipped beginning can be corrected."""
    old,new=token(before),token(after)
    if old==new:
        return 'unchanged'
    if not _WHOLE.fullmatch(after['text'].strip().casefold()):
        return 'malformed_text'
    same=0
    while same<min(len(old),len(new)) and old[-1-same]==new[-1-same]:
        same+=1
    if same<5 or same==len(new) or max(len(old),len(new))-same>3:
        return 'not_similar'
    # "без" is written "бес" before a voiceless consonant.
    if not _plain(old) or not _plain(new) or old.startswith('бес')!=new.startswith('бес'):
        return 'protected_word'
    # A known name can have another case ending here.
    stems=[name[:max(4,len(name)-2)] for name in names]
    if (any(word[:max(4,len(name)-2)]==stem for word in (old,new) for name,stem in zip(names,stems))
            or any(_ADDRESS.fullmatch(w['text'].strip()) for w in (before,after))):
        return 'possible_name'


def recover_first_word(segments, turns, origin, render_start, render_end, duration, reread,
                       vocals, original, rate, folder, client, available, *, hold=None, spent=0., checks=()):
    """Hear one short reply again when its long first word starts later than the voice does.

    Two different cuts of the isolated voice and the original mix must all give the
    same new first word and repeat every other word in place. At most one reply and
    three calls, each paid for by spare lead if there is any. Every time stays as it was.

    hold: returns why no work may run now (seek, stall) or None. With it, a call that
    spare lead cannot pay for uses what the basic gap check, which took `spent` seconds
    and left the records `checks`, did not use of its time. The window's result and
    time are then always recorded.
    """
    if (rate!=48000 or original is None or vocals is None or original.shape!=vocals.shape
            or original.ndim!=2 or original.shape[1] not in (1,2)):
        return segments,[]
    started,longest=time.monotonic(),_FIRST_CALL
    budget=max(0.,min(_FIRST_SECONDS,_BASIC_SECONDS-spent))
    check=dict(kind='first_word',adopted=False,candidates=0,passes=[])
    def kept(reason):
        check.update(result=reason,seconds=round(time.monotonic()-started,3))
        return segments,[check]
    def paused(calls):
        """Why the next reading may not start, or None. calls: how many are still needed."""
        reason=hold() if hold else None
        if reason or available():
            return reason
        if hold is None:
            return 'low_lead'
        check.update(basis='basic',budget=round(budget,3))
        # A failed Russian recognizer answers through Whisper, which may not be loaded.
        if (WORD_PROBABILITY not in [w.get('probability') for s in segments for w in s.get('words') or ()]
                or any(c.get(k) in ('error','recognizer_unavailable') for c in checks for k in ('result','recheck'))):
            return 'recognizer_unavailable'
        # Without room for all of them, this one could not be used.
        return 'time_limit' if time.monotonic()-started+longest*calls>=budget else None
    found=list(_first_candidates(segments,turns,origin,render_start,render_end,duration))
    if not found:
        return (segments,[]) if hold is None else kept('no_candidate')
    lead,i,low,high=max(found)
    words=segments[i]['words']
    target,last=words[0],words[-1]
    check.update(start=target['start'],end=target['end'],candidates=len(found))
    if token(target) not in target['text'].casefold():
        return kept('malformed_text')
    names=_names(segments)
    if {token(target),token(words[1])}&names:
        return kept('possible_name')
    near,far=_FIRST_PADS
    narrow=target['start']-max(near,lead+.07),last['end']+near
    wide=target['start']-far,min(high,last['end']+far)
    heard=None
    try:
        voice=_clip(vocals,rate,*wide,True)
        if voice is None:
            return kept('no_voice')
        # No neighbours here: an answer may repeat the question.
        refused=_refusal([dict(w,start=w['start']-wide[0],end=w['end']-wide[0]) for w in words],
                         wide[0],voice,turns,origin,())
        if refused:
            return kept(refused)
        for name,(a,b) in (('vocals',narrow),('wider_vocals',wide),('original',wide)):
            reason=paused(3-len(check['passes']))
            if reason:
                return kept(reason)
            begun=time.monotonic()
            rows=(_original(original,rate,a,b,folder,client) if name=='original' else reread(a,b,False))
            longest=max(longest,time.monotonic()-begun)
            check['passes'].append(name)
            word,reason=_first_heard(rows,a,words,lead)
            if not reason and heard and (token(word)!=token(heard) or abs(word['start']-heard['start'])>.13):
                reason='no_consensus'
            reason=reason or _first_refusal(target,word,names)
            if reason:
                return kept(reason)
            heard=heard or word
    except Exception as error:  # optional reading
        _raise_hold(error)
        check['error']=type(error).__name__
        return kept('error')
    # Keep the times, the capital letter and the punctuation of the first reading.
    old,new,text=token(target),token(heard),target['text']
    at=text.casefold().index(old)
    shown=new[0].upper()+new[1:] if text[at].isupper() else new
    updated=[dict(target,text=text[:at]+shown+text[at+len(old):])]+words[1:]
    result=list(segments)
    result[i]=dict(segments[i],words=updated,text=' '.join(w['text'].strip() for w in updated),
                   recognition_pass='first-word-crosscheck')
    kept('agreed')
    check.update(adopted=True,before=old,after=new)
    return result,[check]


def _spelled(word):
    return token(word).replace('ё','е')


def _protected(text):
    """A negation or a number: an existing word may neither become one nor stop being one."""
    return text.startswith(('не','ни','без')) or bool(_NUMERIC.fullmatch(text))


def _counted(words):
    """How many words one whole spelled number and the complete word after it take at the beginning, else 0."""
    room=999
    forms=_SCALES.get(_spelled(words[0])) if words else None
    if forms and re.search('[,;:.!?…]',words[0]['text']):
        return 0
    scale=1 if forms else 0     # at least one smaller part must follow it
    for i,word in enumerate(words[scale:]):
        text=_spelled(word)
        part=next(((need,left) for pattern,need,left in _NUMBER_PARTS if pattern.fullmatch(text)),None)
        if part is None:
            # "недель" is a noun, not a negation.
            whole=(i>0 and len(text)>=3 and _SPELLED.fullmatch(text) and text not in _DANGLING
                   and (text.startswith('недел') or not _protected(text)) and not re.search(r'\.\.|…',word['text']))
            return scale+i+1 if whole else 0
        if part[0]>room or forms and not forms.fullmatch(text) or re.search('[,;:.!?…]',word['text']):
            return 0
        room=part[1]
    return 0


def _on_frames(start, stop, low, high):
    """The nearest edges on whole recognizer frames, counted from the analysis origin, inside low..high."""
    first=max(round(start*_TAIL_FRAMES),math.ceil(low*_TAIL_FRAMES-1e-6))
    last=min(round(stop*_TAIL_FRAMES),math.floor(high*_TAIL_FRAMES+1e-6))
    return first/_TAIL_FRAMES,last/_TAIL_FRAMES


def _tail_candidates(segments, turns, origin, start, end, duration):
    """Lines that break off inside their last word while the same detected voice goes on.
    Yields (uncovered seconds of the turn, segment index, clip start, clip end, turn end), times from the analysis origin.
    """
    spans=[(t['start']-origin,t['end']-origin,t.get('speaker')) for t in turns]
    for i,seg in enumerate(segments):
        words=seg.get('words') or []
        # An earlier check may have corrected another word of this line, so recognition_pass is allowed here.
        if (len(words)<3 or any(seg.get(k) for k in _UNSAFE if k!='recognition_pass')
                or seg.get('language','ru') not in ('ru','rus') or (seg.get('no_speech_probability') or 0)>.4
                or ' '.join(seg['text'].split())!=' '.join(w['text'].strip() for w in words)):
            continue
        first,second,tail=words[-3:]
        if (not _CUT_OFF.fullmatch(tail['text'].strip().casefold()) or _protected(_spelled(tail))
                or not all(_SPELLED.fullmatch(_spelled(w)) and not re.search(r'\.\.|…',w['text']) for w in (first,second))
                or _spelled(first)==_spelled(second) or max(len(token(first)),len(token(second)))<3
                or first['end']>second['start'] or second['end']>tail['start']):
            continue
        inside=[t for t in spans if t[0]<tail['end'] and t[1]>first['start']]
        if len(inside)!=1 or not inside[0][2]:
            continue
        onset,stop,_=inside[0]
        others=[t for t in spans if t is not inside[0]]
        lines=[(s['start'],s['end']) for s in segments if s is not seg]
        if (onset>first['start']+.04 or any(t[0]<stop and t[1]>first['start'] for t in others)
                or any(t[0]<tail['end'] and t[1]>first['start'] for t in lines)):
            continue
        high=min([duration,stop+_TAIL_AFTER]+[t[0] for t in others+lines if t[0]>=tail['end']])
        last=min(stop,high)
        if (_TAIL_ROOM[0]<=last-tail['end']<=_TAIL_ROOM[1]
                and start<=origin+first['start'] and origin+last<=end):
            yield last-tail['end'],i,max(0.,tail['start']-_TAIL_BEFORE),high,stop


def _tail_heard(rows, offset, known):
    """(words from the completed one on, None) when a reading repeats both words before it in place, else (None, reason)."""
    words=[dict(w,start=w['start']+offset,end=w['end']+offset) for row in rows for w in row.get('words') or ()]
    if not words:
        return None,'nothing_heard'
    # A failed Russian recognizer answers through Whisper.
    if any(w.get('probability')!=WORD_PROBABILITY for w in words):
        return None,'recognizer_unavailable'
    if any(any(row.get(k) for k in _UNSAFE) or (row.get('no_speech_probability') or 0)>.4
           or row.get('language','ru') not in ('ru','rus') for row in rows):
        return None,'unclear_reading'
    *anchors,tail=known
    # Punctuation can move the end of a word by up to .3 s, but not its start.
    found=[i for i in range(len(words)-2) if all(
        _spelled(w)==_spelled(k) and abs(w['start']-k['start'])<=_TAIL_SHIFT and abs(w['end']-k['end'])<=_FIRST_END
        for w,k in zip(words[i:],anchors))]
    if len(found)!=1:
        return None,'anchors_changed'
    part=words[found[0]:]
    full=part[2]
    if (abs(full['start']-tail['start'])>_TAIL_SHIFT or full['end']-max(full['start'],tail['start'])<.05
            or any(x['end']>y['start'] for x,y in zip(part[:2],part[1:3]))):
        return None,'timing'
    old,new=_spelled(tail),_spelled(full)
    if not _SPELLED.fullmatch(new) or not new.startswith(old) or new==old:
        return None,'not_completed'
    # The broken word is no number itself. It may turn out to begin one, but only with all of that number and its noun.
    if _protected(new) and not _counted(part[2:]):
        return None,'protected_word'
    # After a numeral, a thousand is the middle of a number whose beginning was not checked.
    if new in _SCALES and _NUMERIC.fullmatch(_spelled(anchors[-1])):
        return None,'protected_word'
    return part[2:],None


def _tail_agreed(first, second, stop, limit, shift=_TAIL_SHIFT):
    """The completed word and the new words up to the first doubt, with the times of the first reading."""
    kept=[]
    for x,y in zip(first,second):
        if (_spelled(x)!=_spelled(y) or not _SPELLED.fullmatch(_spelled(x))
                or any(abs(x[k]-y[k])>shift for k in ('start','end')) or x['end']-x['start']<.05
                or x['start']>=stop or x['end']>min(stop+_FIRST_END,limit-.08)
                or kept and not 0<=x['start']-kept[-1]['end']<SENTENCE_GAP_SECONDS):
            break
        kept.append(x)
    # The first part of a number is another number.
    split=any(_NUMERIC.fullmatch(_spelled(w)) for words in (first,second) for w in words[len(kept):len(kept)+1])
    while len(kept)>1 and (_spelled(kept[-1]) in _DANGLING or split and _NUMERIC.fullmatch(_spelled(kept[-1]))):
        kept.pop()
    return kept


def _tail_repeats(known, fresh):
    """Whether the new words say a word twice in a row or go back over the same line."""
    said=list(map(_spelled,known[-2:]+fresh))
    before=list(map(_spelled,known))
    pairs=list(zip(said[2:],said[3:]))
    return (any(x==y for x,y in zip(said,said[1:])) or len(set(pairs))<len(pairs)
            or bool(set(pairs)&set(zip(before,before[1:]))))


def recover_tail(segments, turns, origin, render_start, render_end, duration, reread,
                 vocals, original, rate, folder, client, available):
    """Hear the end of one line again when it breaks off inside a word and its speaker goes on.

    The isolated voice and the original mix must both repeat the two words before the
    broken one in place, complete it the same way and agree on every added word and its
    time. The rest is left out. At most one line and two calls, paid for by spare lead.
    Only the broken word changes; any doubt leaves the whole line as it was.

    A word completed to a number needs more: both readings must agree on the whole number
    and the noun after it, and a third call on a closer cut must repeat all of that.
    Nothing after the noun is added. Its words are compared with the noise of the closer
    cut: a line can fade below what counts as sound beside louder noise seconds before.
    """
    if (rate!=48000 or original is None or vocals is None or original.shape!=vocals.shape
            or original.ndim!=2 or original.shape[1] not in (1,2)):
        return segments,[]
    found=list(_tail_candidates(segments,turns,origin,render_start,render_end,duration))
    if not found:
        return segments,[]
    _,i,a,b,stop=max(found)
    words=segments[i]['words']
    tail=words[-1]
    check=dict(kind='tail_words',start=tail['start'],end=tail['end'],adopted=False,added=0,
               candidates=len(found),passes=[])
    def kept(reason):
        check['result']=reason
        return segments,[check]
    readings,near=[],None
    try:
        voice=_clip(vocals,rate,a,b,True)
        if voice is None or _audible_seconds(voice,tail['end']-a,min(stop,b)-a)<_TAIL_SOUND:
            return kept('no_voice')
        for name in ('vocals','original'):
            if not available():
                return kept('low_lead')
            # Numbers as words: digits cannot be compared letter by letter.
            rows=(reread(a,b,True) if name=='vocals' else
                  _original(original,rate,a,b,folder,client,spoken_numbers=True))
            check['passes'].append(name)
            heard,reason=_tail_heard(rows,a,words[-3:])
            if reason:
                return kept(reason)
            readings.append(heard)
        number=_protected(_spelled(readings[0][0]))
        fresh=_tail_agreed(*readings,stop,b,_TAIL_NUMBER_SHIFT if number else _TAIL_SHIFT)
        if not fresh:
            return kept('no_consensus')
        if number:
            if not _counted(fresh):
                return kept('no_consensus')
            c,d=_on_frames(words[-3]['start']-_TAIL_CLOSE[0],stop+_TAIL_CLOSE[1],a,b)
            if max(c-a,b-d)<_PHRASE_SHIFT:
                return kept('no_third_window')
            if not available():
                return kept('low_lead')
            rows=reread(c,d,True)
            check['passes'].append('closer_vocals')
            check['closer']=[round(float(c),3),round(float(d),3)]
            heard,reason=_tail_heard(rows,c,words[-3:])
            if reason:
                return kept(reason)
            fresh=_tail_agreed(fresh,heard,stop,d,_TAIL_NUMBER_SHIFT)
            fresh=fresh[:_counted(fresh)]
            if not fresh:
                return kept('not_corroborated')
            near=voice[max(0,round((c-a)*16000)):round((d-a)*16000)]
        if _tail_repeats(words[:-1],fresh):
            return kept('repetition')
        local=[dict(w,start=w['start']-a,end=w['end']-a) for w in fresh]
        if not _each_audible(local,voice,near):
            return kept('inaudible_words')
        refused=_refusal(local[1:] or local,a,voice,turns,origin,segments)
        if refused:
            return kept(refused)
    except Exception as error:  # optional reading
        _raise_hold(error)
        check['error']=type(error).__name__
        return kept('error')
    # Keep the start and the capital letter of the broken word. Its "..." moves to the new end of the line.
    old,new,text=token(tail),token(fresh[0]),tail['text']
    at=text.casefold().index(old)
    shown,mark=new[0].upper()+new[1:] if text[at].isupper() else new,text[at+len(old):]
    added=[dict(tail,text=text[:at]+shown,end=fresh[0]['end'])]+fresh[1:]
    if not re.search('[.!?…]$',added[-1]['text'].strip()):
        added[-1]=dict(added[-1],text=added[-1]['text'].rstrip(' ,:;')+mark)
    updated=words[:-1]+added
    result=list(segments)
    result[i]=dict(segments[i],end=updated[-1]['end'],words=updated,
                   text=' '.join(w['text'].strip() for w in updated),recognition_pass='tail-crosscheck')
    check.update(result='agreed',adopted=True,added=len(fresh)-1,before=old,after=' '.join(map(token,fresh)))
    return result,[check]


def _pieces(group, rms):
    """Cover all of a burst with clips of at most 5 s, cut at quiet frames.
    Yields (begin, finish, frames), in seconds from the first frame.
    """
    first,last=int(group[0]),int(group[-1])
    begin=first*.1-.2
    while last*.1+.4-begin>5.+1e-6:
        low,high=first+22,min(first+44,last-12)
        cut=low+int(rms[low:high+1].argmin())
        yield begin,(cut+1)*.1,group[(group>=first)&(group<=cut)]
        first,begin=cut,cut*.1
    yield begin,last*.1+.4,group[group>=first]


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
                    for lead,tail,frames in _pieces(group,rms):
                        begin,finish=max(left,left+lead),min(stop,left+tail)
                        power=float(np.mean(rms[frames]**2)) if len(frames) else 0.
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


def _same_words(first, second):
    return len(first)==len(second) and not any(
        token(x)!=token(y) or abs(x['start']-y['start'])>.24 or abs(x['end']-y['end'])>.24
        for x,y in zip(first,second))


def _batches(gaps):
    """Pack clips for shared recognizer calls, strongest first."""
    batches,used=[],0.
    for a,b in gaps:
        need=b-a+_BATCH_SILENCE
        if not batches or used+need>_BATCH_SECONDS:
            batches.append([])
            used=_BATCH_EDGE
        batches[-1].append((a,b))
        used+=need
    return batches


def _clip(audio, rate, a, b, isolated_voice):
    """One gap as mono 16 kHz samples, or None when it holds no usable sound."""
    import numpy as np
    from scipy.signal import resample_poly

    part=audio[round(a*rate):round(b*rate)]
    if not len(part) or not np.isfinite(part).all():
        return None
    # A downmix can cancel the isolated voice. Take its strongest channel.
    mono=part[:,int(np.argmax(np.mean(part**2,axis=0)))] if isolated_voice else part.mean(axis=1)
    if np.max(np.abs(mono))<1e-4:
        return None
    return resample_poly(mono,1,rate//16000).astype('float32')


def _batch_reading(audio, rate, gaps, folder, client, isolated_voice):
    """Read all the clips in ONE call. Returns (found, odd).
    found: recognizer rows for each gap, with times from the start of its own clip.
    odd: (word, {gap index: [start, end]}) for each word that does not lie inside
    one clip, with the clips it touches in time order.
    """
    import numpy as np
    import soundfile as sf

    edge,silence=(np.zeros(round(n*16000),dtype='float32') for n in (_BATCH_EDGE,_BATCH_SILENCE))
    parts,offsets,size=[edge],[],len(edge)
    ramp=np.linspace(0.,1.,160,dtype='float32')
    for a,b in gaps:
        clip=_clip(audio,rate,a,b,isolated_voice)
        if clip is None:
            offsets.append(None)
            continue
        clip=clip*min(8.,.5/float(np.max(np.abs(clip))))
        clip[:160]*=ramp
        clip[-160:]*=ramp[::-1]
        offsets.append(size/16000)
        parts+=[clip,silence]
        size+=len(clip)+len(silence)
    found,odd=[[] for _ in gaps],[]
    if len(parts)==1:
        return found,odd
    with tempfile.TemporaryDirectory(dir=folder, prefix='gaps-') as tmp:
        path=Path(tmp)/'clips.wav'
        sf.write(str(path),np.concatenate(parts),16000,subtype='PCM_16')
        rows,info=client.speech(path,'ru',vad=False)
    if info.get('language')!='ru':
        return found,odd
    clips=[(i,offset,offset+b-a) for i,((a,b),offset) in enumerate(zip(gaps,offsets)) if offset is not None]
    for row in rows:
        inside={}
        for word in row.get('words') or ():
            begin,stop=word['start'],word['end']
            home=next((i for i,low,high in clips if low-1e-6<=begin<stop<=high+.01),None)
            if home is not None:
                inside.setdefault(home,[]).append(dict(word,start=begin-offsets[home],end=stop-offsets[home]))
                continue
            # The recognizer can stretch one word across the silence into another
            # clip. Its middle says nothing about where it was spoken.
            touched=([c for c in clips if c[1]-_BATCH_EDGE<stop and c[2]+_BATCH_EDGE>begin]
                     or [min(clips,key=lambda c:max(c[1]-begin,begin-c[2]))])
            odd.append((word,{i:[round(float(begin-low),3),round(float(stop-low),3)] for i,low,_ in touched}))
        for i,words in inside.items():
            found[i].append(dict(row,start=words[0]['start'],end=words[-1]['end'],words=words,
                                 text=' '.join(w['text'].strip() for w in words)))
    return found,odd


def _refusal(words, a, voice, turns, origin, segments):
    """Why two agreeing readings are still not adopted without the sound classifier."""
    from .nonverbal import CHANT_TONE_RUN_SUPPORT_S, TONE_SHARE_MIN, audio_features
    begin,stop=words[0]['start'],words[-1]['end']
    if begin<.08:
        return 'cut_word'
    spans=[(max(origin+a+begin,t['start']),min(origin+a+stop,t['end']),t.get('speaker')) for t in turns]
    if any(x[2]!=y[2] and min(x[1],y[1])-max(x[0],y[0])>.12 for i,x in enumerate(spans) for y in spans[i+1:]):
        return 'overlapping_speakers'
    said=list(map(token,words))
    for seg in segments:
        near=[token(w) for w in seg.get('words') or [dict(text=t) for t in seg['text'].split()]]
        if (0<=a+begin-seg['end']<=_REPEAT_SECONDS and near[-len(said):]==said
                or 0<=seg['start']-a-stop<=_REPEAT_SECONDS and near[:len(said)]==said):
            return 'repeats_neighbour'
    tone=audio_features(voice[round(begin*16000):round(stop*16000)],16000)
    if not tone or tone['voiced_s']<.15:
        return 'no_voice'
    if (tone['tone_run_s']>=CHANT_TONE_RUN_SUPPORT_S
            or (tone['tone_share']>=TONE_SHARE_MIN and tone['voiced_s']>=1.)):
        return 'sustained_pitch'


def _basic_check(segments, gaps, vocals, original, rate, origin, turns, reread, folder, client, available, hold):
    """Read gaps that playback lead could not pay for, before they are published.
    Only the resident recognizer is used: no classifier and no other model.
    The first batch always runs unless the TV is seeking or stalled. A clip whose
    words got impossible times in a batch is read again by itself, a few at most.
    """
    from .nonverbal import nonverbal_reason
    from .asr_rescue import merge_rescue
    checks=[]
    known=[w.get('probability') for s in segments for w in s.get('words') or ()]
    # A failed Russian recognizer answers through Whisper, which may not be loaded.
    stopped='recognizer_unavailable' if known and WORD_PROBABILITY not in known else None
    started,longest=time.monotonic(),0.
    alone,calls,slowest=[],0,0.

    def first_words(row, gap, own):
        words=_gap_reading(own,gap[1]-gap[0])
        if not words:
            row['result']='unclear_reading' if own else 'nothing_heard'
        elif nonverbal_reason(' '.join(w['text'].strip() for w in words)):
            row['result']='nonverbal'
        else:
            return words

    def settle(row, gap, own, words, other):
        nonlocal segments
        a,b=gap
        second=_gap_reading(other,b-a)
        if not second or not _same_words(words,second):
            row['result']='no_consensus'
            return
        refused=_refusal(words,a,_clip(vocals,rate,a,b,True),turns,origin,segments)
        if refused:
            row['result']=refused
            return
        segments,added=merge_rescue(segments,own,a,label='acoustic_gap')
        row.update(result='agreed' if added else 'already_covered',added=added)

    def read_alone(row, gap):
        nonlocal stopped,calls
        a,b=gap
        own=words=None
        for name in ('isolated_vocals','isolated_original'):
            reason=stopped or hold()
            if reason:
                row['recheck']=reason
                return
            row['basis']='isolated'
            calls+=1
            try:
                heard=(reread(a,b,False) if name=='isolated_vocals'
                       else _original(original,rate,a,b,folder,client))
            except Exception as error:  # optional reading
                _raise_hold(error)
                stopped='recognizer_unavailable'
                row.update(result='error',error=type(error).__name__)
                return
            row['passes'].append(name)
            if any(w.get('probability')!=WORD_PROBABILITY for r in heard for w in r.get('words') or ()):
                stopped=row['result']='recognizer_unavailable'
                return
            if name=='isolated_original':
                settle(row,gap,own,words,heard)
                return
            own,words=heard,first_words(row,gap,heard)
            if not words:
                return

    def read(audio, batch, rows, name):
        nonlocal stopped
        try:
            found,odd=_batch_reading(audio,rate,batch,folder,client,name=='vocals')
        except Exception as error:  # optional reading
            _raise_hold(error)
            stopped='recognizer_unavailable'
            for row in rows:
                row.update(result='error',error=type(error).__name__)
            return None
        for row in rows:
            row['passes'].append(name)
        heard=[w for own in found for r in own for w in r['words']]+[w for w,_ in odd]
        if any(w.get('probability')!=WORD_PROBABILITY for w in heard):
            stopped='recognizer_unavailable'
            for row in rows:
                row['result']=stopped
            return None
        # Clips where such a word begins come first.
        for i in dict.fromkeys([next(iter(spans)) for _,spans in odd]+[i for _,spans in odd for i in spans]):
            rows[i].update(result='impossible_timing',batch_timing=[spans[i] for _,spans in odd if i in spans])
            alone.append((rows[i],batch[i]))
        return found

    for number,batch in enumerate(_batches(gaps)):
        rows=[dict(kind='acoustic_gap',start=a,stop=b,added=0,basis='batched',passes=[]) for a,b in batch]
        checks.extend(rows)
        begun=time.monotonic()
        reason=stopped or hold()
        if not reason and number and begun-started+longest>_BASIC_SECONDS and not available():
            reason='time_limit'
        if reason:
            for row in rows:
                row['result']=reason
            continue
        heard=read(vocals,batch,rows,'vocals')
        if heard is None:
            continue
        ready=[]
        for row,gap,own in zip(rows,batch,heard):
            words=None if 'batch_timing' in row else first_words(row,gap,own)
            if words:
                ready.append((row,gap,own,words))
        if ready:
            reason=hold()
            again=None
            if reason:
                for row,*_ in ready:
                    row['result']=reason
            else:
                again=read(original,[gap for _,gap,_,_ in ready],[row for row,*_ in ready],'original')
            for (row,gap,own,words),other in zip(ready,again or ()):
                if 'batch_timing' not in row:
                    settle(row,gap,own,words,other)
        longest=max(longest,time.monotonic()-begun)
        while alone:
            row,gap=alone.pop(0)
            begun=time.monotonic()
            if calls+2>_ISOLATED_CALLS:
                row['recheck']='call_limit'
            elif begun-started+slowest>_BASIC_SECONDS and not available():
                row['recheck']='time_limit'
            else:
                read_alone(row,gap)
                row['recheck_seconds']=round(time.monotonic()-begun,3)
                slowest=max(slowest,time.monotonic()-begun)
    return segments,checks


def _coverage(gaps, checks, seconds):
    """How much of the candidate sound was really read, and why the rest was not."""
    rows=[c for c in checks if 'start' in c]
    def count(*names):
        return sum(any(name in c.get('passes',()) for name in names) for c in rows)
    skipped,unread={},{}
    for c in rows:
        if not c.get('passes'):
            skipped[c['result']]=skipped.get(c['result'],0)+1
        if c.get('recheck'):
            unread[c['recheck']]=unread.get(c['recheck'],0)+1
    return dict(kind='acoustic_gap_coverage',candidates=len(gaps),vocals_checked=count('vocals'),
                original_checked=count('original','isolated_original'),
                adopted=sum(c['added']>0 for c in rows),skipped=skipped,
                impossible_timing=sum('batch_timing' in c for c in rows),
                isolated=count('isolated_vocals'),recheck_skipped=unread,
                candidate_seconds=round(sum(b-a for a,b in gaps),3),
                checked_seconds=round(sum(c['stop']-c['start'] for c in rows if c.get('passes')),3),
                seconds=round(seconds,3))


def _confirmed_speech(labels):
    from .nonverbal import SING_LABELS
    return bool(labels and labels.get('Speech',0)>=.40 and labels.get('Music',0)<=.20
                and max(labels.get(k,0) for k in SING_LABELS)<.08)


def _phrases(rows, duration):
    """Split one clear reading at its pauses. An unclear word anywhere rejects the whole clip."""
    from .nonverbal import nonverbal_reason
    parts=[]
    for word in _gap_reading(rows,duration) or ():
        if not parts or word['start']-parts[-1][-1]['end']>=_PHRASE_PAUSE:
            parts.append([])
        parts[-1].append(word)
    return [p for p in parts if _gap_reading([dict(words=p)],duration)
            and not nonverbal_reason(' '.join(w['text'].strip() for w in p))]


def _phrase_context(vocals, rate, first, last, low, high, lead, tail):
    """Cut the context at quiet frames, so that a clip edge does not split a word."""
    import numpy as np
    step=round(rate*.05)
    def quietest(x, y):
        part=vocals[round(x*rate):round(y*rate)]
        count=len(part)//step
        power=np.mean(part[:count*step].reshape(count,-1)**2,axis=1)
        return x+(int(power.argmin())+.5)*.05
    a,b=max(low,first-lead),min(high,last+tail)
    if a>low:
        a=quietest(a,min(a+1.,first-.2))
    if b<high:
        b=quietest(max(b-1.,last+.2),b)
    return a,b


def _voice_levels(voice):
    """(level of every 50 ms of a 16 kHz clip, the level that counts as sound in it)."""
    import numpy as np
    frames=voice[:len(voice)//800*800].reshape(-1,800)
    if not len(frames):
        return np.zeros(0),_PHRASE_FLOOR
    rms=np.sqrt(np.mean(frames**2,axis=1))
    return rms,max(_PHRASE_FLOOR,2*float(np.percentile(rms,10)))


def _audible_seconds(voice, start, stop):
    rms,floor=_voice_levels(voice)
    return .05*int((rms[max(0,round(start/.05)):max(0,round(stop/.05))]>=floor).sum())


def _each_audible(words, voice, near=None):
    """Every word needs sound of its own in the isolated voice, not just two matching transcripts.
    near: the part of the clip whose noise counts, instead of all of it. _PHRASE_FLOOR always holds.
    """
    import numpy as np
    rms,floor=_voice_levels(voice)
    if not len(rms):
        return False
    if near is not None:
        floor=_voice_levels(near)[1]
    for word in words:
        first=int(word['start']/.05)
        level=rms[first:max(first+1,int(np.ceil(word['end']/.05)))]
        if not len(level) or level.max()<floor:
            return False
    return True


def recover_phrases(segments, before, checks, vocals, original, rate, origin, start, end, analysis_wav,
                    reread, folder, client, available, *, hold=None, turns=()):
    """Replace a fragment adopted by recover_unheard with the whole phrase around it.

    before: the segments as they were before recover_unheard. checks: its records.
    A louder first word can be the only burst found in a gap. Read its free
    neighbourhood again on the isolated voice AND the original mix. Both must
    repeat the fragment and agree on every word of a phrase. One recognizer
    hears the same interference in both, so their agreement is not enough: a
    third reading of a different, closer clip must repeat the phrase in time.
    Lyrics beside a spoken fragment pass all of that, so the sound classifier must
    also confirm speech in the added words. That needs spare playback lead, so
    without it nothing starts, and the lead is measured again before every call.
    Otherwise the fragment stays exactly as it was. Known lines are never touched.
    """
    from .asr_rescue import merge_rescue
    records=[]
    spent=sum(c.get('seconds',0) for c in checks if c.get('kind')=='acoustic_gap_coverage')
    started,calls=time.monotonic()-spent,0

    def foreign(rows):
        # A failed Russian recognizer answers through Whisper, which may not be loaded.
        return hold is not None and any(w.get('probability')!=WORD_PROBABILITY
                                        for r in rows for w in r.get('words') or ())

    def paused():
        """Why no recognizer or classifier call may start now, or None."""
        reason=hold() if hold else None
        if not reason and not available():
            # The time already spent includes the basic gap check.
            late=hold is not None and time.monotonic()-started>_BASIC_SECONDS
            reason='time_limit' if late else 'low_lead'
        return reason

    def confirmed(a, b):
        """Ask the sound classifier, at the thresholds of the reviewed gap check."""
        try:
            labels=client.audio_events(analysis_wav,[(a,b)])
        except Exception as error:  # optional check
            _raise_hold(error)
            return False
        return bool(labels) and _confirmed_speech(labels[0])

    def refusal(words, a, voice, rest):
        begin,stop=a+words[0]['start'],a+words[-1]['end']
        if len({t.get('speaker') for t in turns
                if min(origin+stop,t['end'])-max(origin+begin,t['start'])>.12})>1:
            return 'speaker_change'
        if voice is None or not _each_audible(words,voice):
            return 'inaudible_words'
        refused=_refusal(words,a,voice,turns,origin,rest)
        if refused!='no_voice':
            return refused
        # A whisper has no measurable pitch.
        return paused() or (None if confirmed(begin,stop) else refused)

    def read(a, b, known, rest, record):
        """(result, new rows with times from a, or None)."""
        nonlocal calls
        def repeats(word, words):
            return any(token(word)==token(x) and abs(word['start']-a-x['start'])<=.24 for x in words)
        calls+=1
        rows=reread(a,b,False)
        record['passes'].append('vocals')
        if foreign(rows):
            return 'recognizer_unavailable',None
        mine=_phrases(rows,b-a)
        if not mine:
            return 'unclear_reading',None
        if sum(map(len,mine))<=len(known):
            return 'no_more_words',None
        reason=paused()
        if reason:
            return reason,None
        calls+=1
        found,odd=_batch_reading(original,rate,[(a,b)],folder,client,False)
        record['passes'].append('original')
        if foreign(found[0]) or foreign([dict(words=[w for w,_ in odd])]):
            return 'recognizer_unavailable',None
        if odd:
            return 'impossible_timing',None
        theirs=_phrases(found[0],b-a)
        agreed=[p for p in mine if any(_same_words(p,q) for q in theirs)]
        if not all(any(repeats(w,p) for p in agreed) for w in known):
            return 'no_consensus',None
        # A separate phrase nearby is not the rest of this one.
        kept=[p for p in agreed if any(repeats(w,p) for w in known)]
        voice=_clip(vocals,rate,a,b,True)
        for words in kept:
            refused=refusal(words,a,voice,rest)
            if refused:
                return refused,None
        if sum(map(len,kept))<=len(known):
            return 'no_more_words',None
        c,d=max(a,a+kept[0][0]['start']-_PHRASE_PAD),min(b,a+kept[-1][-1]['end']+_PHRASE_PAD)
        if max(c-a,b-d)<_PHRASE_SHIFT:
            return 'no_third_window',None
        reason=paused()
        if reason:
            return reason,None
        calls+=1
        closer=reread(c,d,False)
        record['passes'].append('closer_vocals')
        record['closer']=[round(float(c),3),round(float(d),3)]
        if foreign(closer):
            return 'recognizer_unavailable',None
        third=[[dict(w,start=w['start']+c-a,end=w['end']+c-a) for w in p] for p in _phrases(closer,d-c)]
        kept=[p for p in kept if any(_same_words(p,q) for q in third)]
        if sum(map(len,kept))<=len(known) or not all(any(repeats(w,p) for p in kept) for w in known):
            return 'not_corroborated',None
        for words in kept:
            runs=[[]]
            for word in words:
                if any(repeats(w,[word]) for w in known):
                    runs.append([])
                else:
                    runs[-1].append(word)
            runs=[run for run in runs if run]
            # Each run of new words by itself: the spoken fragment must not vouch for lyrics beside it.
            for span in runs+[words] if runs else ():
                reason=paused()
                if reason:
                    return reason,None
                begin,stop=a+span[0]['start'],a+span[-1]['end']
                if not confirmed(begin,stop):
                    record['unconfirmed']=[round(float(begin),3),round(float(stop),3)]
                    return 'unconfirmed_speech',None
        return 'agreed',[dict(next(r for r in rows if p[0] in (r.get('words') or ())),
                              start=p[0]['start'],end=p[-1]['end'],words=p,
                              text=' '.join(w['text'].strip() for w in p)) for p in kept]

    for check in checks:
        if check.get('kind')!='acoustic_gap' or not check.get('added') or 'start' not in check:
            continue
        inside=[s for s in segments if s not in before
                and s['start']<check['stop'] and s['end']>check['start']]
        known=[w for s in inside for w in s.get('words') or ()]
        if not known:
            continue
        first,last=min(s['start'] for s in inside),max(s['end'] for s in inside)
        rest=[s for s in segments if s not in inside]
        low=max([0.,start-origin]+[s['end']+.12 for s in rest if s['start']<first])
        high=min([end-origin,len(vocals)/rate]+[s['start']-.12 for s in rest if s['start']>=first])
        record=dict(kind='acoustic_phrase',start=first,stop=last,added_words=0,passes=[])
        records.append(record)
        previous=None
        for lead,tail in _PHRASE_CONTEXT:
            a,b=_phrase_context(vocals,rate,first,last,low,high,lead,tail)
            if b-a<last-first+.5 or (a,b)==previous:
                record.setdefault('result','no_room')
                break
            previous=(a,b)
            # Without room for the third reading, the first two could not be used.
            reason='call_limit' if calls+3>_PHRASE_CALLS else paused()
            if reason:
                record['recheck' if 'result' in record else 'result']=reason
                break
            try:
                record['result'],fresh=read(a,b,known,rest,record)
            except Exception as error:  # optional reading
                _raise_hold(error)
                record.update(result='error',error=type(error).__name__)
                return segments,records
            if record['result']=='recognizer_unavailable':
                return segments,records
            if fresh:
                grown,added=merge_rescue(rest,fresh,a,label='acoustic_gap')
                if added!=len(fresh):
                    record['result']='already_covered'
                    break
                segments=grown
                record.update(added_words=sum(len(r['words']) for r in fresh)-len(known),
                              before=' '.join(map(token,known)),
                              after=' '.join(token(w) for r in fresh for w in r['words']))
                break
            # Never try more clips until one happens to confirm a doubted phrase.
            if record['result'] in ('no_more_words','no_third_window','not_corroborated','unconfirmed_speech'):
                break
    return segments,records


def recover_unheard(segments, vocals, original, rate, origin, start, end, analysis_wav,
                     reread, folder, client, available, *, hold=None, turns=()):
    """Check an acoustic gap against the isolated voice AND original mix.
    Never label music or crowd noise as dialogue from one ASR response.

    hold: returns why no work may run now (seek, stall) or None. With it, the
    gaps that measured lead cannot pay for get the batched basic check, and a
    coverage row is recorded. Without it they are only reported as low_lead.
    """
    from .nonverbal import nonverbal_reason
    from .asr_rescue import merge_rescue
    if rate!=48000 or original is None or vocals is None or original.shape!=vocals.shape:
        return segments,[] if hold is None else [dict(kind='acoustic_gap',result='unsupported_audio')]
    stamp=time.monotonic()
    gaps=acoustic_gaps(segments,vocals,rate,origin,start,end)
    if not gaps:
        return segments,[] if hold is None else [_coverage(gaps,[],time.monotonic()-stamp)]
    checks,deferred=[],[]
    # Classification and its recognition passes draw from measured lead.
    # Never queue these optional requests on a cold start, seek or stall.
    def classified():
        # Bound the work between playback checks, not the number of gaps
        # that can be reviewed while the renderer is ahead.
        for offset in range(0,len(gaps),3):
            if not available():
                if hold is None:
                    checks.append(dict(kind='acoustic_gap',result='low_lead',
                                       candidates=len(gaps)-offset,added=0))
                else:
                    deferred.extend(gaps[offset:])
                return
            intervals=gaps[offset:offset+3]
            try:
                events=client.audio_events(analysis_wav,intervals)
            except Exception as error:
                if hold is None:
                    raise
                _raise_hold(error)
                checks.append(dict(kind='acoustic_gap',result='classifier_error',error=type(error).__name__))
                events=None
            if not events:
                if hold is not None:
                    deferred.extend(gaps[offset:])
                return
            yield from zip(intervals,events)
    for (a,b),labels in classified():
        if hold is not None and not labels:
            deferred.append((a,b))      # no classifier installed: no verdict either way
            continue
        check=dict(kind='acoustic_gap',start=a,stop=b,added=0)
        checks.append(check)
        if not _confirmed_speech(labels):
            check['result']='unconfirmed_speech'
            continue
        if not available():
            check['result']='low_lead'
            if hold is not None:
                checks.remove(check)
                deferred.append((a,b))
            continue
        check.update(attempted=True,result='no_consensus',passes=['vocals'])
        rows=reread(a,b,False)
        words=_gap_reading(rows,b-a)
        if not words or nonverbal_reason(' '.join(w['text'].strip() for w in words)):
            continue
        if not available():
            check['result']='low_lead'
            if hold is not None:
                checks.remove(check)
                deferred.append((a,b))
            continue
        check['passes'].append('original')
        second=_gap_reading(_original(original,rate,a,b,folder,client),b-a)
        if not second or not _same_words(words,second):
            continue
        segments,added=merge_rescue(segments,rows,a,label='acoustic_gap')
        check.update(result='agreed',added=added)
    if hold is not None:
        if deferred:
            segments,basic=_basic_check(segments,deferred,vocals,original,rate,origin,turns,reread,folder,
                                        client,available,hold)
            checks.extend(basic)
        checks.append(_coverage(gaps,checks,time.monotonic()-stamp))
    return segments,checks
