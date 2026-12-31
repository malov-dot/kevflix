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
