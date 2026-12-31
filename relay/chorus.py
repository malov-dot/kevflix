"""Detect scored, repeated vocal phrases when the isolated stem sounds like speech."""
import re
from collections import defaultdict
from itertools import combinations
from statistics import median

from .nonverbal import SING_LABELS, SING_LABEL_MIN, _events_dict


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


def repeated_words(cues, rest, count):
    """Yield (cue indices, gaps) of one word repeated `count` or more times with no other word between.
    `rest` is the longest gap. Only cues with no other word are listed.
    """
    words = [(re.sub(r'[\W_]', '', (w.get('text') or '').casefold()), float(w['start']), i)
             for i,cue in enumerate(cues) for w in cue.get('words') or () if w.get('start') is not None]
    words = [w for w in words if w[0]]
    first = 0
    for last in range(1, len(words)+1):
        if (last < len(words) and words[last][0] == words[first][0]
                and words[last][1]-words[last-1][1] <= rest):
            continue
        run, others = words[first:last], words[:first]+words[last:]
        first = last
        if len(run) >= count:
            yield (sorted({w[2] for w in run} - {w[2] for w in others}),
                   [b[1]-a[1] for a,b in zip(run, run[1:])])


def chanted_words(cues):
    """Yield (cue indices, step) of one word repeated four or more times at a steady step.
    The caller checks the beat and the mix.
    """
    for run, gaps in repeated_words(cues, 1.5, 4):
        step = median(gaps)
        if step >= .25 and sum(abs(g-step) <= .2*step for g in gaps) >= .75*len(gaps):
            yield run, step


def spaced_words(cues):
    """Yield the cue indices of one word repeated across three or more cues, with rests in between.
    Every gap must be one to four whole steps, and at least half of them a single step.
    Timing alone proves nothing here: the caller checks every cue in the mix.
    """
    for run, gaps in repeated_words(cues, 6., 5):
        # Overlapping cues can list their words out of order.
        if len(run) < 3 or not .4 <= min(gaps) <= 1.5:
            continue
        step = median(g for g in gaps if g <= 1.25*min(gaps))
        if not .5 <= step <= 1.5:
            continue
        steps = [round(g/step) for g in gaps]
        if (2 <= max(steps) <= 4 and 2*steps.count(1) >= len(steps)
                and all(abs(g-n*step) <= .15*step for g,n in zip(gaps, steps))):
            yield run


def onset_rise(audio, step):
    """Energy rises between blocks of `step` samples, around their mean."""
    import numpy as np
    x = np.asarray(audio, dtype=np.float32).reshape(len(audio),-1).mean(1)
    x = x[:len(x)//step*step].reshape(-1,step)
    rise = np.maximum(0, np.diff(np.log1p(500*np.sqrt(np.mean(x*x,axis=1)))))
    return rise - rise.mean()


def echo(rise, lag, slack):
    """Strongest autocorrelation within `slack` blocks of `lag`."""
    import numpy as np
    return max((float(np.dot(rise[:-n],rise[n:]) /
                (np.linalg.norm(rise[:-n])*np.linalg.norm(rise[n:])+1.e-9))
                for n in range(max(1,lag-slack),min(lag+slack+1,len(rise)//2))), default=0.)


def steady_beat(background, rate, origin, start, stop, period=None):
    """Whether the accompaniment around start..stop keeps a beat, of `period` seconds if given.
    Three successive beats must echo. A loud but unmeasured score has none.
    """
    if background is None or not rate:
        return False
    step = max(1, round(rate*.01))
    left = max(0, round((start-4-origin)*rate))
    left += (-(round(origin*rate) + left)) % step
    audio = background[left:max(0, round((stop+4-origin)*rate))]
    if len(audio) < 7.5*rate:
        return False
    rise = onset_rise(audio, step)
    lags, slack = (range(30,101), 1) if period is None else ((round(period*rate/step),), 3)
    pulse = max(min(echo(rise, lag*n, slack*n) for n in (1,2,3)) for lag in lags)
    return pulse >= .08 and pulse > median(echo(rise, lag, 0) for lag in range(30,200)) + .04


def struck_bed(background, rate, origin, start, stop):
    """Whether the accompaniment keeps striking new notes, at least one every two seconds.
    A band does so even when its beat cannot be measured. A level bed does not.
    """
    if background is None or not rate:
        return False
    audio = background[max(0, round((start-origin)*rate)):max(0, round((stop-origin)*rate))]
    if len(audio) < 2*rate:
        return False
    rise = onset_rise(audio, max(1, round(rate*.05)))
    return int((rise >= .2).sum()) >= .5*len(audio)/rate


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
    rise = onset_rise(background, step)

    def correlation(lag):
        return echo(rise, round(lag*rate/step), 12)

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


def melodic_chain(cues, evidence):
    """Recover the lines of an unaccompanied singer around a confirmed label.

    Without a score, single sung lines can be labeled speech. Walk out from a
    confident singing label through steady, held notes. Speech-like lines
    count only between clearly sung ones, and two of those must recur besides
    the label. A raised voice or a reply beside a song proves nothing.
    """
    def strength(cue):
        # 2 is clearly sung, 1 is melodic but speech-like, 0 is neither.
        row = evidence.get(cue['id']) or {}
        ev, _ = _events_dict(row.get('events'))
        f = row.get('features') or {}
        speech, song = ev.get('Speech'), max(ev.get(k, 0.) for k in SING_LABELS)
        run, held = f.get('tone_run_s') or 0., f.get('longest_held_note_s') or 0.
        reason = cue.get('nonverbal')
        if (speech is None or (f.get('tone_share') or 0.) < .35
                or (cue.get('unclear') and reason not in (
                    'singing_label', 'singing_held_note', 'chant_monotone', 'singing_continuation'))):
            return 0
        if speech <= .25 and run >= .6 and held >= .3 and (song >= .05 or reason == 'singing_label'):
            return 2
        if speech >= .6 or (speech >= .46 and song >= SING_LABEL_MIN):  # foreground speech over choir
            return 0
        return int(held >= .25 and run >= (.45 if speech >= .45 else .35))

    ranks = [strength(c) for c in cues]
    found = set()
    for anchor, cue in enumerate(cues):
        if cue.get('nonverbal') != 'singing_label' or ranks[anchor] < 2:
            continue
        for step in (-1, 1):
            proven, pending, sung, skipped = [], [], 0, False
            i = anchor + step
            while 0 <= i < len(cues):
                left = min(i, i-step)
                if not -.12 <= cues[left+1]['start'] - cues[left]['end'] <= 3.5:
                    break
                if ranks[i]:
                    pending.append(i)
                    if ranks[i] == 2:
                        proven += pending
                        pending = []
                        sung += 1
                    elif len(pending) > 2:
                        break
                elif skipped or cues[i]['end'] - cues[i]['start'] > .6:
                    break
                else:
                    # Look past one brief reply or noise, but never claim it.
                    skipped = True
                i += step
            if sung >= 2:
                found.update(proven)
    return sorted(i for i in found if not cues[i].get('unclear'))


def recurring_runs(keys):
    """Yield (positions, lag) of five or more words heard again `lag` words later.
    Single words in between may differ, as in a corrected lyric. None never matches.
    """
    for lag in range(1, len(keys)):
        run = []
        for i in [*(i for i in range(len(keys)-lag) if keys[i] and keys[i] == keys[i+lag]), None]:
            if run and (i is None or i-run[-1] > 2):
                if (len(run) >= 5 and len({keys[n] for n in run}) >= 4
                        and len(run) >= .75*(run[-1]-run[0]+1)):
                    yield run, lag
                run = []
            run.append(i)


def recurrent_verse(cues, evidence):
    """Recover the repeated lines of an unaccompanied singer, even across spoken remarks.

    Repeated words alone prove nothing. A confident singing label must itself
    recur, beside another repeated line and two more clearly sung ones. Every
    line needs its own melodic support and the pace of its other renditions.
    A full repeat of a labeled line, and the lines beside it, may be fainter.
    """
    def voice(cue):
        # Speech is None if the cue has no usable evidence.
        row = evidence.get(cue['id']) or {}
        ev, _ = _events_dict(row.get('events'))
        f = row.get('features') or {}
        speech, song = ev.get('Speech'), max(ev.get(k, 0.) for k in SING_LABELS)
        if cue.get('unclear') and cue.get('nonverbal') not in (
                'singing_held_note', 'chant_monotone', 'singing_continuation'):
            speech = None
        return speech, song, f.get('tone_share') or 0., f.get('tone_run_s') or 0.

    def strength(cue):
        # 2 is clearly sung, 1 is melodic but speech-like, 0 is neither.
        if cue.get('nonverbal') == 'singing_label':
            return 2
        speech, song, share, run = voice(cue)
        if (speech is None or speech >= .65
                or (speech >= .46 and song >= SING_LABEL_MIN)):  # foreground speech over choir
            return 0
        if (speech <= .35 and song >= .12) or (run >= .6 and share >= .6):
            return 2
        return int(share >= .35 and run >= (.4 if speech >= .45 else .3))

    if not any(c.get('nonverbal') == 'singing_label' for c in cues):
        return []
    ranks = [strength(c) for c in cues]
    texts = [[(re.sub(r'[\W_]', '', (w.get('text') or '').casefold()), w.get('start'))
              for w in cue.get('words') or ()] for cue in cues]
    texts = [[w for w in text if w[0]] for text in texts]

    def same_line(a, b, changed=0):
        # The whole line at a similar pace, with at most `changed` words replaced.
        one, two = texts[a], texts[b]
        if len(one) != len(two) or len(one) < 3 or any(t is None for _, t in one+two):
            return False
        if sum(v[0] != w[0] for v,w in zip(one, two)) > changed:
            return False
        steps = [median(float(w[1])-float(v[1]) for v,w in zip(text, text[1:])) for text in (one, two)]
        return max(steps) <= 1.75*min(steps)

    for label, cue in enumerate(cues):
        if cue.get('nonverbal') != 'singing_label' or len(texts[label]) < 6:
            continue
        for repeat in range(len(cues)):
            if repeat == label or not same_line(label, repeat):
                continue
            if not ranks[repeat]:
                speech, song, share, run = voice(cues[repeat])
                ranks[repeat] = int(speech is not None and speech <= .25 and song >= .02
                                    and share >= .3 and run >= .3)
            # Follow both renditions line by line. A clearly sung line supports
            # its counterpart, but a line that differs or is spoken ends the walk.
            for step in (-1, 1):
                i, j = label+step, repeat+step
                while ranks[repeat] and min(i, j) >= 0 and max(i, j) < len(cues) and same_line(i, j, 1):
                    for here, there in ((i, j), (j, i)):
                        if not ranks[here] and ranks[there] == 2:
                            speech, song, share, run = voice(cues[here])
                            ranks[here] = int(speech is not None and speech < .65 and song < SING_LABEL_MIN
                                              and share >= .5 and run >= .3)
                    if not (ranks[i] and ranks[j]):
                        break
                    i, j = i+step, j+step

    # A spoken line keeps its place, but cannot match a sung one.
    words = [(key if ranks[i] else None, float(start), i)
             for i, text in enumerate(texts) for key, start in text if start is not None]
    sizes = [len(text) for text in texts]
    keys = [w[0] for w in words]

    repeated, paces = defaultdict(set), defaultdict(list)
    for run, lag in recurring_runs(keys):
        # A sentence repeated near a song has no clearly sung line of its own.
        if not any(ranks[words[n+side][2]] == 2 for n in run for side in (0, lag)):
            continue
        for here, there in ((0, lag), (lag, 0)):
            lines = defaultdict(list)
            for n in run:
                lines[words[n+here][2]].append(n)
            for i, line in lines.items():
                repeated[i].update(n+here for n in line)
                if len(line) >= 2:
                    own, other = [median(words[b+side][1]-words[a+side][1] for a,b in zip(line, line[1:]))
                                  for side in (here, there)]
                    paces[i].append(max(own, other) <= 1.75*min(own, other))

    # A quotation holds other words too, and a spoken echo is usually faster.
    passages = []
    for i in sorted(repeated):
        if 3*len(repeated[i]) < 2*sizes[i]:
            continue
        if cues[i].get('nonverbal') != 'singing_label' and (not paces[i] or 2*sum(paces[i]) < len(paces[i])):
            continue
        if not passages or cues[i]['start'] - cues[passages[-1][-1]]['end'] > 15:
            passages.append([])
        passages[-1].append(i)

    found = []
    for passage in passages:
        if (not any(cues[i].get('nonverbal') == 'singing_label' for i in passage)
                or sum(ranks[i] == 2 for i in passage) < 3):
            continue
        # Compare lines in pairs, so a partial match cannot use up the words of a
        # later line. Three words with at most one shared leave each line two of its own.
        matched = [{keys[n] for n in repeated[i]} for i in passage]
        independent = any(min(len(a), len(b)) >= 3 and len(a & b) <= 1
                          for a,b in combinations(matched, 2))
        if independent and len(set().union(*matched)) >= 8:
            found += passage
    return [i for i in found if not cues[i].get('unclear')]
