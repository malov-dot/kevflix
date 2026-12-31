"""Find a performed song whose isolated lines all sound like speech.

A theatrical singer over a band can score as ordinary speech in every single
line. No line is judged alone here: a passage needs melodic lines, music that
never stops, and a singer heard in several separate slices of the ORIGINAL mix.
Limits come from four windows of one song and one of talking over music.

The bridge at the end is separate: it judges single lines, but only those that
confirmed singing encloses on both sides.
"""
from statistics import median

from .nonverbal import _events_dict

SLICE = 6.          # seconds, counted from the window start; the limits below were measured on this grid
MAX_SLICES = 12
# No choir, chant or humming: a wordless score behind dialogue can have those.
SINGERS = ('Singing', 'Male singing', 'Female singing', 'Child singing')
CONFIRMED = ('singing_label', 'singing_held_note', 'chant_monotone', 'singing_continuation')
RECOGNIZED = ('singing_label', 'singing_held_note')     # heard in the line itself, not inferred from its neighbours
MAX_BRIDGED = 6     # lines heard in the mix for the bridge


def _shared(cue, start, stop):
    return max(0., min(cue['end'], stop) - max(cue['start'], start))


def _lines(cues, evidence):
    """{cue index: whether it is melodic}. Uncertain cues count only as confirmed singing."""
    lines = {}
    for i, cue in enumerate(cues):
        if cue.get('unclear'):
            if cue.get('nonverbal') in CONFIRMED:
                lines[i] = True
            continue
        f = (evidence.get(cue['id']) or {}).get('features') or {}
        lines[i] = (cue['end']-cue['start'] >= .8 and (f.get('tone_share') or 0.) >= .3
                    and (f.get('longest_held_note_s') or 0.) >= .14)
    return lines


def _mostly_melodic(lines, seconds):
    """Three melodic lines or more, making up half of the lines or of their time. `seconds` is {cue index: time}."""
    heard = {i: s for i, s in seconds.items() if s}
    melodic = [s for i, s in heard.items() if lines[i]]
    return len(melodic) >= 3 and (2*len(melodic) >= len(heard) or 2*sum(melodic) >= sum(heard.values()))


def _speaker(cue):
    """The speaker label, or None if unknown: two unknown voices are not the same one."""
    name = cue.get('speaker')
    return None if name is None or str(name).strip().lower() in ('', 'unknown') else name


def passage_slices(cues, evidence, bed_levels, origin, length):
    """Slices of the window worth hearing in the mix, as [start, end] from its start.

    `bed_levels(start, end)` gives the lower quintile and median level of the
    accompaniment. Music must continue for three slices or more, with mostly
    melodic lines in three of them in a row or over its whole length. All of it
    is then measured. This only selects what to measure.
    """
    lines = _lines(cues, evidence)
    voices = [f['rms_active_db'] for i in lines
              for f in [(evidence.get(cues[i]['id']) or {}).get('features') or {}]
              if f.get('rms_active_db') is not None]
    if not voices:
        return []
    voice = median(voices)
    count = int((length + SLICE/2) // SLICE)        # a rest shorter than half a slice is not judged

    def phrases(first, stop):
        here = {i: _shared(cues[i], origin + SLICE*first, origin + SLICE*stop) for i in lines}
        return (_mostly_melodic(lines, here)
                # Confirmed singing alone gives no reason to measure again.
                and any(lines[i] and seconds and not cues[i].get('unclear') for i, seconds in here.items()))

    def accompanied(n):
        # Quiet moments between phrases are part of the music, so only near silence ends it.
        levels = bed_levels(origin + SLICE*n, origin + min(SLICE*(n+1), length))
        return levels is not None and levels[0] >= voice - 35 and levels[1] >= voice - 20

    runs = [[]]
    for n in range(count):
        if accompanied(n):
            runs[-1].append(n)
        elif runs[-1]:
            runs.append([])

    distance = {}       # slices between each candidate and the nearest melodic lines
    for run in runs:
        if len(run) < 3:
            continue
        near = {m for n in run[:-2] if phrases(n, n+3) for m in range(n, n+3)}
        if not near and phrases(run[0], run[-1]+1):
            near = set(run)
        if near:
            distance.update({n: min(abs(n-m) for m in near) for n in run})
    # If there are too many, the ones around the melodic lines matter most.
    found = sorted(distance, key=lambda n: (distance[n], n))[:MAX_SLICES]
    return [[SLICE*n, min(SLICE*(n+1), length)] for n in sorted(found)]


def sung_lines(cues, evidence, slices, heard, origin):
    """Indices of the undecided cues that belong to a song. `heard` has the mix labels of each slice."""
    if not slices or len(heard) != len(slices):
        return []
    lines = _lines(cues, evidence)
    spans = {round(a/SLICE): (origin+a, origin+b) for a,b in slices}
    scores = {}
    for n, events in zip(spans, heard):
        ev, _ = _events_dict(events)
        # Only the top labels are returned: a missing one is below them all.
        scores[n] = (ev.get('Music', 0.), ev.get('Speech', min(ev.values(), default=1.)),
                     max(ev.get(k, 0.) for k in SINGERS))
    for i in lines:
        row = evidence.get(cues[i]['id'])
        rows = [list(scores[n]) for n, span in spans.items() if _shared(cues[i], *span)]
        if row is not None and rows:
            row['song_passage_scores'] = rows  # music, speech, singer

    def hinted(n):
        # Some singer over the music, with a recognized voice. Music alone never counts.
        music, speech, singer = scores[n]
        return (music >= .5 and music >= speech and singer >= .005
                and sum(_shared(cues[i], *spans[n]) for i in lines) >= 1)

    def sung(n):
        music, speech, _ = scores[n]
        return hinted(n) and speech <= .35 and music >= speech + .2

    def continues(n):
        # Between two such slices a lyric may pass for speech, but the music must go on.
        return n in scores and scores[n][0] >= .5 and scores[n][0] >= scores[n][1] - .1

    runs = []
    for n in scores:
        if hinted(n):
            if (not runs or n - runs[-1][-1] > 3
                    or not all(continues(m) for m in range(runs[-1][-1]+1, n))):
                runs.append([])
            runs[-1].append(n)

    def seconds(indices):
        return sum(cues[i]['end']-cues[i]['start'] for i in indices)

    def share(i, numbers):
        return sum(_shared(cues[i], *spans[n]) for n in numbers) / max(seconds([i]), 1.e-6)

    found = set()
    for run in runs:
        # Three slices reach over at least 18 seconds. One must be more than a trace.
        confirmed = [n for n in run if sung(n)]
        if len(run) < 3 or len(confirmed) < 2 or max(scores[n][2] for n in confirmed) < .015:
            continue
        # The passage ends with its last singer, so talk before or after it is dubbed.
        members = [i for i in lines if share(i, range(run[0], run[-1]+1)) >= .75]
        melodic = [i for i in members if lines[i]]
        if not _mostly_melodic(lines, {i: seconds([i]) for i in members}):
            continue
        # Where the mix sounds like speech, only a known voice that also sings elsewhere counts.
        clear = {i for i in melodic if share(i, confirmed) >= .5}
        singers = {_speaker(cues[i]) for i in clear} - {None}
        kept = {i for i in melodic if i in clear or _speaker(cues[i]) in singers}
        # A line without a steady tone needs a confirmed slice and sung lines on both sides.
        found |= kept | {i for i in members if not lines[i] and share(i, confirmed) >= .99
                         and i-1 in kept and i+1 in kept
                         and cues[i]['start']-cues[i-1]['end'] <= 1.5
                         and cues[i+1]['start']-cues[i]['end'] <= 1.5}
    return sorted(i for i in found if not cues[i].get('unclear'))


def _scores(events):
    """Music, speech and singer. Only the top labels are returned: missing speech is below them all."""
    ev, _ = _events_dict(events)
    return (ev.get('Music', 0.), ev.get('Speech', min(ev.values(), default=1.)),
            max(ev.get(k, 0.) for k in SINGERS))


def _bridge_kind(cue, row):
    """'held' for a note with a singer in the isolated voice, 'doubtful' if only the mix can tell, None for speech."""
    f = row.get('features') or {}
    share, note = f.get('tone_share') or 0., f.get('longest_held_note_s') or 0.
    _, speech, singer = _scores(row.get('events'))
    duration = cue['end']-cue['start']
    if duration > SLICE:        # could hide a spoken half
        return None
    if speech <= .25 and ((note >= .4 and share >= .3 and singer >= .02)
                          # A syllable is too short for a long note, so the singer must outweigh the speech.
                          or (note >= .15 and share >= .6 and singer >= .1 and singer > speech)):
        return 'held'
    if duration >= 1 and speech <= .6 and ((note >= .2 and share >= .5) or (note >= .4 and share >= .3)):
        return 'doubtful'
    return None


def bridge_lines(cues, evidence):
    """Undecided lines enclosed by confirmed singing, as (held, doubtful) indices. Speakers are not compared.

    Held lines need recognized singing on both sides. Between inferred singing
    they are doubtful too, and every doubtful line must be heard in the mix.
    One clearly spoken line means that people talk there: nothing is bridged.
    """
    held, doubtful = [], []
    anchors = [i for i, cue in enumerate(cues)
               if cue.get('unclear') and cue.get('nonverbal') in (*RECOGNIZED, 'singing_continuation')]
    for left, right in zip(anchors, anchors[1:]):
        middle = range(left+1, right)
        if (not 1 <= len(middle) <= 3 or any(cues[i].get('unclear') for i in middle)
                or cues[right]['start']-cues[left]['end'] > 12
                # Overlapping lines may be talk over the singer.
                or not all(0 <= cues[i+1]['start']-cues[i]['end'] <= 2.5 for i in range(left, right))):
            continue
        kinds = {i: _bridge_kind(cues[i], evidence.get(cues[i]['id']) or {}) for i in middle}
        if None in kinds.values():
            continue
        recognized = all(cues[i]['nonverbal'] in RECOGNIZED for i in (left, right))
        for i, kind in kinds.items():
            if kind == 'held' and recognized:
                held.append(i)
            elif cues[i]['end']-cues[i]['start'] >= 1:
                doubtful.append(i)
    return held, doubtful[:MAX_BRIDGED]


def bridged_in_mix(cues, evidence, doubtful, heard):
    """The doubtful lines with a singer of their own. `heard` has the mix labels of each line alone."""
    found = []
    for i, events in zip(doubtful, heard):
        music, speech, singer = _scores(events)
        evidence[cues[i]['id']]['song_bridge_scores'] = [music, speech, singer]
        if music >= .4 and speech < .3 and music >= 1.6*speech and singer >= .03:
            found.append(i)
    return found


def context_spans(cues, evidence, doubtful, origin, length):
    """Slices for a second hearing of doubtful lines the mix left open, as {cue index: [start, end]} from the window start.

    A short line can score between singing and speech when heard alone. Neighbours
    could drown out a remark, so its own mix must already have some singer and
    less speech than music, and singing must be confirmed directly on both sides.
    The passage around it needs four such lines, two of them recognized.
    """
    def open_line(i):
        music, speech, singer = evidence[cues[i]['id']].get('song_bridge_scores') or (0., 1., 0.)
        return music > speech and speech <= .35 and singer >= .005

    def sung(i):
        return cues[i].get('unclear') and cues[i].get('nonverbal') in (*RECOGNIZED, 'singing_continuation')

    def joined(i):
        return 0 <= cues[i+1]['start']-cues[i]['end'] <= 2.5

    undecided = {i for i in doubtful if not cues[i].get('unclear') and open_line(i)}
    spans = {}
    for i in sorted(undecided):
        cue = cues[i]
        # A shorter line would be judged by its neighbours, a longer one by the same audio again.
        if not SLICE/3 <= cue['end']-cue['start'] <= 2*SLICE/3:
            continue
        first = last = i
        while first > 0 and joined(first-1) and (sung(first-1) or first-1 in undecided):
            first -= 1
        while last+1 < len(cues) and joined(last) and (sung(last+1) or last+1 in undecided):
            last += 1
        if not (first < i < last and sung(i-1) and sung(i+1)):
            continue
        singing = [cues[n]['nonverbal'] for n in range(first, last+1) if sung(n)]
        if len(singing) < 4 or sum(kind in RECOGNIZED for kind in singing) < 2:
            continue
        # Centred on the line, but never beyond the passage: talk around it is not part of the song.
        low, high = max(cues[first]['start'], origin), min(cues[last]['end'], origin+length)
        start = min(max((cue['start']+cue['end']-SLICE)/2, low), high-SLICE)
        if low <= start <= cue['start'] and cue['end'] <= start+SLICE:
            spans[i] = [start-origin, start-origin+SLICE]
    return spans


def sung_in_context(cues, evidence, spans, heard):
    """The lines of `context_spans` whose slice is sung, by the limits of a confirmed slice in `sung_lines`."""
    found = []
    for i, events in zip(spans, heard):
        music, speech, singer = _scores(events)
        evidence[cues[i]['id']]['song_context_scores'] = [music, speech, singer]
        if music >= .5 and speech <= .35 and music >= speech + .2 and singer >= .015:
            found.append(i)
    return found
