"""Apply local, time-scoped Russian speech recognition corrections to translation inputs."""
import json
import re
from pathlib import Path


def load(config, stream):
    """A selection may have a private vocabulary file. Bad or missing data is optional."""
    video = stream.get('kevflix_youtube_id') if isinstance(stream, dict) else None
    if not isinstance(video, str) or not re.fullmatch(r'[A-Za-z0-9_-]{11}', video):
        return ()
    file = getattr(config, 'file', None)
    if not file:
        return ()
    path = Path(file).parent / 'russian-corrections' / (video + '.json')
    try:
        with path.open('rb') as handle:
            data = handle.read(65537)
        if len(data) > 65536:
            return ()
        doc = json.loads(data.decode('utf-8-sig'))
    except (OSError, ValueError, RecursionError):
        return ()
    # YouTube IDs are case sensitive even on a case insensitive filesystem.
    if not isinstance(doc, dict) or doc.get('video_id') != video:
        return ()
    items = doc.get('corrections')
    if not isinstance(items, list) or len(items) > 256:
        return ()
    rules = []
    for item in items:
        if not isinstance(item, dict):
            continue
        at, heard, intended = (item.get(k) for k in ('at', 'heard', 'intended'))
        if type(at) not in (int, float) or not 0 <= at <= 1e7:
            continue
        # Literal words only. Neither regular expressions nor translation directions.
        if not all(isinstance(s, str) and len(s) <= 96 and
                   re.fullmatch(r'[А-Яа-яЁё]+(?:[ -][А-Яа-яЁё]+){0,7}', s) for s in (heard, intended)):
            continue
        rules.append((at, heard, intended))
    return rules


def apply(rows, cues, rules):
    """Keep raw ASR and its timing intact. Ambiguous or competing edits are skipped."""
    if not rules:
        return []
    by_id = {cue['id']: cue for cue in cues}
    changes = []
    for row in rows:
        cue = by_id.get(row['id'])
        if row.get('language') not in ('ru', 'rus') or not cue or cue.get('unclear'):
            continue
        text = row['text']
        spans = []
        for at, heard, intended in rules:
            if not cue['start'] - .5 <= at <= cue['end'] + .5:
                continue
            found = list(re.finditer(r'(?<![\w-])' + re.escape(heard) + r'(?![\w-])', text, re.I))
            if len(found) == 1:
                spans.append((*found[0].span(), intended))
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            continue
        for start, end, intended in reversed(spans):
            changes.append(dict(cue=row['id'], heard=text[start:end], intended=intended))
            text = text[:start] + intended + text[end:]
        row['text'] = text
    return changes
