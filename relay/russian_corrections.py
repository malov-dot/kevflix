"""Apply local, time-scoped Russian speech recognition corrections to translation inputs."""
import json
import re
from pathlib import Path


def document(config, stream):
    """A selection may have a private vocabulary file. Bad or missing data is optional."""
    video = stream.get('kevflix_youtube_id') if isinstance(stream, dict) else None
    if not isinstance(video, str) or not re.fullmatch(r'[A-Za-z0-9_-]{11}', video):
        return {}
    file = getattr(config, 'file', None)
    if not file:
        return {}
    path = Path(file).parent / 'russian-corrections' / (video + '.json')
    try:
        with path.open('rb') as handle:
            data = handle.read(65537)
        if len(data) > 65536:
            return {}
        doc = json.loads(data.decode('utf-8-sig'))
    except (OSError, ValueError, RecursionError):
        return {}
    # YouTube IDs are case sensitive even on a case insensitive filesystem.
    if not isinstance(doc, dict) or doc.get('video_id') != video:
        return {}
    return doc


def load(config, stream):
    return vocabulary(document(config, stream))


def vocabulary(doc):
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


def reviewed(doc, cues):
    """Local review applies only to one Russian cue with matching words AND start time."""
    lines = doc.get('reviewed_lines')
    if not isinstance(lines, list) or len(lines) > 256:
        return {}
    indexed = {}
    for item in lines:
        if not isinstance(item, dict):
            continue
        at, source = item.get('at'), item.get('source')
        if type(at) not in (int, float) or not 0 <= at <= 1e7:
            continue
        if not isinstance(source, str) or not 1 <= len(source) <= 320:
            continue
        # A Russian film may contain songs performed in another language.
        languages = ('ru', 'rus', 'uk', 'ukr') if item.get('kind') == 'song' else ('ru', 'rus')
        matches = [c for c in cues if c.get('language') in languages and
                   abs(c['start'] - at) <= .55 and c['text'].strip().casefold() == source.strip().casefold()]
        if len(matches) != 1:
            continue
        indexed.setdefault(matches[0]['id'], []).append(item)
    return {key: values[0] for key, values in indexed.items() if len(values) == 1}


def classify(doc, cues, evidence):
    """Resolve reviewed speech vs. music mistakes without reviving silent or inaudible spans."""
    updates = {}
    matches = reviewed(doc, cues)
    for cue in cues:
        key = cue['id']
        kind = matches.get(key, {}).get('kind')
        reason = cue.get('nonverbal')
        if kind == 'song' and not cue.get('unclear'):
            cue.update(unclear=True, nonverbal='reviewed_song')
        elif kind == 'dialogue' and reason in ('singing_label', 'chant_monotone', 'singing_continuation',
                                               'nonspeech_burst:sneeze') and key in evidence:
            cue.pop('nonverbal', None)
            cue['unclear'] = False
        else:
            continue
        updates[key] = dict(original=reason, reviewed=kind)
    return updates


def translated_batch(rows, cues, doc, translate):
    """Route only unresolved lines to translation. All voice and readback checks still apply."""
    from . import russian
    choices = reviewed(doc, cues)
    results = [None] * len(rows)
    todo = []
    for i, row in enumerate(rows):
        line = choices.get(row['id'], {}).get('english')
        if (row.get('language') in ('ru', 'rus') and isinstance(line, str) and
                re.fullmatch(r"[A-Za-z0-9 ,.'’?!…—-]{1,160}", line) and re.search('[A-Za-z]', line)
                and not russian.problem(row['text'], line) and not russian.says_more(row['text'], line)):
            results[i] = (line.strip(), 'reviewed-russian-speech')
        else:
            todo.append(i)
    if todo:
        pending = translate([russian.request(rows[i]) for i in todo])
        if len(pending) != len(todo):
            raise ValueError('Incomplete translation batch')
        for i, result in zip(todo, pending):
            results[i] = result
    return results
