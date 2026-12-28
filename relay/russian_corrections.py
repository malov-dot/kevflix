"""Apply local, time-scoped Russian speech recognition corrections to translation inputs."""
import hashlib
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


def _continuation(cue, prior, render_start):
    """Find extra source words revealed after the preceding window cut off mid-line."""
    if render_start is None or len(prior) != 1 or not cue['start'] < render_start < cue['end']:
        return None
    take = prior[0]
    if abs(take.get('source_start', -1) - cue['start']) > .15:
        return None
    prefix = re.findall(r'\w+', (take.get('source_text') or '').casefold())
    if len(prefix) < 3:
        return None
    words = cue.get('words') or []
    heard = []
    for i, word in enumerate(words[:-1]):
        heard.extend(re.findall(r'\w+', word['text'].casefold()))
        if heard != prefix:
            continue
        onset = words[i+1]['start']
        boundary = take['source_end']
        if (abs(word['end']-boundary) <= .3 and onset >= max(boundary, take['end'], render_start)
                and cue['end']-onset >= .65 and len(words)-i-1 >= 2):
            return i+1
        break
    return None


def split_exchanges(doc, cues, issues, committed=(), render_start=None):
    """Separate a reviewed speaker change at an existing source word boundary.

    Leave protected audio, recognition issues and ambiguous matches alone.
    All words retain their measured times. Never create audio from the review.
    """
    matches = reviewed(doc, cues)
    blocked = {i.get('cue') for i in issues if i.get('kind') != 'speaker_unresolved'}
    children = {}
    result = []
    for cue in cues:
        cut = matches.get(cue['id'], {}).get('split_at_word')
        words = cue.get('words') or []
        prior = [t for t in committed if t.get('source_start', t.get('start')) < cue['end']
                 and t.get('source_end', t.get('end')) > cue['start']]
        if prior:
            # Keep prior takes immutable. Only an exact prefix can be separated.
            cut = _continuation(cue, prior, render_start)
        if (type(cut) is not int or not 0 < cut < len(words) or cue['id'] in blocked
                or cue.get('language') not in ('ru', 'rus') or cue.get('basis') != 'audio'
                or cue.get('caption_index') is not None or any(cue.get(k) for k in
                    ('caption', 'unclear', 'overlapped', 'turn_overlap', 'nonverbal'))
                or any(a < words[cut]['start'] and b > words[cut-1]['end']
                       for a, b in cue.get('overlap_intervals', ()))
                or any(w['start'] >= w['end'] for w in words)
                or any(a['end'] > b['start'] for a, b in zip(words, words[1:]))
                or abs(words[0]['start'] - cue['start']) > .01 or abs(words[-1]['end'] - cue['end']) > .01
                or min(words[cut-1]['end'] - cue['start'], cue['end'] - words[cut]['start']) < .35
                or ''.join(w['text'] for w in words).strip() != cue['text'].strip()):
            result.append(cue)
            continue
        for part in (words[:cut], words[cut:]):
            a, b = part[0]['start'], part[-1]['end']
            text = ''.join(w['text'] for w in part).strip()
            key = hashlib.sha256(('%0.3f:%0.3f:%s' % (a, b, text)).encode()).hexdigest()[:24]
            row = dict(cue, id=key, words=part, text=text, start=a, end=b, speech_start=a, speech_end=b,
                       cue_seconds=b-a, split_parent=cue['id'], speaker=cue.get('speaker') if prior else None,
                       split_reason='committed_prefix' if prior else 'reviewed_exchange', f0_median_hz=None)
            overlaps = [[max(a, x), min(b, y)] for x, y in cue.get('overlap_intervals', ()) if x < b and a < y]
            row.update(overlap_intervals=overlaps, overlap_seconds=sum(y-x for x, y in overlaps))
            if not overlaps:
                row.pop('overlap_relaxed', None)
            for name in ('dialogue_unit', 'source_cue_ids', 'source_intervals', 'local_speaker',
                         'voice_source', 'line_reference', 'film_speaker'):
                row.pop(name, None)
            result.append(row)
            children.setdefault(cue['id'], []).append(key)
    if children:
        issues[:] = [dict(item, cue=child, reviewed_parent=item['cue']) if child else item
                     for item in issues for child in children.get(item.get('cue'), [None])]
    return result


def match_actors(doc, cues, refused, voices, picks):
    """A reviewed actor can reuse a clean line from the same analysis window.

    Both entries must match this upload by time and source words. Only an
    already admitted own-line sample is eligible, never a borrowed voice.
    """
    matches = reviewed(doc, cues)
    roles = {k: r['actor'] for k, r in matches.items() if type(r.get('actor')) is int and 1 <= r['actor'] <= 128
             and r.get('kind') != 'song'}
    def clean(c):
        span = c['line_reference'].get('source_interval')
        if not span or len(span) != 2:
            return False
        a, b = span
        return not any(x < b and a < y for x, y in c.get('overlap_intervals', ()))
    donors = [c for c in cues if c['id'] in roles and matches[c['id']].get('sample') is True
              and c['id'] not in refused and c.get('speaker') in voices and c.get('line_reference')
              and not any(c.get(k) for k in ('unclear', 'overlapped', 'turn_overlap')) and clean(c)]
    evidence = {}
    already_lending = {p['donor']['id'] for p in picks.values()}
    for cue in cues:
        key = cue['id']
        item = matches.get(key, {})
        # A separately reviewed mixed take can have an approved own clip
        # but contain the preceding actor at its edge. Never form a chain.
        replace = (item.get('use_sample') is True and item.get('sample') is not True
                   and key not in already_lending and key not in refused and cue.get('speaker') in voices)
        if (key not in roles or not (replace or refused.get(key) in ('reference_too_short', 'reference_not_one_raw_speaker'))
                or any(cue.get(k) for k in ('unclear', 'overlapped', 'turn_overlap'))):
            continue
        if key in picks and roles.get(picks[key]['donor']['id']) not in (None, roles[key]):
            picks.pop(key)
        choices = []
        for other in donors:
            if roles[other['id']] != roles[key]:
                continue
            gap = max(0., cue['start'] - other['end'], other['start'] - cue['end'])
            if gap <= 25:
                choices.append((gap, other))
        if not choices:
            continue
        gap, donor = min(choices, key=lambda pair: pair[0])
        cue['reviewed_actor'] = roles[key]
        donor['reviewed_actor'] = roles[key]
        donor['reviewed_sample'] = True
        picks[key] = dict(donor=donor, same_raw_label=False, gap_seconds=round(gap, 3),
                          pitch_mismatch=None, label_relation='reviewed-actor', adjacent=gap <= 2,
                          borrower_local_speaker=cue.get('local_speaker'), donor_local_speaker=donor.get('local_speaker'))
        evidence[key] = donor['id']
    return evidence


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
