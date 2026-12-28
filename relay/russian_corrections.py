"""Protect spoken clauses at window boundaries and apply local Russian corrections."""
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


def _window_break(cue, render_start, window):
    """Keep a cut-off clause for the window that can hear its ending.

    Windows are prepared ahead of playback, often before there is a committed
    take to match. Find the same break in their shared audio on either side.
    Only a cue extending into the analysis cut can lose its remaining words.
    """
    origin, render_end, end = window
    if render_start <= cue['start'] < render_end:
        edge, limit = render_end, end
        if re.search(r'[.!?…。！？؟۔।॥]["»”’」』）)]*$', cue['text'].strip()):
            return None
    elif cue['start'] < render_start < cue['end']:
        edge, limit = render_start, render_start + (render_start - origin)
        # The new reading must actually extend past the earlier analysis.
        if cue['end'] <= limit:
            return None
    else:
        return None
    if limit - edge < 1 or cue['end'] < limit - .15:
        return None
    words = cue.get('words') or []
    for i in range(len(words)-2, 2, -1):
        left, right = words[i-1], words[i]
        if (not edge <= right['start'] <= limit - .4 or left['end'] - cue['start'] < 1
                or words[i+1]['start'] >= limit or left['end'] > right['start']
                or any(a < right['start'] and b > left['end'] for a,b in cue.get('overlap_intervals', ()))):
            continue
        # Use the last clause break or a prepositional phrase that
        # introduces a capitalized place or person.
        if (left['text'].strip().endswith((',', ';', ':', '，', '；', '：', '、', '،', '؛')) or
                (cue.get('language') in ('ru','rus')
                 and right['text'].strip().lower() in ('в', 'на', 'из', 'к', 'от', 'до')
                 and re.match(r'[А-ЯЁ][а-яё]', words[i+1]['text'].strip()))):
            return i
    return None


def previous_cuts(folder, scope, revision, render_start):
    """Read only this job's adjacent, matching prepared window. A committed take wins."""
    folder = Path(folder)
    match = re.fullmatch(r'chunk-(\d{6})', folder.name)
    if (not match or not int(match[1]) or not scope or not scope.get('source_fingerprint')
            or not scope.get('engine_fingerprint') or scope.get('audio_index') is None):
        return []
    path = folder.parent / ('chunk-%06d' % (int(match[1])-1)) / 'actor-prepared-plan.json'
    try:
        plan = json.loads(path.read_text(encoding='utf-8'))
        if (plan.get('protection_scope') != scope or plan.get('engine_fingerprint') != scope['engine_fingerprint']
                or plan['report']['render_end'] != render_start):
            return []
        return [dict(source_start=c['start'], source_end=c['end'], end=c['end'],
                     source_text=c['text'], language=c['language'], prepared=True)
                for c in plan['all_cues'] if revision is not None and c.get('boundary_revision') == revision
                and c['start'] < render_start < c['end']
                and c['end'] <= plan['report']['end'] and isinstance(c['text'], str)]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError):
        return []


def _measured_break(cue, prior, render_start):
    """Use the recorded source cut, never a later comma in a revised transcript."""
    if len(prior) != 1 or not cue['start'] < render_start < cue['end']:
        return None
    take = prior[0]
    boundary = take.get('source_end')
    if boundary is None or take.get('end') is None or abs(cue['start'] - take.get('source_start', -1)) > .15:
        return None
    words = cue.get('words') or []
    # Cropping the same audio can move timestamps and punctuation. Prefer
    # the first word clear of BOTH the recorded cut and the actual take.
    # _continuation also checks the prefix, so a later arbitrary word cannot
    # become a cut just because its timestamp fits.
    floor=max(boundary-.05,take['end'],render_start)
    return next((i for i in range(3,len(words))
                 if words[i]['start']>=floor and cue['end']-words[i]['start']>=.35),None)


def _continuation(cue, prior, render_start, window_cut=None):
    """Find extra source words revealed after the preceding window cut off mid-line."""
    if render_start is None or len(prior) != 1 or not cue['start'] < render_start < cue['end']:
        return None
    take = prior[0]
    if (take.get('source_end') is None or take.get('end') is None
            or abs(take.get('source_start', -1) - cue['start']) > .15):
        return None
    words = cue.get('words') or []
    floor = max(take['source_end']-(.05 if window_cut else 0.),take['end'],render_start)
    source = (take.get('source_text') or '').strip().casefold()
    # In scripts without inter-word spaces the prefix may be a single
    # regex token. Match the complete measured prefix before tokenizing.
    if (window_cut and not re.search(r'\s', source)
            and re.findall(r'\w',source) == re.findall(r'\w',''.join(w['text'] for w in words[:window_cut]).casefold())
            and sum(any(ch.isalpha() for ch in w['text']) for w in words[:window_cut]) >= 3
            and words[window_cut]['start'] >= floor
            and cue['end'] - words[window_cut]['start'] >= .35):
        return window_cut
    prefix = re.findall(r'\w+', source)
    if len(prefix) < 3:
        return None
    heard = []
    for i, word in enumerate(words[:-1] if window_cut else words[:-2]):
        heard.extend(re.findall(r'\w+', word['text'].casefold()))
        if heard != prefix:
            # Only at the recorded end, allow a single internal word to
            # differ while both boundary words and the onset still match.
            if window_cut != i+1 or abs(word['end'] - take['source_end']) > .30:
                continue
            substitution = (len(prefix) >= 5 and len(heard) == len(prefix)
                            and prefix[0] == heard[0] and prefix[-2:] == heard[-2:]
                            and sum(x != y for x,y in zip(prefix,heard)) == 1)
            preposition = (cue.get('language') in ('ru','rus') and len(prefix) >= 7
                           and len(heard) == len(prefix)+1
                           and any(heard[j] in ('в','к','с') and heard[:j]+heard[j+1:] == prefix
                                   for j in range(1, len(heard)-1)))
            if not (substitution or preposition):
                continue
        onset = words[i+1]['start']
        boundary = take['source_end']
        measured = window_cut == i+1
        if ((measured or abs(word['end']-boundary) <= .3) and onset >= floor
                and cue['end']-onset >= (.35 if measured else .65)):
            return i+1
        break
    return None


def split_exchanges(doc, cues, issues, committed=(), render_start=None, *, window=None, prepared=(), revision=None):
    """Split a reviewed speaker change or a window continuation between words.

    Leave protected audio, recognition issues and ambiguous matches alone.
    All words retain their measured times. Never create audio from the review.
    The optional window contains the analysis start, render end and analysis end.
    """
    from .language import iso
    matches = reviewed(doc, cues)
    blocked = {i.get('cue') for i in issues if i.get('kind') != 'speaker_unresolved'}
    children = {}
    result = []
    for cue in cues:
        # Only the YouTube cue-start path supplies a window. Keep reviewed
        # changes and the older exact-prefix recovery Russian-only.
        russian = cue.get('language') in ('ru', 'rus')
        language = iso(cue.get('language'))
        if not russian and (not window or not re.fullmatch('[a-z]{2,3}', language)
                            or language in ('en', 'und', 'zxx', 'mul')):
            result.append(cue)
            continue
        cut = matches.get(cue['id'], {}).get('split_at_word')
        words = cue.get('words') or []
        prior = [t for t in committed if t.get('source_start', t.get('start')) < cue['end']
                 and t.get('source_end', t.get('end')) > cue['start']]
        window_cut = None
        if window and cue['id'] not in matches:
            if not prior:
                prior = [t for t in prepared if t['source_start'] < cue['end'] and t['source_end'] > cue['start']]
                if any(iso(t['language']) != language for t in prior):
                    result.append(cue)
                    continue
            window_cut = (_measured_break(cue, prior, render_start) if prior
                          else _window_break(cue, render_start, window))
            # Record a whole, unsplit line at the analysis edge too. A new
            # comma in a second reading cannot move that decision earlier.
            if (revision is not None and not prior and render_start <= cue['start'] < window[1] < cue['end']
                    and cue['end'] >= window[2] - .15 and cue.get('basis') == 'audio'):
                cue = dict(cue, boundary_revision=revision)
        if not russian and not window_cut:
            result.append(cue)
            continue
        if prior:
            # Keep prior takes immutable. Never detach a tail underneath one.
            cut = _continuation(cue, prior, render_start, window_cut)
            if not russian and cut != window_cut:
                cut = None
        elif window_cut:
            cut = window_cut
        # Some recognizers include leading spaces in their word tokens,
        # others use separate words or a script without spaces. Accept only
        # the reconstruction that reproduces the actual cue text.
        spaced = window_cut and ''.join(w['text'] for w in words).strip() != cue['text'].strip()
        def text_of(part):
            if spaced:
                return ' '.join(w['text'].strip() for w in part)
            return ''.join(w['text'] for w in part).strip()
        if (type(cut) is not int or not 0 < cut < len(words) or cue['id'] in blocked
                or cue.get('basis') != 'audio'
                or cue.get('caption_index') is not None or any(cue.get(k) for k in
                    ('caption', 'unclear', 'overlapped', 'turn_overlap', 'nonverbal', 'singing'))
                or any(a < words[cut]['start'] and b > words[cut-1]['end']
                       for a, b in cue.get('overlap_intervals', ()))
                or any(w['start'] >= w['end'] for w in words)
                or any(a['end'] > b['start'] for a, b in zip(words, words[1:]))
                or abs(words[0]['start'] - cue['start']) > .01 or abs(words[-1]['end'] - cue['end']) > .01
                or min(words[cut-1]['end'] - cue['start'], cue['end'] - words[cut]['start']) < .35
                or text_of(words) != cue['text'].strip()):
            result.append(cue)
            continue
        for part in (words[:cut], words[cut:]):
            a, b = part[0]['start'], part[-1]['end']
            text = text_of(part)
            key = hashlib.sha256(('%0.3f:%0.3f:%s' % (a, b, text)).encode()).hexdigest()[:24]
            reason = ('prepared_prefix' if prior and prior[0].get('prepared') else
                      'committed_prefix' if prior else 'window_clause' if window_cut else 'reviewed_exchange')
            row = dict(cue, id=key, words=part, text=text, start=a, end=b, speech_start=a, speech_end=b,
                       cue_seconds=b-a, split_parent=cue['id'], speaker=cue.get('speaker') if prior or window_cut else None,
                       split_reason=reason, f0_median_hz=None)
            if reason == 'window_clause' and a >= window[1]:
                row.pop('boundary_revision', None)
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
