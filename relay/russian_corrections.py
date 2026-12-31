"""Preserve measured spoken clauses across live audio window boundaries."""
import hashlib
import json
import re
from pathlib import Path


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


def _suffix_continuation(cue, prior, render_start, window, cues, committed):
    """Find new words after a take that began before this analysis could hear it.

    Only the end of the earlier source is audible here, so its start cannot be
    compared. Every word heard before the cut must instead be the unique end
    of the recorded source, finishing at the recorded time.
    """
    if render_start is None or len(prior) != 1 or not cue['start'] < render_start < cue['end']:
        return None
    take = prior[0]
    origin, render_end, _ = window
    begin, boundary = take.get('source_start'), take.get('source_end')
    text = (take.get('source_text') or '').strip()
    if (begin is None or boundary is None or take.get('end') is None
            or not begin < origin <= cue['start'] <= origin + .6
            or not text.endswith((',', ';', ':', '،', '؛'))):
        return None
    source = re.findall(r'\w+', text.casefold())
    words = cue.get('words') or []
    spoken = [re.findall(r'\w+', w['text'].casefold()) for w in words]
    heard = []
    for i, word in enumerate(words):
        heard.extend(spoken[i])
        if (4 <= len(heard) < len(source) and heard == source[-len(heard):]
                and abs(word['end'] - boundary) <= .15 and word['end'] - cue['start'] >= 1):
            break
    else:
        return None
    # A repeated phrase could align in more than one place.
    def places(tokens):
        return sum(tokens[j:j+len(heard)] == heard for j in range(len(tokens)-len(heard)+1))
    if places(source) != 1 or places([t for part in spoken for t in part]) != 1:
        return None
    # A separate punctuation token still belongs to the earlier clause.
    cut = next((j for j in range(i+1, len(words)) if spoken[j]), None)
    if cut is None:
        return None
    onset = words[cut]['start']
    if (not max(boundary, take['end'], render_start) <= onset < render_end or cue['end'] - onset < .65
            or any(a < onset and b > cue['start'] for a,b in cue.get('overlap_intervals', ()))
            or any(c is not cue and c['start'] < cue['end'] - .05 and c['end'] > cue['start'] + .05 for c in cues)
            # A committed take can play over the new words even if its source does not.
            or any(t is not take and t.get('start', t.get('source_start')) < cue['end']
                   and t.get('end', t.get('source_end')) > onset for t in committed)):
        return None
    return cut


def _unmarked_break(cue, words, compare, turns, pitch):
    """Look for an independent speaker change where ASR missed punctuation.

    Do not split on an embedding change alone. Narrow the search to a reply
    with a grammatical change of person, or an independently timed new turn.
    Confirm again on interior audio to reject transient noises near the gap.
    """
    import math
    if not turns or len(words)<5:
        return
    tokens=[re.sub('[^а-яё]', '', w['text'].lower()) for w in words]
    cuts=[]
    # A single word from another person can be absorbed into the reply.
    # Require enough clean source for both references, a large register
    # separation and a very low timbre match on two different cuts.
    a,b=words[0]['end'],words[1]['start']
    if (pitch and not cue.get('speaker') and b-a>=.22 and .6<=a-cue['start']<=1.3
            and cue['end']-b>=1.5):
        holders=[t for t in turns if t['start']<=cue['start'] and t['end']>=b+1.]
        if len(holders)==1 and b-max(holders[0]['start'],cue['start']-.32)>=1.06:
            start=max(holders[0]['start'],cue['start']-.32)
            end=min(b+3,cue['end'])
            first,second=pitch(start,a),pitch(b,end)
            if (first and second and min(first,second)>=75 and max(first,second)<=420
                    and abs(12*math.log2(first/second))>=6):
                scores=[compare(start,a,b,end),compare(cue['start'],a,b+.08,end-.12)]
                if all(v is not None and math.isfinite(v) and -.999<=v<.16 for v in scores):
                    cuts.append(1)
    for j in range(2,len(words)-1):
        a,b=words[j-1]['end'],words[j]['start']
        if b-a<.10 or min(a-cue['start'],cue['end']-b)<1.2:
            continue
        onset=any(t.get('speaker') and a-.04<=t['start']<=b+.06 and t['end']>=b+.9 for t in turns)
        # Russian second-person imperative followed by a negative first-person
        # plural response. Neither cue is translated or rewritten here.
        command=any(len(t)>=4 and re.search(r'(?:й|и|йте|ите|ьтесь)$',t)
                    for t in tokens[max(0,j-6):j-1])
        response=(tokens[j]=='не' and len(tokens[j+1])>=4
                  and re.search(r'(?:ем|ём|им)(?:ся)?$',tokens[j+1]))
        if not (onset or (command and response)):
            continue
        left,right=max(a-3,cue['start']),min(b+3,cue['end'])
        threshold=.27 if onset else .36
        score=compare(left,a,b,right)
        if score is None or not math.isfinite(score) or not -.999<=score<threshold:
            continue
        interior=compare(left+.15,a-.12,b+.12,right-.15)
        if interior is not None and math.isfinite(interior) and -.999<=interior<threshold:
            cuts.append(j)
    if len(cuts)==1:
        return cuts[0]


def _speaker_break(cue, words, compare, turns, pitch):
    """A brief second voice at a timed word break can be a handoff, even
    when diarization assigns the same dominant label to the entire line.
    Compare independent clean spans and leave uncertain cases intact.
    """
    import math
    spans = cue.get('overlap_intervals') or ()
    if (not compare or len(words) < 4
            or cue.get('split_parent')
            or any(cue.get(k) for k in ('unclear', 'singing', 'nonverbal', 'overlapped', 'turn_overlap'))
            or any((w.get('probability') or 0) < .7 for w in words)):
        return
    # Grouping wraps even one untouched ASR utterance. Keep its word
    # timings eligible, but never reopen an assembled or retimed unit.
    ids = cue.get('source_cue_ids')
    unit = cue.get('dialogue_unit') or {}
    if ids or unit:
        if (not ids or len(ids) != 1 or unit.get('basis') != 'transcript-utterance'
                or unit.get('member_cue_ids') != ids or unit.get('caption') or unit.get('dash_part')
                or cue.get('source_intervals') != [[cue['start'], cue['end']]]
                or any(w.get('source_cue_id') != ids[0] for w in words)):
            return
    if not spans:
        return _unmarked_break(cue,words,compare,turns,pitch)
    if len(spans)!=1 or not cue.get('speaker'):
        return
    a, b = spans[0]
    if not .10 <= b-a <= .55 or min(a-cue['start'], cue['end']-b) < 1.05:
        return
    cuts = [j for j in range(2, len(words)-1)
            if a-.04 <= words[j-1]['end'] < words[j]['start'] <= b+.04
            and words[j]['start']-words[j-1]['end'] >= .08]
    if len(cuts) == 1:
        similarity = compare(max(a-3, cue['start']), a, b, min(b+3, cue['end']))
        if similarity is not None and math.isfinite(similarity) and -.999 <= similarity < .42:
            return cuts[0]


def split_exchanges(cues, issues, committed=(), render_start=None, *, window=None, prepared=(), revision=None, compare=None, turns=(), pitch=None):
    """Split a window continuation between words.

    Leave protected audio, recognition issues and ambiguous matches alone.
    All words retain their measured times.
    The optional window contains the analysis start, render end and analysis end.
    """
    from .language import iso
    blocked = {i.get('cue') for i in issues if i.get('kind') != 'speaker_unresolved'}
    children = {}
    result = []
    for cue in cues:
        # Only the YouTube cue-start path supplies a window. Exact-prefix
        # recovery without a measured cut applies only to Russian.
        russian = cue.get('language') in ('ru', 'rus')
        language = iso(cue.get('language'))
        if not russian and (not window or not re.fullmatch('[a-z]{2,3}', language)
                            or language in ('en', 'und', 'zxx', 'mul')):
            result.append(cue)
            continue
        cut = None
        words = cue.get('words') or []
        prior = [t for t in committed if t.get('source_start', t.get('start')) < cue['end']
                 and t.get('source_end', t.get('end')) > cue['start']]
        window_cut = recovered = None
        if window:
            if not prior:
                prior = [t for t in prepared if t['source_start'] < cue['end'] and t['source_end'] > cue['start']]
                if any(iso(t['language']) != language for t in prior):
                    result.append(cue)
                    continue
            window_cut = (_measured_break(cue, prior, render_start) if prior
                          else _window_break(cue, render_start, window))
            if prior and window_cut is None:
                window_cut = recovered = _suffix_continuation(cue, prior, render_start, window, cues, committed)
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
            cut = recovered or _continuation(cue, prior, render_start, window_cut)
            if not russian and cut != window_cut:
                cut = None
        elif window_cut:
            cut = window_cut
        handoff = None
        if (window and not prior and not window_cut and cue['id'] not in blocked
                and render_start <= cue['start'] and cue['end'] <= window[1]):
            handoff = _speaker_break(cue, words, compare, turns, pitch)
            cut = handoff
        # Some recognizers include leading spaces in their word tokens,
        # others use separate words or a script without spaces. Accept only
        # the reconstruction that reproduces the actual cue text.
        spaced = (window_cut or handoff) and ''.join(w['text'] for w in words).strip() != cue['text'].strip()
        def text_of(part):
            if spaced:
                return ' '.join(w['text'].strip() for w in part)
            return ''.join(w['text'] for w in part).strip()
        reproduced = text_of(words) == cue['text'].strip()
        if recovered and not reproduced:
            # A hyphenated word can be timed as two tokens. The words must
            # still agree, and the new speech must match the text exactly.
            reproduced = (re.findall(r'\w+', text_of(words)) == re.findall(r'\w+', cue['text'])
                          and cue['text'].strip().endswith(text_of(words[recovered:])))
        if (type(cut) is not int or not 0 < cut < len(words) or cue['id'] in blocked
                or cue.get('basis') != 'audio'
                or cue.get('caption_index') is not None or any(cue.get(k) for k in
                    ('caption', 'unclear', 'overlapped', 'turn_overlap', 'nonverbal', 'singing'))
                or not handoff and any(a < words[cut]['start'] and b > words[cut-1]['end']
                       for a, b in cue.get('overlap_intervals', ()))
                or any(w['start'] >= w['end'] for w in words)
                or any(a['end'] > b['start'] for a, b in zip(words, words[1:]))
                or abs(words[0]['start'] - cue['start']) > .01 or abs(words[-1]['end'] - cue['end']) > .01
                or min(words[cut-1]['end'] - cue['start'], cue['end'] - words[cut]['start']) < .35
                or not reproduced):
            result.append(cue)
            continue
        for part in (words[:cut], words[cut:]):
            a, b = part[0]['start'], part[-1]['end']
            text = text_of(part)
            key = hashlib.sha256(('%0.3f:%0.3f:%s' % (a, b, text)).encode()).hexdigest()[:24]
            reason = ('speaker_change' if handoff else 'prepared_prefix' if prior and prior[0].get('prepared') else
                      'committed_prefix' if prior else 'window_clause')
            row = dict(cue, id=key, words=part, text=text, start=a, end=b, speech_start=a, speech_end=b,
                       cue_seconds=b-a, split_parent=cue['id'], speaker=cue.get('speaker') if prior or window_cut else None,
                       split_reason=reason, f0_median_hz=None)
            if handoff:
                row.update(separate_reply=True)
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
        issues[:] = [dict(item, cue=child, split_parent=item['cue']) if child else item
                     for item in issues for child in children.get(item.get('cue'), [None])]
    return result
