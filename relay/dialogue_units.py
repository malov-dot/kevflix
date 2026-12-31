"""Pure dialogue grouping and timing policy; no model calls or media mutation.

Caption wording is admitted only for a complete, single-speaker unit supported by
the existing alignment. Speaker labels and source words remain explicit so the
admission gate can verify the decision independently.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re

from .dialogue import caption_text
from .russian import stop_join

POLICY_VERSION = 'dialogue-unit-v1'
VOICE_POLICY_VERSION = 'bank-first-line-fallback-v1'
SLACK_VERSION = 'silence-slack-v1'
BANK_REFERENCE_MIN_SECONDS = 3.0


def non_english_source(language):
    """Only apply dub timing to identified non-English speech."""
    code = str(language or '').strip().lower().replace('_', '-').split('-')[0]
    return bool(re.fullmatch('[a-z]{2,3}', code)) and code not in ('en', 'eng', 'und', 'mul', 'zxx')


def add_dialogue_context(rows, cues):
    """Give short, ambiguous replies one neighbour on either side.

    Russian already has its own longer context. Never mix languages or
    join the words of different speakers into the text to be spoken.
    """
    by_id = {c['id']: c for c in cues}
    rows = sorted((r for r in rows if r['id'] in by_id), key=lambda r:by_id[r['id']]['start'])
    for i, row in enumerate(rows):
        language = row['language']
        if not non_english_source(language) or language in ('ru', 'rus'):
            continue
        short = len(row['text']) <= 72 and len(row['text'].split()) <= 9
        cue = by_id[row['id']]
        for j, name in ((i-1, 'before'), (i+1, 'after')):
            if not 0 <= j < len(rows) or rows[j]['language'] != language:
                continue
            other = by_id[rows[j]['id']]
            gap = max(cue['start'], other['start']) - min(cue['end'], other['end'])
            continued = (name=='after' and not _sentence_final(row['text']))
            if (short or continued) and -.1 <= gap <= (4. if continued else 2.5) and 0 < len(rows[j]['text']) <= 120:
                row[name] = rows[j]['text']



def separate_turns(segments, turns, origin):
    """Separate sequential speakers before recognition segments become voice references.

    Only cut between complete timed words. A short diarizer blip, overlap,
    non-speech marker or ambiguous boundary leaves the recognition intact.
    """
    def divide(row):
        words = row.get('words') or []
        if (len(words)<4 or row.get('singing') or row.get('nonverbal')
                or row.get('unclear') or (row.get('no_speech_probability') or 0) > .5
                or any(w.get('start') is None or w.get('end') is None
                       or w['end']<=w['start'] for w in words)
                or any(a['end']>b['start'] for a,b in zip(words,words[1:]))):
            return [row]
        text = row['text'].strip()
        joiner = '' if ''.join(w['text'] for w in words).strip()==text else ' '
        def spoken(part):
            return joiner.join(w['text'] for w in part).strip()
        if spoken(words)!=text:
            return [row]
        lo,hi = origin+words[0]['start'], origin+words[-1]['end']
        regions = sorted((max(lo,t['start']),min(hi,t['end']),t.get('speaker'))
                         for t in turns if t['end']>lo and t['start']<hi and t.get('speaker'))
        joined = []
        for a,b,label in regions:
            if joined and joined[-1][2]==label and a <= joined[-1][1]+.12:
                joined[-1] = (joined[-1][0],max(b,joined[-1][1]),label)
            else:
                joined.append((a,b,label))
        regions = joined
        if len(regions)<2 or any(a[1]>b[0] for a,b in zip(regions,regions[1:])):
            return [row]
        cuts = [0]
        for (a,b,label),(c,d,other) in zip(regions,regions[1:]):
            if label==other:
                continue
            if min(b-a,d-c)<.75 or c-b>.8:
                return [row]
            edge = (b+c)/2-origin
            j = min(range(1,len(words)),key=lambda i:abs((words[i-1]['end']+words[i]['start'])/2-edge))
            if (words[j-1]['end']>edge+.26 or words[j]['start']<edge-.26
                    or (words[j-1]['start']+words[j-1]['end'])/2>edge
                    or (words[j]['start']+words[j]['end'])/2<edge
                    or words[j-1]['end']<edge-.65 or words[j]['start']>edge+.65
                    or min(words[j-1].get('probability') or 0,words[j].get('probability') or 0) < .60):
                return [row]
            cuts.append(j)
        if len(cuts)==1:
            return [row]
        parts = []
        for i,j in zip(cuts,cuts[1:]+[len(words)]):
            part = words[i:j]
            if (len(part)<2 or part[-1]['end']-part[0]['start']<1.0
                    or not spoken(part) or not any(ch.isalpha() for ch in spoken(part))):
                return [row]
            parts.append(dict(row,start=part[0]['start'],end=part[-1]['end'],
                              text=spoken(part),words=part,turn_boundary=True))
        return parts
    return [part for row in segments for part in divide(row)]


def _onset_inside_turn(c, cues, turns, sharp_onset):
    """Onset of a Russian line that starts well inside one long turn, or None.

    The turn boundary says nothing about this onset, so it must come from the
    signal itself. No other voice may touch the line or the quiet before it.
    """
    t = c['start']
    holders = [r for r in turns if t-r['start'] > .4 and r['end'] >= t+.35]
    if (len(holders) != 1 or not holders[0].get('speaker') or c.get('language') not in ('ru', 'rus')
            or (c.get('probability') or 0) < .6 or c.get('overlap_relaxed')):
        return None
    turn = holders[0]
    label = c.get('speaker')
    if isinstance(label, str) and _DIARIZER_LABEL.fullmatch(label) and label != turn['speaker']:
        return None
    onset = sharp_onset(t)
    if onset is None or not 0 < t-onset <= .251:
        return None
    a, b = onset-.30, c['end']
    if any(r is not turn and r['end'] > a and r['start'] < (t+.15 if r.get('speaker') == turn['speaker'] else b)
           for r in turns):
        return None
    for row in cues:
        if any(x < b and y > a for x,y in row.get('overlap_intervals') or ()):
            return None
        if row is not c and (row['end'] > a and row['start'] < b
                             or any(w['end'] > a and w['start'] < b for w in row.get('words') or ())):
            return None
    return onset


def _whole_line(c):
    """True for a complete line of a known speaker that was not split, captioned or moved before.

    Its own words must fill it: none before its start, the last one at its end.
    """
    return bool(c.get('speaker') and c.get('original_word_onset') is None
                and not c.get('turn_boundary') and not c.get('caption_fallback')
                and min(w['start'] for w in c['words']) >= c['start']-.02
                and abs(max(w['end'] for w in c['words'])-c['end']) <= .02)


def recover_early_onsets(cues, turns, start, end, voiced, sharp_onset=None, claimed=()):
    """Recover an isolated first syllable when the word tracker starts late.

    Use continuous vocal activity through the word onset, within one
    diarized turn. Leave the word transcript and its timestamps untouched.
    Stay away from window joins, caption targets and other actors.
    Inside a long turn only the optional sharp_onset(word_start) can move a line.
    That check alone may also move a whole line ending in the last half second
    of the window, unless a committed take (claimed) of another line touches it.
    """
    def move(c, onset):
        c.update(original_word_onset=c['start'], start=onset, speech_start=onset,
                 speech_end=c.get('speech_end',c['end']), cue_seconds=c['end']-onset)
    for c in cues:
        t = c['start']
        if (not non_english_source(c.get('language')) or not start+1 < t < c['end'] < end
                or c.get('basis') != 'audio' or c.get('caption_index') is not None
                or c['end']-t < .75 or not c.get('words')
                or abs(c['words'][0]['start']-t) > .02
                or any(c.get(k) for k in ('unclear','overlapped','turn_overlap','overlap_intervals',
                                           'singing','nonverbal','caption','split_parent'))):
            continue
        late = c['end'] >= end-.5
        if late and not _whole_line(c):
            continue
        if any(t-r['start'] > .4 and r['end'] >= t+.35 for r in turns):
            onset = _onset_inside_turn(c, cues, turns, sharp_onset) if sharp_onset is not None else None
            if onset is not None and not (late and any(
                    x.get('id') != c.get('id') and x['source_end'] > onset-.30 and x['source_start'] < c['end']
                    for x in claimed)):
                move(c, onset)
            continue
        # The turn boundary rules below stay clear of the window end.
        if late:
            continue
        holders = [r for r in turns if .15 <= t-r['start'] <= .4 and r['end'] >= t+.35]
        # A small ASR onset delay can leave a one-word reply just below the
        # reference minimum. Recover it only when the entire resulting line
        # is isolated and the detected speech itself supplies the missing time.
        short = not holders
        if short:
            if (c.get('language') not in ('ru', 'rus') or len(c['words']) != 1
                    or (c.get('probability') or 0) < .6 or c['end']-t >= 1
                    or (c.get('speech_start') or t) > t or (c.get('speech_end') or c['end']) < c['end']
                    or c.get('overlap_relaxed')):
                continue
            holders = [r for r in turns if .1 <= t-r['start'] < .15 and r['end'] >= t+.35
                       and c['end']-r['start'] >= 1]
        if len(holders)!=1:
            continue
        turn=holders[0]
        a=turn['start']
        guard_end = c['end']+.12 if short else t+.15
        if (not turn.get('speaker') or any(r is not turn and r['end']>a-.12 and r['start']<guard_end for r in turns)
                or any(r is not c and r['end']>a-.12 and r['start']<guard_end for r in cues)):
            continue
        if short and (any(x < guard_end and y > a-.12 for row in cues for x,y in row.get('overlap_intervals') or ())
                      or any(w['start'] < guard_end and w['end'] > a-.12 for row in cues if row is not c
                             for w in row.get('words') or ())):
            continue
        # Do not erase a distinct short reply before the dubbed word.
        pieces=voiced(a,t+.14)
        if len(pieces)!=1 or pieces[0][0]>a+.06 or pieces[0][1]<t+.10:
            continue
        onset=max(a,pieces[0][0])
        if short and c['end']-onset < 1:
            continue
        move(c, onset)


def _span(item):
    a, b = float(item['start']), float(item['end'])
    if not math.isfinite(a) or not math.isfinite(b) or b <= a:
        raise ValueError('dialogue unit has invalid source geometry')
    return a, b


def _intersect(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def _union(spans):
    result = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def annotate_overlaps(cues, turns, *, span_seconds=.12, span_fraction=0.0):
    """Preserve recognition flags and add the existing raw-turn overlap rule."""
    result, issues = copy.deepcopy(list(cues)), []
    shared = []
    for index, left in enumerate(turns):
        a, b = _span(left)
        for right in turns[index + 1:]:
            c, d = _span(right)
            if left.get('speaker') != right.get('speaker') and _intersect(a, b, c, d) > 0:
                shared.append((max(a, c), min(b, d)))
    for cue in result:
        a, b = _span(cue)
        spans = [(max(a, c), min(b, d)) for c, d in shared if _intersect(a, b, c, d) > 0]
        cue['overlap_intervals'] = _union(spans)
        cue['overlap_seconds'] = sum(y - x for x, y in cue['overlap_intervals'])
        cue['cue_seconds'] = b - a
        if any(y - x > max(span_seconds, span_fraction * (b - a)) for x, y in spans):
            cue['overlapped'] = True
            cue['turn_overlap'] = True
            issues.append({'kind': 'overlapping_dialogue', 'cue': cue['id']})
    return result, issues


def _caption_key(cue):
    value = cue.get('caption')
    if not isinstance(value, dict):
        return None
    a, b = _span(value)
    return (a, b, str(value.get('text', '')), str(value.get('language', '')).lower())


def _raw_label(cue, turns):
    scores = {}
    for word in cue.get('words') or []:
        a, b = _span(word)
        for turn in turns:
            c, d = _span(turn)
            amount = _intersect(a, b, c, d)
            label = turn.get('speaker')
            if amount and isinstance(label, str) and label:
                scores[label] = scores.get(label, 0.0) + amount
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    if not ranked or (len(ranked) > 1 and abs(ranked[0][1] - ranked[1][1]) <= 1e-9):
        return None
    return ranked[0][0]


_SENTENCE_FINAL = re.compile(r'[.!?…][\"”’\x27]*$')
_SENTENCE_FINAL_INSIDE = re.compile(r'[.!?…][\"”’\x27]*\s+\S')


def _sentence_final(text):
    """True when the text ends a sentence (terminal punctuation, optionally followed by closing quotes)."""
    return bool(_SENTENCE_FINAL.search(str(text).strip()))


def _completes_sentence(text):
    """True when this fragment is the tail of ONE sentence: it ends with terminal punctuation, carries none before its
    last word, does not open a new question/exclamation (inverted mark) and does not start with a capital letter."""
    value = str(text).strip()
    if not value or not _sentence_final(value) or _SENTENCE_FINAL_INSIDE.search(value):
        return False
    if value[0] in '¿¡':
        return False
    first = next((ch for ch in value if ch.isalpha()), '')
    return not first.isupper()


_DIARIZER_LABEL = re.compile(r'SPEAKER_\d+|DIART_D\d+')       # DIART_Dnnn: film-global label from relay/diart_turns.py


def _same_raw_speaker(left, right, turns):
    """The raw diarization labels of both cues are equal and not None (refined labels are ignored)."""
    label = _raw_label(left, turns)
    return label is not None and label == _raw_label(right, turns)


def _bare_diarizer_label(cue, turns):
    """The cue's refined label is just its own raw diarizer label (SPEAKER_nn): the refinement found no embedding
    identity (KNOWN::x, UTTERANCE_nn) for this fragment, so it contradicts nothing about the neighbouring cue."""
    label = cue.get('speaker')
    return isinstance(label, str) and bool(_DIARIZER_LABEL.fullmatch(label)) and label == _raw_label(cue, turns)


def _dominant_refined_label(members):
    """Label of a bridged unit: among the labels that carry embedding evidence (not a bare SPEAKER_nn) the one with the
    most member speech, else the bare label with the most speech; earliest wins a tie. None when no member has one."""
    weight = {}
    for cue in members:
        label = cue.get('speaker')
        if label is not None:
            a, b = _span(cue)
            weight[label] = weight.get(label, 0.0) + (b - a)
    pool = {k: v for k, v in weight.items() if not _DIARIZER_LABEL.fullmatch(str(k))} or weight
    best = None
    for label, seconds in pool.items():
        if best is None or seconds > pool[best]:
            best = label
    return best


def _safe(members, turns, merged_labels, origin, end, render_start, render_end, caption=None, raw_only=False, one_voice=False):
    # one_voice: every join of the unit was proven by an open sentence at one pitch (continues_sentence); the detector's labels,
    # which cut that sentence, are then no veto. Overlap and window conditions stay.
    raw_only = raw_only or one_voice
    labels = {c.get('speaker') for c in members}
    # raw_only (stub joins): the diarizer's raw turn labels alone must show ONE speaker across the whole span; the
    # refined/merged-label evidence is skipped because a sub-second fragment has no usable embedding of its own.
    if not raw_only and (len(labels) != 1 or None in labels or next(iter(labels)) in merged_labels):
        return None
    if any(c.get('overlapped') or c.get('turn_overlap') or c.get('singing') for c in members):
        return None
    a, b = min(_span(c)[0] for c in members), max(_span(c)[1] for c in members)
    if not origin <= a < b <= end - .5 or a < render_start:
        return None
    if any(float(c['start']) >= render_end for c in members):
        return None
    if caption is not None and not origin <= _span(caption)[0] < _span(caption)[1] <= end - .5:
        return None
    raw = {_raw_label(c, turns) for c in members}
    if one_voice:
        known = [(_span(c)[1] - _span(c)[0], str(_raw_label(c, turns))) for c in members if _raw_label(c, turns) is not None]
        return max(known)[1] if known else None
    if None in raw or len(raw) != 1:
        return None
    raw_label = next(iter(raw))
    # Refined labels may be KNOWN:: identities; compare raw labels with raw labels.
    if any(t.get('speaker') != raw_label and _intersect(a, b, *_span(t)) > .12 for t in turns):
        return None
    return raw_label


def _unit(members, basis, raw_label, *, caption=None, text=None, dash_part=None, evidence=None, speaker=None):
    ids = [c['id'] for c in members]
    ident = hashlib.sha256(json.dumps([POLICY_VERSION, ids], separators=(',', ':')).encode()).hexdigest()[:24]
    words = [{**copy.deepcopy(w), 'source_cue_id': c['id']} for c in members for w in c.get('words', [])]
    words.sort(key=lambda w: (float(w['start']), float(w['end'])))
    a, b = min(_span(c)[0] for c in members), max(_span(c)[1] for c in members)
    gaps = [max(0.0, float(right['start']) - float(left['end'])) for left, right in zip(members, members[1:])]
    result = copy.deepcopy(members[0])
    for key in ('caption_fallback', 'english', 'translation', 'line_reference', 'voice_source'):
        result.pop(key, None)
    if speaker is not None:
        result['speaker'] = speaker
    elif result.get('speaker') is None:
        result['speaker'] = next((c['speaker'] for c in members if c.get('speaker') is not None), None)
    result.update(id=ident, start=a, end=b, speech_start=a, speech_end=b, words=words,
                  text=' '.join(c['text'].strip() for c in members).strip(),
                  source_cue_ids=ids, source_intervals=[list(_span(c)) for c in members],
                  unclear=any(c.get('unclear') for c in members), overlapped=False,
                  turn_overlap=False, overlap_intervals=[], overlap_seconds=0.0, cue_seconds=b - a)
    if words:
        result['probability'] = sum(float(w.get('probability', 0.0)) for w in words) / len(words)
    cap = None
    if caption is not None:
        result['caption'] = copy.deepcopy(caption)
        result['caption_fallback'] = text
        cap = {'start': float(caption['start']), 'end': float(caption['end']),
               'text_sha256': hashlib.sha256(str(caption['text']).encode('utf-8')).hexdigest()}
    result['dialogue_unit'] = {
        'version': POLICY_VERSION, 'basis': basis, 'caption': cap, 'dash_part': dash_part,
        'local_speaker': result.get('speaker'), 'member_cue_ids': ids,
        'max_internal_gap_seconds': max(gaps, default=0.0),
        'evidence': {'member_spans': [list(_span(c)) for c in members], 'raw_speaker': raw_label,
                     **(evidence or {})}}
    return result


VOICE_CHANGE_SEMITONES = 4.5
SAME_VOICE_SEMITONES = 3.0
SENTENCE_BREATH_SECONDS = .8     # a breath inside one sentence
STUB_SECONDS = .25


def _opens_lowercase(text):
    letter = re.search(r'[^\W\d_]', text or '')
    return bool(letter) and letter.group().islower()


def continues_sentence(previous, following):
    """True when `following` is the rest of a sentence `previous` left open, at the same voice pitch: the speaker detector cut one
    person's sentence in two ("ты бы пошла прогулялась бы | воздухом подышала"), and half a sentence cannot be translated."""
    f1, f2 = previous.get('f0_median_hz'), following.get('f0_median_hz')
    if not f1 or not f2 or f1 <= 0 or f2 <= 0 or _sentence_final(previous['text']) or not _opens_lowercase(following['text']):
        return False
    return (float(following['start']) - float(previous['end']) <= SENTENCE_BREATH_SECONDS
            and abs(12 * math.log2(float(f1) / float(f2))) <= SAME_VOICE_SEMITONES)


def absorb_stubs(cues, issues):
    """(cues, issues) with a lone tiny word ("Ну", 40 ms, cut off by a speaker turn that ended a little late) given back to the
    sentence it opens. Alone it is no line: it stayed in the old language and stood as a wall in the middle of a quick exchange."""
    result, gone = [], set()
    for cue in cues:
        stub = result[-1] if result else None
        if (stub is not None and float(stub['end']) - float(stub['start']) <= STUB_SECONDS and len(stub.get('words') or []) == 1
                and not _sentence_final(stub['text']) and _opens_lowercase(cue['text'])
                and 0 <= float(cue['start']) - float(stub['end']) <= SENTENCE_BREATH_SECONDS
                and _caption_key(stub) is None and _caption_key(cue) is None
                and not any(c.get('nonverbal') or c.get('singing') or c.get('overlapped') for c in (stub, cue))):
            joined = {**cue, 'start': stub['start'], 'text': stub['text'].strip() + ' ' + cue['text'].strip(),
                      'words': copy.deepcopy(list(stub['words'])) + list(cue.get('words') or [])}
            for key in ('speech_start',):
                if key in stub and key in cue:
                    joined[key] = min(stub[key], cue[key])
            for key in ('source_intervals', 'source_cue_ids'):
                if stub.get(key) and cue.get(key):
                    joined[key] = list(stub[key]) + [x for x in cue[key] if x not in stub[key]]
            result[-1] = joined
            gone.add(stub['id'])
            continue
        result.append(cue)
    return result, [i for i in issues if i.get('cue') not in gone]


def _pitch_apart(previous, following):
    """Semitones between the two voices, None when one is unknown."""
    f1, f2 = previous.get('f0_median_hz'), following.get('f0_median_hz')
    return abs(12 * math.log2(float(f1) / float(f2))) if f1 and f2 and f1 > 0 and f2 > 0 else None


def another_voice(previous, following):
    """True when a finished sentence is followed by one at a clearly different voice pitch: a greeting and its answer that the
    speaker detector gave one label ("Привет, Коль!" - "Привет, Надюшенька!") are two lines, each cloned from its own voice."""
    f1, f2 = previous.get('f0_median_hz'), following.get('f0_median_hz')
    if not f1 or not f2 or f1 <= 0 or f2 <= 0 or not _sentence_final(previous['text']):
        return False
    if min(_span(previous)[1] - _span(previous)[0], _span(following)[1] - _span(following)[0]) < .4:
        return False
    return abs(12 * math.log2(float(f1) / float(f2))) > VOICE_CHANGE_SEMITONES


def _isolated_reply(previous, following, turns):
    """A short answer can have its own onset even if both turns share a label.

    Require a pause in both the words and the raw speech. A gap in word
    alignment alone is common inside a sentence. This is timing evidence,
    not a claim that the speaker has been identified.
    """
    a, b = _span(previous)
    c, d = _span(following)
    # Two very short speakers may share the same raw label. Require
    # independent evidence in the words, detected silence and voice pitch.
    contrast = ((_pitch_apart(previous, following) or 0) >= 6
                and min(b-a,d-c) >= .5 and max(b-a,d-c) <= 1.25)
    if (c - b <= SENTENCE_BREATH_SECONDS + 1e-9 or (b - a < 1.0 and not contrast) or not .4 <= d - c <= 1.25
            or not non_english_source(previous.get('language'))
            or not non_english_source(following.get('language'))
            or not previous.get('words') or not following.get('words')
            or any(cue.get('caption_index') is not None or cue.get('caption_fallback')
                   or cue.get('nonverbal') or cue.get('overlap_intervals') or cue.get('split_parent')
                   for cue in (previous, following))):
        return False
    left = max(float(w['end']) for w in previous['words'])
    right = min(float(w['start']) for w in following['words'])
    if right - left <= SENTENCE_BREATH_SECONDS + 1e-9:
        return False
    # An open phrase may end with a number or a capitalized name.
    # Without pitch evidence, keep a lowercase continuation together.
    pitch = _pitch_apart(previous, following)
    lowercase = _opens_lowercase(following['text'])
    if pitch is None and lowercase:
        return False
    if pitch is not None and pitch <= SAME_VOICE_SEMITONES and (lowercase or not _sentence_final(previous['text'])):
        return False
    regions = sorted((x, y) for x, y in map(_span, turns) if y > a and x < d)
    if len(regions) != 2:
        return False
    (_, stop), (onset, end) = regions
    if (contrast and onset-stop >= .60 and abs(stop-left) <= .4 and abs(onset-right) <= .4
            and _intersect(a,b,regions[0][0],stop) >= .5*(b-a)
            and _intersect(c,d,onset,end) >= .5*(d-c)):
        return True
    return (onset - stop >= .5 and abs(stop - left) <= .25 and abs(onset - right) <= .25
            and abs(end - d) <= .25 and _intersect(c, d, onset, end) >= .5 * (d - c))


def _possessive_tail(left, right, turns, evidence, segments, origin):
    """Check a whispered Russian predicate ending misheard as a single sneeze."""
    from .nonverbal import _events_dict, SING_LABELS
    if (right.get('nonverbal') != 'nonspeech_burst:sneeze' or not right.get('unclear')
            or left.get('unclear') or left.get('nonverbal')
            or not .2 <= right['end']-right['start'] <= .75
            or not 0 <= right['start']-left['end'] <= .75
            or len(right.get('words') or ()) != 1 or len(left.get('words') or ()) < 2
            or not _same_raw_speaker(left, right, turns)):
        return False
    if (not left.get('speaker') or right.get('speaker') not in (None, left['speaker'])
            or not left.get('text', '').strip() or not right.get('text', '').strip()):
        return False
    raw = _raw_label(left, turns)
    if any(t.get('speaker') != raw and t['start'] < right['end'] and t['end'] > left['start'] for t in turns):
        return False
    if not any(t.get('speaker') == raw and _intersect(*_span(right), *_span(t)) >= .75*(right['end']-right['start'])
               for t in turns):
        return False
    for cue in (left, right):
        if (cue.get('language') not in ('ru', 'rus') or cue.get('basis') != 'audio'
                or cue.get('caption_index') is not None or cue.get('caption') or cue.get('caption_fallback')
                or cue.get('singing') or cue.get('overlap_intervals') or cue.get('overlapped')
                or cue.get('turn_overlap') or cue.get('split_parent')):
            return False
        events, _ = _events_dict((evidence.get(cue['id']) or {}).get('events'))
        if (not events or not all(math.isfinite(n) for n in events.values()) or events.get('Music', 0) >= .1
                or any(events.get(label, 0) >= .02 for label in SING_LABELS)):
            return False
        if cue is left and events.get('Speech', 0) < .6:
            return False
        if cue is right and not (events.get('Speech', 0) >= .05 and 0 < events.get('Sneeze', 0) < .35):
            return False
    # Grammatical agreement makes this more than a plausible word in isolation.
    forms = {'будут': 'мои твои наши ваши', 'были': 'мои твои наши ваши',
             'был': 'мой твой наш ваш', 'была': 'моя твоя наша ваша', 'было': 'моё мое твоё твое наше ваше',
             'будет': 'мой твой наш ваш моя твоя наша ваша моё мое твоё твое наше ваше'}
    verb, word = left['text'].split()[-1].lower(), right['text'].strip().rstrip('.!?')
    if word not in forms.get(verb, '').split():
        return False
    # Same ASR segment, adjacent words, matching measured times, no guessed gap.
    for segment in segments:
        words = segment.get('words') or ()
        for a,b in zip(words, words[1:]):
            if not all(isinstance(w.get(k), (int, float)) for w,k in ((a,'end'), (b,'start'), (b,'end'))):
                continue
            if (str(a.get('text')).strip().lower() == verb and str(b.get('text')).strip() == right['text'].strip()
                    and min(a.get('probability') or 0, b.get('probability') or 0) >= .85
                    and abs(origin+a['end']-left['end']) <= .01
                    and abs(origin+b['start']-right['start']) <= .01
                    and abs(origin+b['end']-right['end']) <= .01):
                return True
    return False


def group_spoken_dialogue(cues, captions, turns, *, evidence, segments, **options):
    """Only restore an ending inside a complete same-voice unit. Keep raw evidence intact."""
    if not evidence:
        return group_units(cues, captions, turns, **options)
    for left, right in zip(cues, cues[1:]):
        if not _possessive_tail(left, right, turns, evidence, segments, options['origin']):
            continue
        if any(i.get('cue') in (left['id'], right['id']) for i in options.get('issues', ())):
            continue
        if left.get('speaker') in options.get('merged_labels', ()):
            continue
        trial = [dict(c) for c in cues]
        tail = next(c for c in trial if c['id'] == right['id'])
        tail.pop('nonverbal')
        tail.pop('unclear')
        units, issues = group_units(trial, captions, turns, **options)
        for unit in units:
            if (unit.get('source_cue_ids') == [left['id'], right['id']]
                    and not unit.get('unclear') and not unit.get('singing')):
                unit['recovered_ending'] = {'cue': right['id'], 'initial_label': right['nonverbal']}
                return units, issues
        break
    return group_units(cues, captions, turns, **options)


def group_units(cues, captions, turns, *, origin, end, render_start, render_end, issues=(), merged_labels=(),
                caption_edge_pause=.25, fragment_seconds=0.0, fragment_gap=1.0, fragment_unit_seconds=6.0):
    """Return replacement cues and remapped issues before ownership is assigned.

All source cues for a caption must be visible and consecutive. Dash assignments
also require pre-existing per-cue wording evidence and raw speaker transitions.
Unresolved dash parts remain original through an existing cue fallback reason.

fragment_seconds > 0 (owner decision 2026-10-19): a transcript fragment shorter than this is a stub ("Доча!", "Вот!") that
cannot be cloned or read back reliably on its own. It joins its same-speaker neighbour across a pause of up to
fragment_gap seconds, even after sentence punctuation, while the unit stays within fragment_unit_seconds. Every other
condition (one raw speaker, no unclear member, no caption, render window) is unchanged; 0 keeps the earlier rule.

Fragment repairs (hotfix 2026-10-20; stubs only, so they need fragment_seconds > 0). Both apply only while the earlier cue
is NOT sentence-final, i.e. when one sentence is demonstrably still open, and never across a raw speaker change:
  * refined-label flip: the refined labels of the two cues differ (e.g. KNOWN::x -> SPEAKER_00 for a 0.8 s tail, where the
    short fragment got no embedding identity and fell back to its bare raw label) but the RAW diarization labels of both
    cues are equal and not None, and at least one side is only its own bare SPEAKER_nn label. That is no speaker change;
    the whole span must still show one raw speaker (_safe raw_only). Two cues that BOTH carry an identity (KNOWN::a vs
    KNOWN::b, UTTERANCE_01 vs UTTERANCE_07, ...) keep the conflict. The unit takes the label that has embedding evidence
    and records every bridged label in evidence['refined_labels_bridged'].
  * completing tail: the later cue is the tail of ONE sentence (ends with terminal punctuation, none before its last
    word, no leading inverted mark or capital letter). It then joins across a silent hole up to fragment_unit_seconds
    (a Whisper word-time hole inside one segment: 'Como' ... 'la encuentra?') and the unit may reach 12 s, the same
    ceiling as an ordinary multi-cue unit. Cue data carries no Whisper segment id, so this text shape plus one raw
    speaker over the whole span stands in for 'same segment'. Joins across sentence-final punctuation keep the 6 s cap.
"""
    raw = sorted(copy.deepcopy(list(cues)), key=lambda c: (float(c['start']), float(c['end']), c['id']))
    by_caption = {}
    for index, cue in enumerate(raw):
        key = _caption_key(cue)
        if key is not None:
            by_caption.setdefault(key, []).append(index)
    replacements, consumed, mapping, extra = {}, set(), {}, []
    caption_keys = {_caption_key({'caption': c}) for c in captions}

    def commit(indices, unit):
        replacements[indices[0]] = unit
        consumed.update(indices[1:])
        for index in indices:
            mapping[raw[index]['id']] = unit['id']

    for key, indices in by_caption.items():
        if key not in caption_keys or key[3] not in ('en', 'eng'):
            continue
        if indices != list(range(indices[0], indices[-1] + 1)):
            if re.search(r'(?:^|\s)-\s+', key[2]):
                for index in indices:
                    extra.append({'kind': 'unclear_dialogue_without_aligned_caption', 'cue': raw[index]['id'],
                                  'reason': 'dash_caption_unresolved'})
            continue
        members = [raw[i] for i in indices]
        caption = members[0]['caption']
        text = caption_text(caption['text'])
        if not text:
            continue
        is_dash = bool(re.search(r'(?:^|\s)-\s+', str(caption['text'])))
        if not is_dash:
            label = _safe(members, turns, merged_labels, origin, end, render_start, render_end, caption)
            if label is not None:
                commit(indices, _unit(members, 'aligned-caption', label, caption=caption, text=text))
            continue
        parts = [caption_text(p) for p in re.split(r'(?:^|\s)-\s+', str(caption['text'])) if caption_text(p)]
        runs = []
        for i in indices:
            if runs and raw[runs[-1][-1]].get('speaker') == raw[i].get('speaker'):
                runs[-1].append(i)
            else:
                runs.append([i])
        planned = []
        if len(parts) == len(runs) and len(parts) > 1:
            for part_index, (part, run) in enumerate(zip(parts, runs)):
                chunk = [raw[i] for i in run]
                label = _safe(chunk, turns, merged_labels, origin, end, render_start, render_end, caption)
                known = [caption_text(c.get('caption_fallback', '')) for c in chunk if c.get('caption_fallback')]
                valid = label is not None and bool(known) and all(value == part for value in known)
                pause = None
                if part_index:
                    left = raw[runs[part_index - 1][-1]]
                    pause = float(chunk[0]['start']) - float(left['end'])
                    left_label = _raw_label(left, turns)
                    valid = valid and pause >= caption_edge_pause and left_label is not None and left_label != label
                    # Both raw turn endpoints must support the observed change in the gap.
                    valid = valid and any(t.get('speaker') == left_label and
                        float(left['end']) - .12 <= float(t['end']) <= float(chunk[0]['start']) + .12 for t in turns)
                    valid = valid and any(t.get('speaker') == label and
                        float(left['end']) - .12 <= float(t['start']) <= float(chunk[0]['start']) + .12 for t in turns)
                if not valid:
                    planned = []
                    break
                unit = _unit(chunk, 'caption-dash-part', label, caption=caption, text=part, dash_part=part_index,
                             evidence={'dash_boundary_pause_seconds': pause, 'dash_part_count': len(parts),
                                       'caption_part_verified': True})
                planned.append((run, unit))
        if planned and len(planned) == len(parts):
            for run, unit in planned:
                commit(run, unit)
        else:
            for member in members:
                extra.append({'kind': 'unclear_dialogue_without_aligned_caption', 'cue': member['id'],
                              'reason': 'dash_caption_unresolved'})

    # A caption relation that is unresolved must not be replaced by a partial
    # transcript unit that happens to reuse the full caption wording.
    index = 0
    while index < len(raw):
        if index in consumed or index in replacements or _caption_key(raw[index]) is not None:
            index += 1
            continue
        indices = [index]
        joined_stub = bridged = one_voice = False
        while indices[-1] + 1 < len(raw):
            previous, following = raw[indices[-1]], raw[indices[-1] + 1]
            if (previous.get('isolated_reply') or previous.get('separate_reply') or following.get('separate_reply')
                    or stop_join(previous, following) or another_voice(previous, following)):
                break
            stub = fragment_seconds > 0 and min(_span(previous)[1] - _span(previous)[0],
                                                _span(following)[1] - _span(following)[0]) < fragment_seconds
            unresolved = following.get('speaker') is None or previous.get('speaker') is None
            # A short complete reply can share its neighbor's raw speaker
            # label even though the voice analysis found multiple people.
            # Do not use the fragment exception to join across that stop.
            if (_sentence_final(previous['text']) and non_english_source(previous.get('language'))
                    and (previous.get('speaker') in merged_labels
                         or following.get('speaker') in merged_labels)):
                break
            open_head = stub and not _sentence_final(previous['text'])
            # A refined-label flip inside a sentence that is still open is no speaker change when the RAW diarization
            # labels of both cues are equal; _safe(raw_only) below still checks one raw speaker over the whole span.
            continued = continues_sentence(previous, following)
            # "Из-за женщины" - "Что, тонула?": the recognizer heard one sentence, but the labels AND the pitch say two people.
            two_voices = (not unresolved and following.get('speaker') != previous.get('speaker')
                          and (_pitch_apart(previous, following) or 0) > VOICE_CHANGE_SEMITONES)
            bridge = (open_head and not unresolved and not two_voices and following.get('speaker') != previous.get('speaker')
                      and _same_raw_speaker(previous, following, turns)
                      and (_bare_diarizer_label(previous, turns) or _bare_diarizer_label(following, turns)))
            conflict = (following.get('speaker') != previous.get('speaker') and not (stub and unresolved) and not bridge
                        and not continued)
            # The later cue completes the open sentence: it may follow a longer silent hole and the unit may use the
            # ordinary 12 s ceiling instead of the stub ceiling.
            completes = open_head and _completes_sentence(following['text'])
            gap_limit = (max(fragment_gap, fragment_unit_seconds) if completes else fragment_gap) if stub else SENTENCE_BREATH_SECONDS if continued else .6
            # A sentence tail can be a separate line even with the same
            # speaker and lower-case ASR. Joining over a multi-second pause puts
            # its English at the front, then removes the later voice in silence.
            # Keep the ordinary fragment allowance and tiny word repairs.
            if (completes and non_english_source(previous.get('language'))
                    and non_english_source(following.get('language'))
                    and float(previous['end']) - float(raw[index]['start']) >= .5
                    and float(following['end']) - float(following['start']) >= .5):
                gap_limit = min(gap_limit, max(fragment_gap, 1.4))
            span_limit = (12 if completes else fragment_unit_seconds) if stub else 12
            if (_caption_key(following) is not None or conflict
                    or following.get('unclear') or previous.get('unclear')
                    or (not stub and re.search(r'[.!?…][\"\u201d\u2019\x27]*$', previous['text'].strip()))
                    or float(following['start']) - float(previous['end']) > gap_limit
                    or float(following['end']) - float(raw[index]['start']) > span_limit):
                break
            candidate = [raw[i] for i in indices + [indices[-1] + 1]]
            if _safe(candidate, turns, merged_labels, origin, end, render_start, render_end, raw_only=stub) is None:
                if not continued or _safe(candidate, turns, merged_labels, origin, end, render_start, render_end, one_voice=True) is None:
                    break
                one_voice = True
            if stub and _isolated_reply(previous, following, turns):
                following['isolated_reply'] = True
                break
            indices.append(indices[-1] + 1)
            joined_stub = joined_stub or stub
            bridged = bridged or bridge
        members = [raw[i] for i in indices]
        label = _safe(members, turns, merged_labels, origin, end, render_start, render_end, raw_only=joined_stub, one_voice=one_voice)
        if (label is not None and not any(c.get('unclear') for c in members)
                and float(members[-1]['end']) - float(members[0]['start']) <= 12):
            if bridged or one_voice:
                refined = sorted({c['speaker'] for c in members if c.get('speaker') is not None})
                commit(indices, _unit(members, 'transcript-utterance', label, speaker=_dominant_refined_label(members),
                                      evidence={'refined_labels_bridged': refined}))
            else:
                commit(indices, _unit(members, 'transcript-utterance', label))
        index = indices[-1] + 1
    units = [replacements.get(i, cue) for i, cue in enumerate(raw) if i not in consumed]
    remapped = []
    for original in list(issues) + extra:
        issue = copy.deepcopy(original)
        if issue.get('cue') in mapping:
            old = issue['cue']
            issue.update(cue=mapping[old], member_cue_id=old)
            # The complete supported caption now supplies the wording. No other
            # uncertainty, overlap or identity reason is silently removed.
            unit = next(c for c in units if c['id'] == issue['cue'])
            if (issue.get('kind') == 'unclear_dialogue_without_aligned_caption'
                    and unit.get('caption_fallback') and unit.get('dialogue_unit', {}).get('basis')
                    in ('aligned-caption', 'caption-dash-part')):
                continue
        if issue not in remapped:
            remapped.append(issue)
    return units, remapped


def voice_mode(label, bind_evidence, merged_labels, *, cue_seconds=None, prefer_own_seconds=None):
    """Use only an actual accepted bank decision, never a guessed local ID.

    Owner decision 2026-10-19: a line long enough to be its own reference (cue_seconds >= prefer_own_seconds) is cloned
    from ITS OWN audio, so a quiet line is dubbed quiet and a shouted line is dubbed from shouting. Shorter lines keep
    the frozen per-speaker bank reference. Default (prefer_own_seconds None) is the unchanged bank-first rule."""
    if prefer_own_seconds is not None and (prefer_own_seconds <= 0 if cue_seconds is None else cue_seconds >= prefer_own_seconds):   # 0.0 = owner rule 2026-10-20: every line is its own clone
        return 'line-own'
    decision = (bind_evidence or {}).get(label) or {}
    if (label not in merged_labels and decision.get('decision')
            and decision.get('reason') in ('bound_existing', 'new_identity', 'known_ok')):
        return 'bank'
    return 'line-own'


def silence_slack(cue, *, raw_turns=(), transcript=(), all_cues=(), protected=(), placements=(),
                  origin=0.0, analysis_end, window_limit=None, edge_blind=0.0):
    """Bound a proposed tail by all detected speech, existing takes and horizon.

Transcript intervals are relative to ``origin``; other intervals are absolute.
The caller still enforces scheduler, ownership and committed-window limits.
"""
    start, natural_end = _span(cue)
    limit = float(analysis_end)
    if window_limit is not None:
        limit = min(limit, float(window_limit))
    if not math.isfinite(limit):
        raise ValueError('nonfinite dialogue slack limit')
    next_onset, source = None, None
    def consider(a, b, kind):
        nonlocal next_onset, source
        if not math.isfinite(a) or not math.isfinite(b) or b <= a:
            raise ValueError('invalid dialogue slack obstacle')
        if b <= natural_end + 1e-9:
            return
        candidate = max(natural_end, a)
        if next_onset is None or candidate < next_onset:
            next_onset, source = candidate, kind
    raw_label = ((cue.get('dialogue_unit') or {}).get('evidence') or {}).get('raw_speaker')
    raw_label = raw_label or _raw_label(cue, raw_turns)
    for turn in raw_turns:
        a, b = _span(turn)
        if b <= natural_end + 1e-9:
            continue
        if raw_label is not None and turn.get('speaker') == raw_label and a < natural_end:
            continue  # the current speaker's already-active tail is not a new onset
        consider(a, b, 'raw_speech')
    for segment in transcript:
        a, b = _span(segment)
        a, b = a + float(origin), b + float(origin)
        if a >= natural_end:
            consider(a, b, 'transcript')
    for other in all_cues:
        if other.get('id') != cue.get('id'):
            consider(*_span(other), 'other_cue')
    for kind, rows in (('protected_original', protected), ('published_placement', placements)):
        for item in rows:
            if isinstance(item, dict):
                if kind == 'published_placement' and item.get('cue_id') == cue.get('id'):
                    continue
                a, b = _span(item)
            else:
                a, b = map(float, item)
            consider(a, b, kind)
    if next_onset is not None:
        limit = min(limit, max(natural_end, next_onset - .15))
    elif edge_blind > 0:
        # F01 (optional): nothing was detected after the line, but the last `edge_blind` seconds of the analysed audio are
        # not evidence of silence (the next window may find a line starting there).
        limit = min(limit, max(natural_end, float(analysis_end) - float(edge_blind)))
    return {'version': SLACK_VERSION, 'natural_end': natural_end,
            'allowed_end': limit, 'extension_available': limit > natural_end,
            'natural_end_within_bound': natural_end <= limit, 'next_onset': next_onset,
            'onset_source': source, 'guard': .15, 'cap': None}
