"""Borrowed line references (owner decision 2026-10-19: every spoken line is dubbed).

A line whose own audio cannot be a voice reference (too short, overlapped by laughter, no usable embedding) may borrow the
admitted own-line reference of another cue of the same window. The reviewed stable gate (beta_stable_gate.py, pinned by
sha256 in three places) is NOT changed: it still refuses such a cue with 'line reference belongs to another cue'. This
wrapper re-admits exactly the cues that declare a borrow AND whose donor the reviewed gate itself admitted, and nothing else.

A borrow is admitted only when all of these hold (anything else keeps the reviewed gate's refusal):
  * the reviewed gate refused the cue for exactly that reason (no other refusal is overridden);
  * the cue declares voice_source.mode == 'borrowed-reference' and names a donor cue of this window, never itself;
  * the cue's speaker is the donor's own-line ident ('line-' + donor id), which the reviewed gate admitted with the
    donor's own reference (so the reference is a validated source excerpt of the donor's own span and raw turn);
  * that admitted voice's line_reference names the donor, and the donor cue carries the same speaker;
  * the cue is not unclear or overlapped (the checks the reviewed gate runs after the reference check).
"""
from __future__ import annotations

import math
from .dialogue_units import non_english_source

REFUSAL = 'line reference belongs to another cue'
MODE = 'borrowed-reference'

# Donor choice (who lends a reference to a refused line). choose_reference_donors below replaces the ranking of
# actor_pipeline.choose_reference_donors (same arguments, same pick format, additive fields only).
DONOR_MAX_GAP_SECONDS = 36.0       # same value as actor_pipeline.REFERENCE_DONOR_MAX_GAP_SECONDS
DONOR_PITCH_SEMITONES = 5.0        # same value as actor_pipeline.REFERENCE_DONOR_PITCH_SEMITONES
DONOR_ADJACENT_SECONDS = 2.0       # a donor this close (or closer) to the borrowing line counts as adjacent in time
PREFERENCE_VERSION = 'borrow-preference-v1'
REPLY_PROBE_LIMIT = 6              # short replies per window compared once more over their whole turn (at most 4 embeddings each)


def _refined_label(cue):
    """The cue's utterance-refined window speaker label (cue['local_speaker']), None when it has none."""
    label = cue.get('local_speaker')
    return label if isinstance(label, str) and label.strip() else None


def _ambiguous_overlap(cue):
    """A raw majority label on a mostly shared interval cannot identify a solo voice."""
    if not cue.get('overlap_relaxed'):
        return False
    length = float(cue['end']) - float(cue['start'])
    return float(cue.get('overlap_seconds') or 0) >= .5 * length


def _dominant_raw_label(cue, speech_regions):
    from .actor_pipeline import dominant_reference_label
    try:
        return dominant_reference_label(cue, speech_regions)
    except ValueError:
        return None


def _touches_other_dialogue(donor, neighbors, tolerance=.001):
    """Check the actual conditioning span, including padding beyond a short turn."""
    span = (donor.get('line_reference') or {}).get('source_interval')
    if not span or len(span) != 2 or not span[0] < span[1]:
        return None
    # Cue times are rounded to milliseconds. A centered one-second sample
    # around a 999 ms line can graze both boundaries by half a millisecond.
    return any(min(span[1], c['end']) - max(span[0], c['start']) > tolerance + 1e-9
               for c in neighbors if c['id'] != donor['id'])


def contaminated_reference(donor, neighbors, turns):
    """Veto mixed samples, without treating cue-edge padding as another actor.

    Utterance refinement allows a 40 ms speech boundary pad. Prefer cleaner
    alternatives even within that pad, but only reject a loan for material
    intrusion or a different raw voice. Raw turns have no tolerance, as in
    line_reference_plan and the reviewed gate. Neither needs a transcript.
    """
    if _touches_other_dialogue(donor, neighbors, tolerance=.04):
        return True
    span = (donor.get('line_reference') or {}).get('source_interval')
    if not span or len(span) != 2 or not span[0] < span[1]:
        return False  # No line span to audit. Admission checks its own provenance.
    labels = {t['speaker'] for t in turns if t['start'] < span[1] and span[0] < t['end']}
    if len(labels) > 1:
        return True
    label = _dominant_raw_label(donor, turns) if labels else None
    return bool(label and label not in labels)


def _cleaner_donor(cue, ranked, neighbors, turns):
    """Break a tie in speaker evidence only when the new sample avoids nearby dialogue."""
    ranked = sorted(ranked, key=lambda item: item[0])
    first = ranked[0]
    _, same, _, _, relation, adjacent, _, original = first
    hz = cue.get('f0_median_hz')
    mixed = contaminated_reference(original, neighbors, turns)
    if not mixed and not _touches_other_dialogue(original, neighbors):
        return first
    fallback = None if mixed else first
    if not (same and relation == 'same' and hz):
        return fallback

    def distance(row):
        pitch = row.get('f0_median_hz')
        return abs(12 * math.log2(float(hz) / float(pitch))) if pitch else math.inf

    limit = min(DONOR_PITCH_SEMITONES, distance(original))
    source = original.get('voice_source') or {}
    for candidate in ranked[1:]:
        _, raw_match, _, _, label, nearby, _, other = candidate
        alternative = other.get('voice_source') or {}
        if (raw_match and label == 'same' and nearby == adjacent
                and original.get('film_speaker') == other.get('film_speaker')
                and source.get('bank_ident') == alternative.get('bank_ident')
                and (source.get('line_reason') == 'merged_label' or alternative.get('line_reason') != 'merged_label')
                and not (other.get('unclear') or other.get('overlap_relaxed'))
                and distance(other) <= limit
                and not contaminated_reference(other, neighbors, turns)):
            contact = _touches_other_dialogue(other, neighbors)
            if contact is False:
                return candidate
            if contact and fallback is None:
                fallback = candidate  # only a brief edge graze, keep looking for none
    return fallback


def choose_reference_donors(cues, refused_ids, usable, speech_regions, *, max_gap=DONOR_MAX_GAP_SECONDS, raw_label=None,
                            strict=False, unknown_pitch_needs_same_label=True, neighbor_cues=()):
    """Who lends a reference to each refused (too short, overlapped, no embedding) line of this window. Every refused line
    that has ANY usable donor within max_gap gets one (owner rule: every line is dubbed); a refused line with none is absent
    and keeps its original audio. Returns {cue_id: {'donor', 'same_raw_label', 'gap_seconds', 'pitch_mismatch'} + additive
    'label_relation', 'adjacent', 'borrower_local_speaker', 'donor_local_speaker', 'preference'}.

    Ranking, first difference wins (usable(cue) -> bool says which cues own an admitted voice):
      1. never a donor whose refined speaker label CONTRADICTS the borrower's (both known and different) while any other
         donor exists; a lone contradicting donor is still used (label_relation 'contradicts' in the pick),
      2. a donor whose median pitch is within DONOR_PITCH_SEMITONES of the line's (when both are known),
      3. a donor with the borrower's speaker label (equal refined label; with an unknown label on either side, the same
         dominant raw diarization label) who is also adjacent in time (gap <= DONOR_ADJACENT_SECONDS),
      4. any donor with an equal refined label, 5. the same dominant raw label, 6. the nearest in time, 7. the longer cue.
    ``raw_label(cue, speech_regions) -> label|None`` defaults to actor_pipeline.dominant_reference_label.

    strict=True (owner rule 2026-10-20: every line owns its clone; a borrow is the LAST resort and never a guessed voice):
    only a PURE donor qualifies - the same dominant raw diarization label as the borrower (an unknown label on either side
    is not a match), a refined speaker label that does not contradict the borrower's, and a median pitch that is not far
    from the borrower's. A line the raw diarization did not hear at all may take the line right beside it when the refined
    label is the same and both pitches agree. With no pure donor the line is absent and keeps its original audio.
    With neighbor_cues, prefer an equally supported sample free of neighboring dialogue in the same proximity class.
    A materially mixed sample cannot be lent even when it is the sole qualifying donor."""
    label_of = raw_label or _dominant_raw_label

    def span(cue):
        return float(cue.get('speech_start') or cue['start']), float(cue.get('speech_end') or cue['end'])
    donors = [c for c in cues if c['id'] not in refused_ids and not (c.get('overlapped') or c.get('turn_overlap') is True)
              and usable(c)]
    picks = {}
    for cue in cues:
        if cue['id'] not in refused_ids:
            continue
        mine, mine_refined = label_of(cue, speech_regions), _refined_label(cue)
        require_refined = strict and _ambiguous_overlap(cue)
        begin, stop = span(cue)
        ranked = []
        for donor in donors:
            x, y = span(donor)
            gap = max(0., x - stop, begin - y)
            if gap > max_gap:
                continue
            same = mine is not None and label_of(donor, speech_regions) == mine
            theirs = _refined_label(donor)
            relation = 'unknown' if mine_refined is None or theirs is None else 'same' if mine_refined == theirs else 'contradicts'
            adjacent = gap <= DONOR_ADJACENT_SECONDS
            f1, f2 = cue.get('f0_median_hz'), donor.get('f0_median_hz')
            far = bool(f1 and f2 and abs(12 * math.log2(float(f1) / float(f2))) > DONOR_PITCH_SEMITONES)
            # The detector heard nobody during this line, so it has no raw label at all: the finer analysis naming the same voice in
            # the line right beside it, with a pitch that agrees, is the same person.
            unheard = mine is None and relation == 'same' and adjacent and bool(f1 and f2) and not far
            if strict and (not (same or unheard) or relation == 'contradicts' or far):
                continue
            if require_refined and relation != 'same':
                continue
            # F15: two lines the film map puts under different film speakers never share a reference (a refusal only: lines
            # without a film speaker are judged exactly as before)
            if strict and cue.get('film_speaker') and donor.get('film_speaker') and cue['film_speaker'] != donor['film_speaker']:
                continue
            # F14: without a pitch on both sides the raw label is the only witness, and raw labels mix voices. The borrow
            # then needs the refined labels to agree as well; otherwise the line keeps its original audio.
            if strict and unknown_pitch_needs_same_label and not (f1 and f2) and relation != 'same':
                continue
            preferred = adjacent and (relation == 'same' or (relation == 'unknown' and same))
            key = (1 if relation == 'contradicts' else 0, 1 if far else 0, 0 if preferred else 1,
                   0 if relation == 'same' else 1, 0 if same else 1, round(gap, 6), -(y - x), donor['id'])
            ranked.append((key, same, gap, far, relation, adjacent, theirs, donor))
        if ranked:
            selected = (_cleaner_donor(cue, ranked, neighbor_cues, speech_regions) if strict and neighbor_cues
                        else min(ranked, key=lambda item: item[0]))
            if selected is None:
                continue
            key, same, gap, far, relation, adjacent, theirs, donor = selected
            picks[cue['id']] = {'donor': donor, 'same_raw_label': same, 'gap_seconds': round(gap, 3), 'pitch_mismatch': bool(far),
                                'label_relation': relation, 'adjacent': adjacent, 'borrower_local_speaker': mine_refined,
                                'donor_local_speaker': theirs, 'preference': PREFERENCE_VERSION, 'strict': bool(strict)}
    return picks


def _match_turn_probe(cue, cues, picks, turns, refused, neighbors, similarity, usable):
    """One more comparison for a short reply, over its complete detector turn.

    recover_short_references already does this for a line without a pick. A
    line that had a label or pitch pick was only compared on its clipped word
    span. Require more than that path does: an adjacent, clean full reply with
    the same raw AND refined label, and a clear lead over nearby other voices.
    Returns (pick or None, record), or None when nothing was compared.
    """
    from .actor_pipeline import short_turn_probe
    shared = ('unclear', 'overlapped', 'turn_overlap', 'overlap_relaxed', 'overlap_intervals', 'singing', 'nonverbal')
    cid, label, begin, stop = cue['id'], _refined_label(cue), cue['start'], cue['end']

    def merged(row):
        return (row.get('voice_source') or {}).get('line_reason') == 'merged_label'
    if (refused.get(cid) != 'reference_too_short' or not .5 - 1e-6 <= stop - begin < 1 or not label or merged(cue)
            or cue.get('language') not in ('ru', 'rus') or (cue.get('probability') or 0) < .6
            or any(cue.get(k) for k in shared)):
        return None
    span = short_turn_probe(cue, turns, neighbors, _dominant_raw_label(cue, turns))
    if tuple(span) == (begin, stop):
        return None

    def lends(d):
        own = (d.get('line_reference') or {}).get('source_interval')
        return bool(own and own[1] - own[0] >= 1.6 and d['id'] not in refused and d['id'] not in picks
                    and d.get('speaker') == 'line-' + d['id'] and not d.get('isolated_reply') and not merged(d)
                    and not any(d.get(k) for k in shared) and usable(d)
                    and not contaminated_reference(d, neighbors, turns))
    pick = choose_reference_donors(cues, {cid}, lends, turns, strict=True, max_gap=DONOR_ADJACENT_SECONDS,
                                   neighbor_cues=neighbors).get(cid)
    if not pick or not pick['same_raw_label'] or pick['label_relation'] != 'same':
        return None
    probe, donor = dict(cue, start=span[0], end=span[1]), pick['donor']
    score = similarity(probe, donor)
    record = dict(probe_span=list(span), probe_donor=donor['id'],
                  probe_similarity=round(float(score), 4) if score is not None and math.isfinite(score) else None)
    if score is None or not .64 <= score <= 1.00001:
        return None, record
    # Labels can follow the previous speaker into a reply. The voice itself
    # must also be clearly closer to the donor than to the others nearby.
    others = []
    for d in neighbors:
        gap = max(0., d['start'] - stop, begin - d['end'])
        if (d['id'] not in (cid, donor['id']) and d['id'] not in refused and _refined_label(d) != label
                and gap <= 12 and d['end'] - d['start'] >= 1 and not any(d.get(k) for k in shared)):
            others.append((gap, d['id'], d))
    for _, key, other in sorted(others, key=lambda row: row[:2])[:2]:
        rival = similarity(probe, other)
        if rival is None or not score - rival >= .12:
            return None, dict(record, probe_rival=key)
    return pick, record


def check_reply_donors(cues, picks, turns, refused, reviewed, evidence, similarity, usable, neighbors=()):
    """Recheck an unverified loan or isolated reply against the audio that will actually condition it.

    A clean-probe match already carries acoustic proof. For label-only or
    pitch-based picks, try up to three strict candidates before retaining
    the original. Never use a reply being checked as another reply's donor.
    With neighbors (every cue of the window), a short reply whose pick failed
    gets one comparison over its whole turn, for REPLY_PROBE_LIMIT replies.
    """
    probes = 0
    decisions = {}
    for cue in cues:
        cid = cue['id']
        first = picks.get(cid)
        # For YouTube, every unreviewed loan needs acoustic proof. A rapid
        # reply may inherit both the raw label and pitch of the questioner.
        if cid in reviewed or cid not in refused or (not first and not cue.get('isolated_reply')):
            continue
        if first and evidence.get(cid, {}).get('donor') == first['donor']['id']:
            decisions[cid] = dict(result='verified-probe', donor=first['donor']['id'])
            continue
        checked = {}
        picks.pop(cid, None)
        def eligible(d):
            return (d['id'] not in checked and d['id'] not in refused and d['id'] not in picks
                    and not d.get('isolated_reply') and not d.get('unclear') and not d.get('overlap_relaxed')
                    and d.get('line_reference') and usable(d))
        for i in range(3):
            if i == 0 and first and eligible(first['donor']):
                candidate = first
            else:
                candidate = choose_reference_donors(cues, {cid}, eligible, turns,
                                                     strict=True, max_gap=12.).get(cid)
            if not candidate:
                break
            donor = candidate['donor']
            score = similarity(cue, donor)
            checked[donor['id']] = round(float(score), 4) if score is not None and math.isfinite(score) else None
            if score is not None and .64 <= score <= 1.00001:
                picks[cid] = candidate
                break
        retried = None
        # Without a first pick, recover_short_references has already tried this probe.
        if first and cid not in picks and neighbors and probes < REPLY_PROBE_LIMIT:
            retried = _match_turn_probe(cue, cues, picks, turns, refused, neighbors, similarity, usable)
            if retried:
                probes += 1
                if retried[0]:
                    picks[cid] = retried[0]
        decisions[cid] = dict(result='matched' if cid in picks else 'original', similarities=checked,
                              donor=picks[cid]['donor']['id'] if cid in picks else None,
                              **(retried[1] if retried else {}))
    return decisions


def stabilize_scene(cues, voices, picks, turns, reviewed_ids, measure_pitch, similarity, refused, diagnostics=None):
    """Keep short replies on one clean, admitted voice within a scene.

    Local speaker IDs are recycled across windows. Never retain one across
    calls or follow a borrowed voice to another donor.
    """
    groups = {}
    def count(reason):
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0)+1
    lending = {p['donor']['id'] for p in picks.values()}
    for cue in cues:
        cid = cue['id']
        source = cue.get('voice_source') or {}
        role = source.get('bank_ident')
        label = _refined_label(cue)
        if (not role or not label or cid in reviewed_ids or cid in picks
                or not non_english_source(cue.get('language'))
                or source.get('line_reason') == 'merged_label'
                or source.get('bind_reason') not in ('bound_existing', 'new_identity')
                or any(cue.get(k) for k in ('unclear', 'overlapped', 'turn_overlap', 'overlap_relaxed',
                                             'overlap_intervals', 'singing', 'nonverbal'))
                or cue.get('speaker') != 'line-' + cid):
            count('unbound_or_excluded')
            continue
        if cid in refused:
            if refused[cid] != 'reference_too_short' or cue['end']-cue['start'] < .5:
                continue
            span = (cue['start'], cue['end'])
        else:
            if cue['speaker'] not in voices:
                continue
            span = (cue.get('line_reference') or {}).get('source_interval')
        if not span or len(span) != 2 or span[1] <= span[0]:
            continue
        raw = _dominant_raw_label(cue, turns)
        if not raw or any(t['speaker'] != raw and t['start'] < span[1] and span[0] < t['end'] for t in turns):
            continue
        groups.setdefault((role, label, raw), []).append((0. if cid in refused else span[1]-span[0], cue))
    matched = {}
    for (_, label, _), group in groups.items():
        if len(group) < 2:
            continue
        # Longest first so that a line can never lend a borrowed reference.
        ranked = sorted(group, key=lambda pair: -pair[0])
        for seconds, cue in ranked:
            key = cue['id']
            if key in lending or seconds >= 2.5:
                continue
            options = []
            for length, other in ranked:
                if (length < 1.6 or length <= seconds or other['id'] in picks
                        or other.get('isolated_reply') or (cue.get('film_speaker') and other.get('film_speaker')
                            and cue['film_speaker'] != other['film_speaker'])):
                    continue
                gap = max(0., other['start']-cue['end'], cue['start']-other['end'])
                if gap <= 12:
                    options.append((gap,other))
            for gap,donor in sorted(options,key=lambda p:(p[1]['id'] not in lending,p[0]))[:3]:
                pitch,hz = measure_pitch(cue),measure_pitch(donor)
                if not pitch or not hz or abs(12*math.log2(pitch/hz)) > 3:
                    count('pitch')
                    continue
                score = similarity(cue, donor)
                if score is not None and .64 <= score <= 1.00001:
                    break
                count('embedding')
            else:
                continue
            picks[key] = dict(donor=donor, same_raw_label=True, gap_seconds=round(gap, 3),
                              pitch_mismatch=False, label_relation='scene', adjacent=gap <= 2,
                              borrower_local_speaker=label, donor_local_speaker=label)
            matched[key] = dict(donor=donor['id'], source_hz=pitch, donor_hz=hz, cosine=round(score,4))
            lending.add(donor['id'])
    return matched


def borrowed_voice(cue, voices, all_cues):
    """The donor's admitted voice when `cue` legitimately borrows it, else None."""
    if not isinstance(cue, dict) or cue.get('unclear') or cue.get('overlapped'):
        return None
    source = cue.get('voice_source')
    if not isinstance(source, dict) or source.get('mode') != MODE:
        return None
    donor_id, ident = source.get('donor_cue_id'), cue.get('speaker')
    if not isinstance(donor_id, str) or not donor_id or donor_id == cue.get('id') or ident != 'line-' + donor_id:
        return None
    voice = voices.get(ident)
    if not isinstance(voice, dict) or (voice.get('line_reference') or {}).get('cue_id') != donor_id:
        return None
    donor = all_cues.get(donor_id)
    if not isinstance(donor, dict) or donor.get('speaker') != ident:
        return None
    if source.get('label_relation') == 'reviewed-actor':
        return None  # Legacy per-upload assignments are never evidence.
    elif source.get('label_relation') == 'local-consensus':
        delta=source.get('pitch_delta')
        if (not source.get('same_raw_label') or not isinstance(delta,(int,float)) or not 0<=delta<=7
                or source.get('pitch_mismatch') is not (delta>DONOR_PITCH_SEMITONES)
                or not _refined_label(cue) or _refined_label(cue)!=_refined_label(donor)
                or any((c.get('voice_source') or {}).get('bind_reason')!='ambiguous'
                       or (c.get('voice_source') or {}).get('bank_ident')
                       or c.get('overlap_intervals') or c.get('turn_overlap') or c.get('unclear')
                       or c.get('overlapped') or c.get('language') not in ('ru','rus') for c in (cue,donor))):
            return None
    elif source.get('label_relation') == 'scene':
        if (not source.get('same_raw_label') or source.get('pitch_mismatch') is not False
                or not source.get('bank_ident') or source['bank_ident'] != (donor.get('voice_source') or {}).get('bank_ident')
                or not _refined_label(cue) or _refined_label(cue) != _refined_label(donor)
                or any(not non_english_source(c.get('language')) or c.get('turn_overlap') or c.get('overlap_intervals')
                       or c.get('unclear') or c.get('overlapped') for c in (cue, donor))):
            return None
    elif _ambiguous_overlap(cue) and (not _refined_label(cue) or _refined_label(cue) != _refined_label(donor)):
        return None
    return voice


def admit_declared_borrows(context, bundle):
    """`bundle` is the reviewed gate's make_pipeline_gate result; returns it with the legitimate borrows admitted."""
    fallbacks = bundle.get('fallbacks')
    if not isinstance(fallbacks, dict) or REFUSAL not in fallbacks.values():
        return bundle
    all_cues = {c.get('id'): c for c in (context.get('all_cues') or ()) if isinstance(c, dict)}
    voices = bundle.get('voices') or {}
    admitted = {}
    for cue in context.get('cues') or ():
        cue_id = cue.get('id') if isinstance(cue, dict) else None
        if fallbacks.get(cue_id) != REFUSAL:
            continue
        voice = borrowed_voice(cue, voices, all_cues)
        if voice is not None:
            admitted[cue_id] = {'mode': 'actor-reference', 'voice': voice, 'borrowed_reference': True}
    if not admitted:
        return bundle
    base_resolve = bundle['resolve_cue']

    def resolve_cue(key):
        return dict(admitted[key]) if key in admitted else base_resolve(key)

    remaining = {k: v for k, v in fallbacks.items() if k not in admitted}
    receipt = dict(bundle.get('receipt') or {})
    receipt.update(admitted_cues=list(receipt.get('admitted_cues') or []) + sorted(admitted), fallbacks=dict(remaining),
                   borrowed_references={k: v['voice'].get('actor_id') for k, v in admitted.items()})
    return {**bundle, 'resolve_cue': resolve_cue, 'fallbacks': remaining,
            'admitted_cues': list(bundle.get('admitted_cues') or []) + sorted(admitted), 'receipt': receipt}


class BorrowAwareGate:
    """The reviewed stable gate module with borrow admission added to make_pipeline_gate; every other attribute is the
    reviewed module's own."""

    def __init__(self, stable):
        self._stable = stable

    def __getattr__(self, name):
        return getattr(self._stable, name)

    def make_pipeline_gate(self, context, **kwargs):
        return admit_declared_borrows(context, self._stable.make_pipeline_gate(context, **kwargs))
