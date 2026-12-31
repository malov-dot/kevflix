"""Measure the whole of one shouted word when its word timestamps cover only the middle.

A long call ("Ма-а-ша!") can come back from recognition with one word timed inside it. Dubbing that span leaves the first
and last syllables of the original around the English. Here the span is measured on the separated vocals instead.

Only an isolated call qualifies: one word, one raw speaker turn, independent shout evidence, quiet or a clearly different
sound on both sides. Any doubt leaves the cue exactly as it was. The word timestamps are never changed.
"""
from __future__ import annotations

import math

from .nonverbal import CHANT_SING_SUPPORT, SING_LABELS, _events_dict, audio_features, nonverbal_audio_reason, sparse_speech_reason

VERSION = 'call-span-v1'
CALL_LABELS = ('Shout', 'Yell', 'Bellow', 'Children shouting')
CALL_MIN = .05            # shouts score low on separated vocals, so this is one witness beside level, voicing and isolation
SPEECH_MIN = .2
MUSIC_MAX = .05
LOUD_DB = -20.            # active level of the timed word
DROP_DB = 9.              # the call lasts while the vocals stay within this of its own level
PAUSE = .2                # longest pause between the syllables of one call
REACH = 1.                # furthest correction on either side
GUARD = .3                # nothing else may be this close to the corrected call
TURN_SLACK = .4           # the speaker detector can open or close a turn this late or early
EXTEND_MIN = .12          # smaller errors are already inside the removal padding
VOICED_SHARE = .4         # of each recovered side
_FLAGS = ('unclear', 'overlapped', 'turn_overlap', 'overlap_intervals', 'overlap_relaxed', 'singing', 'nonverbal', 'caption',
          'caption_fallback', 'split_parent', 'turn_boundary')


def _shout_events(cue, evidence):
    """Classifier labels of a lone Russian word that was heard as a shout, or None."""
    words, ids = cue.get('words') or (), cue.get('source_cue_ids') or [cue['id']]
    if (cue.get('language') not in ('ru', 'rus') or cue.get('basis') != 'audio' or cue.get('caption_index') is not None
            or cue.get('original_word_onset') is not None or any(cue.get(k) for k in _FLAGS)
            or len(words) != 1 or len(ids) != 1
            or abs(words[0]['start']-cue['start']) > .02 or abs(words[0]['end']-cue['end']) > .02):
        return None
    events, _ = _events_dict((evidence.get(ids[0]) or {}).get('events'))
    if (not all(math.isfinite(n) for n in events.values()) or events.get('Speech', 0) < SPEECH_MIN
            or max(events.get(k, 0) for k in CALL_LABELS) < CALL_MIN or events.get('Music', 0) >= MUSIC_MAX
            or any(events.get(k, 0) >= CHANT_SING_SUPPORT for k in SING_LABELS)):
        return None
    return events


def _measure(speech, rate, origin, a, b, events, lfe_index):
    """(start, end, level_db) of the one loud voiced call around the word a..b, or None."""
    import numpy as np
    low = max(0, round((a-REACH-GUARD-origin)*rate))
    high = min(len(speech), round((b+REACH+GUARD-origin)*rate))
    clip = np.array(speech[low:high], dtype=np.float64)
    if clip.ndim != 2 or not np.isfinite(clip).all():
        return None
    if lfe_index is not None:
        clip[:, lfe_index] = 0

    def cut(x, y):
        return slice(max(0, round((x-origin)*rate)-low), max(0, round((y-origin)*rate)-low))
    # The strongest channel, as in the mix levels: a downmix can cancel a wide voice.
    voice = clip[:, int(np.argmax(np.sum(clip[cut(a, b)]**2, axis=0)))]
    size, hop = round(.02*rate), round(.01*rate)
    total = np.concatenate(([0.], np.cumsum(voice**2)))
    at = np.arange(0, len(voice)-size+1, hop)
    db = 10*np.log10(np.maximum((total[at+size]-total[at])/size, 1e-12))
    centre = origin+(low+at+size/2)/rate
    word = db[(centre >= a) & (centre <= b)]
    if not word.size:
        return None
    level = float(10*np.log10(np.mean(10**(word[word > word.max()-28]/10))))
    if level < LOUD_DB:
        return None
    loud = centre[db >= level-DROP_DB]
    # Late in a film, float rounding can put a pause of exactly PAUSE just above it.
    runs = [(float(r[0]), float(r[-1])) for r in np.split(loud, np.flatnonzero(np.diff(loud) > PAUSE+1e-8)+1)]
    call = [r for r in runs if r[1] >= a and r[0] <= b]
    if len(call) != 1:
        return None
    start, end = min(a, call[0][0]), max(b, call[0][1])
    # A sound that runs on to the search limit has no measured edge.
    if (max(a-start, end-b) < EXTEND_MIN or start-GUARD < origin+low/rate or end+GUARD > origin+high/rate
            or any(r is not call[0] and r[1] > start-GUARD and r[0] < end+GUARD for r in runs)):
        return None

    def voiced(x, y):
        return (audio_features(voice[cut(x, y)], rate) or {}).get('voiced_s', 0.)
    for x, y, edge in ((start, a, (start, start+.25)), (b, end, (end-.25, end))):
        # The voice must reach the new edge: a splash or crash running into the call is not part of it.
        if y-x >= EXTEND_MIN and (voiced(x, y) < VOICED_SHARE*(y-x) or voiced(*edge) < .1):
            return None
    for x, y in ((start-GUARD, start-.05), (end+.05, end+GUARD)):
        # Water or wind may follow the call; another voice may not.
        if 10*np.log10(np.mean(voice[cut(x, y)]**2)+1e-12) > level-15 and voiced(x, y) >= .1:
            return None
    # The longer span must still pass the chant and sparse-speech rules.
    if (nonverbal_audio_reason(audio_features(voice[cut(start, end)], rate), events, duration=end-start)
            or sparse_speech_reason(end-start, 1)):
        return None
    return start, end, level


def _solo_turn(cue, start, end, cues, turns, segments, origin, claimed):
    """The one raw turn holding the corrected call when nothing else comes near it, else None."""
    a, b = start-GUARD, end+GUARD

    def near(x, y):
        return y > a and x < b
    held = [t for t in turns if near(t['start'], t['end'])]
    if (len(held) != 1 or not held[0].get('speaker') or not held[0]['start'] <= cue['start'] < cue['end'] <= held[0]['end']
            or start < held[0]['start']-TURN_SLACK or end > held[0]['end']+TURN_SLACK):
        return None
    for other in cues:
        if other is not cue and any(near(r['start'], r['end']) for r in (other, *(other.get('words') or ()))):
            return None
    for segment in segments:
        for r in segment.get('words') or (segment,):
            x, y = origin+r['start'], origin+r['end']
            if near(x, y) and (abs(x-cue['start']) > .02 or abs(y-cue['end']) > .02):
                return None
    for take in claimed:
        if take.get('id') == cue['id']:
            # This call is already committed: only the same corrected span may be repeated.
            if abs(take['source_start']-start) > .02 or abs(take['source_end']-end) > .02:
                return None
        elif any(take.get(x) is not None and take.get(y) is not None and near(take[x], take[y])
                 for x, y in (('source_start', 'source_end'), ('replacement_start', 'replacement_end'), ('start', 'end'))):
            return None
    return held[0]


def recover_call_spans(cues, turns, segments, evidence, speech, rate, *, origin, start, end, claimed=(), lfe_index=None):
    """Move the edges of isolated one-word calls to the measured call, in place.

    Segments are relative to origin; cues, turns and claimed takes are absolute. The corrected call and its guards must lie
    inside the render window start..end, so ownership never changes hands. The voice reference stays inside the raw turn.
    """
    for cue in cues:
        try:
            events = _shout_events(cue, evidence)
            if events is None:
                continue
            a, b = cue['start'], cue['end']
            found = _measure(speech, rate, origin, a, b, events, lfe_index)
            if found is None or found[0]-GUARD < start or found[1]+GUARD > end:
                continue
            turn = _solo_turn(cue, *found[:2], cues, turns, segments, origin, claimed)
        except (KeyError, TypeError, ValueError):       # incomplete evidence is no evidence
            continue
        if turn is None:
            continue
        x, y, level = found
        cue.update(original_word_onset=a, start=x, end=y, speech_start=max(x, turn['start']), speech_end=min(y, turn['end']),
                   cue_seconds=y-x, call_span={'version': VERSION, 'word_span': [a, b], 'span': [x, y],
                                               'turn': [turn['start'], turn['end']], 'level_db': level})
