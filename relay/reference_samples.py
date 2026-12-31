"""Sample bounds for an isolated fragment of the original dialogue stem."""
import math


def inward_sample_span(start, stop, origin, rate):
    """Keep the reconstructed movie times strictly within the allowed bounds.

    Subtracting the origin and adding it back can put an exact sample edge
    slightly inside another speaker's turn. Drop that sample instead of
    tolerating any overlap in the independent reference check. The caller
    must still check the resulting duration and speaker labels.
    """
    first = math.ceil((start - origin) * rate - 1e-7)
    last = math.floor((stop - origin) * rate + 1e-7)
    if origin + first / rate < start:
        first += 1
    if origin + last / rate > stop:
        last -= 1
    return first, last


def quiet_own_plan(cue, turns, neighbors, speech, origin, rate, *, verify_edges=None):
    """At least one second of continuous source PCM, including a short solo reply.

    By default, outside the complete cue every 10 ms (even a partial block) must be
    below -55 dBFS and at least 20 dB below the reply on every channel.
    The shoulders confer no speaker evidence. Only the core turn does.
    """
    import numpy as np

    def span(row):
        x, y = float(row['start']), float(row['end'])
        if not math.isfinite(x) or not math.isfinite(y) or x >= y:
            raise ValueError('invalid source interval')
        return x, y

    try:
        if (cue.get('language') not in ('ru', 'rus') or not cue.get('words')
                or any(cue.get(k) for k in ('unclear', 'overlapped', 'turn_overlap', 'overlap_intervals',
                                           'overlap_relaxed', 'singing', 'nonverbal'))
                or not isinstance(speech, np.ndarray) or speech.ndim != 2 or not speech.shape[1]
                or not isinstance(rate, int) or rate <= 0 or not math.isfinite(origin)):
            return None
        start, stop = span(cue)
        if (not .3 - 1e-9 <= stop - start < 1
                or (cue.get('speech_start') or start) > start or (cue.get('speech_end') or stop) < stop):
            return None
        words = [span(word) for word in cue['words']]
        if any(x < start or y > stop for x, y in words):
            return None

        low, high = origin, origin + len(speech) / rate
        def exclude(x, y):
            nonlocal low, high
            if not math.isfinite(x) or not math.isfinite(y) or x >= y:
                raise ValueError('invalid excluded interval')
            if y <= start:
                low = max(low, y)
            elif x >= stop:
                high = min(high, x)
            else:
                raise ValueError('another source overlaps this reply')

        owner = None
        for turn in turns:
            x, y = span(turn)
            if not isinstance(turn['speaker'], str) or not turn['speaker']:
                return None
            if min(y, stop) > max(x, start):
                if (owner is not None or min(y, stop) - max(x, start) < .3 - 1e-9
                        or not any(a < y and b > x for a, b in words)):
                    return None
                owner = turn
            else:
                exclude(x, y)
        if owner is None:
            return None
        for row in neighbors:
            if row['id'] != cue['id']:
                exclude(*span(row))
                for word in row.get('words') or ():
                    exclude(*span(word))
            for x, y in row.get('overlap_intervals') or ():
                exclude(x, y)

        left, right = inward_sample_span(low, high, origin, rate)
        a = math.ceil((start - origin) * rate - 1e-7)
        b = math.floor((stop - origin) * rate + 1e-7)
        need = rate - (b - a)
        if not 0 <= left <= a < b <= right <= len(speech) or right-left < rate or need <= 0:
            return None
        core = speech[a:b]
        if not np.isfinite(core).all():
            return None
        power = np.mean(np.square(core, dtype=np.float64), axis=0)
        if power.max() <= 0:
            return None
        ceiling = np.minimum(10 ** (-55 / 10), power / 100)

        def quiet_length(samples):
            block = max(1, round(rate * .01))
            for i in range(0, len(samples), block):
                energy = np.mean(np.square(samples[i:i+block], dtype=np.float64), axis=0)
                if not np.all(energy <= ceiling):
                    return i
            return len(samples)

        # The reviewed validator admits the exact cue with 60 ms of original
        # PCM at either side. Never invent a custom extension or a raw turn.
        from .beta_stable_gate import PAD
        first = max(0, round((start-origin-PAD)*rate))
        last = min(len(speech), round((stop-origin+PAD)*rate))
        if not left <= first <= a < b <= last <= right or last-first < rate:
            return None
        quiet = quiet_length(speech[first:a]) == a-first and quiet_length(speech[b:last]) == last-b
        if not quiet:
            # The recognizer can cut through a word. Only consider the gate's
            # exact 60ms of original PCM, never stretch or repeat a voice.
            if (not verify_edges or not first or last==len(speech)
                    or min(owner['end'],stop)-max(owner['start'],start)<.55
                    or first-left<.08*rate or right-last<.08*rate
                    or cue.get('split_parent') or cue.get('isolated_reply')
                    or (cue.get('voice_source') or {}).get('line_reason')=='merged_label'):
                return None
            for edge, inner in ((speech[first:a],speech[a:a+round(.12*rate)]),
                                (speech[b:last],speech[b-round(.12*rate):b])):
                if not len(edge) or not np.isfinite(edge).all():
                    return None
                # Reject a loud separate onset and a newly active channel.
                block=max(1,round(.01*rate))
                rim=np.max([np.mean(np.square(edge[i:i+block],dtype=np.float64),axis=0)
                            for i in range(0,len(edge),block)],axis=0)
                inside=np.mean(np.square(inner,dtype=np.float64),axis=0)
                if np.any(rim>np.maximum(10**(-55/10),np.minimum(4*power,4*inside))):
                    return None
            # This is a consistency veto, NOT independent actor evidence.
            # The single raw turn and exclusion of neighbours above are required.
            score=verify_edges(core,speech[first:last])
            if score is None or not .85<=score<=1.00001:
                return None
        return {'version': 'line-own-reference-v1', 'cue_id': cue['id'],
                'cue_speech_span': [start, stop], 'sample_span': [first, last],
                'source_interval': [origin + first/rate, origin + last/rate],
                'raw_turn': None, 'quiet_shoulders': quiet,
                **({} if quiet else {'edge_similarity':round(float(score),4)}),
                'transcript_basis': 'exact-cue-asr', 'reference_text': cue['text']}
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None
