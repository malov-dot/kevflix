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


def _number(value):
    """A finite probe result, or None when it cannot be used as a measurement."""
    import math
    try:
        return value if not isinstance(value, bool) and math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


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
            first,second=_number(pitch(start,a)),_number(pitch(b,end))
            if (first and second and min(first,second)>=75 and max(first,second)<=420
                    and abs(12*math.log2(first/second))>=6):
                scores=[_number(compare(start,a,b,end)),_number(compare(cue['start'],a,b+.08,end-.12))]
                if all(v is not None and -.999<=v<.16 for v in scores):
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
        score=_number(compare(left,a,b,right))
        if score is None or not -.999<=score<threshold:
            continue
        interior=_number(compare(left+.15,a-.12,b+.12,right-.15))
        if interior is not None and -.999<=interior<threshold:
            cuts.append(j)
    if len(cuts)==1:
        return cuts[0]


def _register_step(pitch, left, a, b, right):
    """Semitones between two steady registers that change at this gap, else 0.

    One actor can glide or reset pitch between clauses. The jump across the
    gap must therefore clearly exceed the movement within either side.
    """
    import math
    def heard(*spans):
        values=[_number(pitch(x,y)) for x,y in spans]
        if all(v and 75<=v<=420 for v in values):
            return [12*math.log2(v) for v in values]
    whole=heard((left,a),(b,right)) if pitch else None
    if not whole or abs(whole[0]-whole[1])<4:
        return 0.
    # The audio beside the gap must already be in its own side's register.
    first,second=heard((left,a-.45),(a-.45,a)),heard((b,b+.45),(b+.45,right))
    if not first or not second:
        return 0.
    step=max(min(first)-max(second),min(second)-max(first))
    spread=max(abs(first[0]-first[1]),abs(second[0]-second[1]))
    return step if step>=max(1.5,1.5*spread) else 0.


def _person(tokens):
    """The only grammatical subject among these words: first, second or None."""
    first=any(t in ('я','мы') for t in tokens)
    second=any(t in ('ты','вы') or re.search(r'..(?:ешь|ёшь|ишь)(?:ся)?$',t) for t in tokens)
    return None if first==second else 'first' if first else 'second'


_POSSESSIVE = '(?:й|я|е|ё|и|ю|ей|ею|его|ему|ем|ём|им|их|ими)'
_PLURAL_POSSESSIVE = '(?:а|е|и|у|ей|ею|его|ему|ем|им|их|ими)?'
_FIRST_CASES = re.compile('меня|мне|мно[йю]|нас|нами?|мо'+_POSSESSIVE+'|наш'+_PLURAL_POSSESSIVE)
_SECOND_CASES = re.compile('тебя|тебе|тобо[йю]|вас|вами?|тво'+_POSSESSIVE+'|ваш'+_PLURAL_POSSESSIVE)


def _case_reversal(tokens, j):
    """Inflected or possessive pronouns naming a different person on each side.

    A subject commonly takes the other person as its object in one sentence,
    so any subject pronoun or second-person verb rules this evidence out.
    """
    if any(t in ('я','мы','ты','вы') for t in tokens) or _person(tokens):
        return False
    def named(part):
        return (any(_FIRST_CASES.fullmatch(t) for t in part),
                any(_SECOND_CASES.fullmatch(t) for t in part))
    return {named(tokens[:j]),named(tokens[j:])}=={(True,False),(False,True)}


def _pitch_apart(pitch, left, a, b, right, semitones=5):
    """The two whole sides differ by at least this many semitones."""
    import math
    values=[_number(pitch(left,a)),_number(pitch(b,right))] if pitch else [None]
    return (all(v and 75<=v<=420 for v in values)
            and abs(12*math.log2(values[0]/values[1]))>=semitones)


def _rapid_break(cue, words, compare, turns, pitch):
    """Find a fast reply inside one unpunctuated line under a single raw label.

    The pause is too short to be evidence. Require a register change, or a
    reversal of grammatical person with distant pitch, before spending any
    embedding, then a low voice match on both the full and the interior audio.
    One excited actor can say both "я" and "ты", so the words never relax the
    voice match. Inflected pronouns are weaker evidence: they need a larger
    pitch difference and a nearly unrelated voice.
    """
    if (cue['end']-cue['start']>6
            or any(re.search('[.!?…,;:—–]',w['text']) for w in words[:-1])):
        return
    near=[t for t in turns or () if t['start']<cue['end'] and t['end']>cue['start']]
    if len({t.get('speaker') for t in near})!=1 or not near[0].get('speaker'):
        return
    def covered(x,y):
        return sum(max(0.,min(y,t['end'])-max(x,t['start'])) for t in near)>=.8*(y-x)
    tokens=[re.sub('[^а-яё]', '', w['text'].lower()) for w in words]
    cuts=[]
    for j in range(2,len(words)-1):
        a,b=words[j-1]['end'],words[j]['start']
        # Each side must remain a complete one-second reference by itself.
        if not .02<=b-a<=.25 or min(a-cue['start'],cue['end']-b)<1.02:
            continue
        left,right=max(a-3,cue['start']),min(b+3,cue['end'])
        if not covered(left,a) or not covered(b,right):
            continue
        step=_register_step(pitch,left,a,b,right)
        person={_person(tokens[:j]),_person(tokens[j:])}=={'first','second'}
        if step or (person and _pitch_apart(pitch,left,a,b,right,4)):
            limit=.27 if step else .22
            cuts.append((bool(step and person),step,b-a,j,limit,(left,a,b,right)))
        elif _case_reversal(tokens,j) and _pitch_apart(pitch,left,a,b,right):
            cuts.append((False,0.,b-a,j,.12,(left,a,b,right)))
    heard=[]
    for _,_,_,j,limit,spans in sorted(cuts,reverse=True)[:2]:
        score=_number(compare(*spans))
        if score is None or score<-.999:
            return
        heard.append((score,j,limit,spans))
    if not heard:
        return
    heard.sort()
    score,j,limit,(left,a,b,right)=heard[0]
    # A word on the wrong side is worse than an intact line.
    if score>=limit or (len(heard)>1 and heard[1][0]-score<.05):
        return
    # The strictest limit keeps more of a one-second reference.
    outer,inner=(.06,.06) if limit==.12 else (.08,.1)
    interior=_number(compare(left+outer,a-inner,b+inner,right-outer))
    if interior is not None and -.999<=interior<limit:
        return j


def _voiced(word):
    """False for a punctuation mark that the recognizer timed as its own token."""
    return any(ch.isalnum() for ch in word['text'])


def _quoted_break(cue, words, compare, turns, pitch, cues=()):
    """Separate a short quoted line from its narrator at a detached dash.

    The dash only nominates a cut. The one raw turn must also begin there, the
    registers must differ by more than an octave error can explain, and the
    voices must be nearly unrelated on both the full and the interior audio.
    """
    import math
    voiced = [j for j, w in enumerate(words) if _voiced(w)]
    dashes = [j for j, w in enumerate(words) if re.fullmatch('[-–—―]+', w['text'].strip())]
    gaps = [(n, i, j) for n, (i, j) in enumerate(zip(voiced, voiced[1:]), 1)
            if any(i < k < j for k in dashes)]
    # A second dash can return to the first voice. Leave that line whole.
    if (len(dashes) != 1 or len(gaps) != 1 or cue.get('overlap_intervals')
            or any(re.search('[–—―]', words[j]['text']) for j in voiced)):
        return
    n, i, j = gaps[0]
    a, b, c, d = words[voiced[0]]['start'], words[i]['end'], words[j]['start'], words[voiced[-1]]['end']
    # Two longer sides are already judged by _unmarked_break.
    if (min(n, len(voiced)-n) < 2 or not .10 <= c-b <= .5
            or not .8 <= min(b-a, d-c) < 1.2 or d-a > 6):
        return
    near = [t for t in turns or () if t['start'] < d and t['end'] > a]
    if (len(near) != 1 or not near[0].get('speaker')
            or not b-.10 <= near[0]['start'] <= c+.06 or near[0]['end'] < d-.05
            or any(o['id'] != cue['id'] and o['start'] < d-.05 and o['end'] > a+.05 for o in cues)):
        return
    values = [_number(pitch(a, b)), _number(pitch(c, d))] if pitch else [None]
    if not all(v and 60 <= v <= 420 for v in values) or abs(12*math.log2(values[0]/values[1])) < 17:
        return
    for inset in (0., .06):
        score = _number(compare(a+inset, b-inset, c+inset, d-inset))
        if score is None or not -.999 <= score < .12:
            return
    # The dash introduces the second voice. Earlier marks close the first.
    return dashes[0]


def _untouched(cue, words):
    """One clearly recognized spoken line that has not been split, assembled or retimed."""
    if (cue.get('split_parent')
            or any(cue.get(k) for k in ('unclear', 'singing', 'nonverbal', 'overlapped', 'turn_overlap'))
            or any((w.get('probability') or 0) < .7 for w in words if _voiced(w))):
        return False
    # Grouping wraps even one untouched ASR utterance. Keep its word
    # timings eligible, but never reopen an assembled or retimed unit.
    ids = cue.get('source_cue_ids')
    unit = cue.get('dialogue_unit') or {}
    if ids or unit:
        if (not ids or len(ids) != 1 or unit.get('basis') != 'transcript-utterance'
                or unit.get('member_cue_ids') != ids or unit.get('caption') or unit.get('dash_part')
                or cue.get('source_intervals') != [[cue['start'], cue['end']]]
                or any(w.get('source_cue_id') != ids[0] for w in words)):
            return False
    return True


def _speaker_break(cue, words, compare, turns, pitch, cues=(), rapid_compare=None, window=None, short_compare=None):
    """A brief second voice at a timed word break can be a handoff, even
    when diarization assigns the same dominant label to the entire line.
    Compare independent clean spans and leave uncertain cases intact.
    """
    spans = cue.get('overlap_intervals') or ()
    if not compare or not _untouched(cue, words):
        return
    quoted = _quoted_break(cue, words, compare, turns, pitch, cues)
    if quoted:
        return quoted
    # Only a quoted break may ignore an uncertain or untimed punctuation token.
    if any((w.get('probability') or 0) < .7 or w['start'] >= w['end'] for w in words):
        return
    brief = _brief_handoff(cue, words, compare, turns, cues)
    if brief:
        return brief
    if len(words) < 4:
        return _short_break(cue, words, short_compare or compare, turns, pitch, cues, window)
    if not spans:
        compared=[]
        def measured(*span):
            compared.append(span)
            return compare(*span)
        cut=_unmarked_break(cue,words,measured,turns,pitch)
        # Voices compared without a cut were refused or ambiguous. The rapid
        # pass has weaker evidence and may only judge a line not yet heard.
        if cut is not None or compared:
            return cut
        return _rapid_break(cue,words,rapid_compare or compare,turns,pitch)
    if len(spans)!=1 or not cue.get('speaker'):
        return
    a, b = spans[0]
    if not .10 <= b-a <= .55 or min(a-cue['start'], cue['end']-b) < 1.05:
        return
    cuts = [j for j in range(2, len(words)-1)
            if a-.04 <= words[j-1]['end'] < words[j]['start'] <= b+.04
            and words[j]['start']-words[j-1]['end'] >= .08]
    if len(cuts) == 1:
        similarity = _number(compare(max(a-3, cue['start']), a, b, min(b+3, cue['end'])))
        if similarity is not None and -.999 <= similarity < .42:
            return cuts[0]


def _brief_handoff(cue, words, compare, turns, cues=()):
    """Separate a very short reply where the raw speaker label changes sharply.

    The label change only nominates a cut. It must agree with a pause between
    whole words, and the two voices must differ in two comparisons. The text
    is never consulted. The caller has already checked the cue itself.
    """
    heard = [t for t in turns or () if t['start'] < cue['end'] and t['end'] > cue['start']]
    if len(heard) != 2:
        return
    first, second = sorted(heard, key=lambda t: t['start'])
    if (not first.get('speaker') or not second.get('speaker') or first['speaker'] == second['speaker']
            or first['start'] > cue['start']+.05 or second['end'] <= first['end']
            or not -.06 <= second['start']-first['end'] <= .12):
        return
    # Audio shared by both turns belongs to neither comparison.
    b, c = sorted((first['end'], second['start']))
    if any(x < b-.01 or y > c+.01 for x, y in cue.get('overlap_intervals') or ()):
        return
    a, d = max(first['start'], cue['start']-.32), min(second['end'], cue['end']+.32)
    leading = b-a < d-c
    if leading:
        brief, outside = b-a, cue['start']-first['start']
        d = min(d, cue['end'], c+3)
    else:
        brief, outside = d-c, second['end']-cue['end']
        a = max(a, cue['start'], b-3)
    # A brief turn reaching far outside the cue is more likely the edge of
    # a neighboring line than a reply spoken here.
    if outside > .32 or not .35 <= brief <= 1.2 or max(b-a, d-c) < 1.2:
        return
    if (any(t is not first and t is not second and t['start'] < d and t['end'] > a for t in turns)
            or any(o['id'] != cue['id'] and o['start'] < d-.05 and o['end'] > a+.05 for o in cues)):
        return

    def held(turn, part):
        return sum(max(0, min(turn['end'], w['end'])-max(turn['start'], w['start'])) for w in part)
    cuts = []
    for j in range(1, len(words)):
        before, after = words[:j], words[j:]
        stop, onset = before[-1]['end'], after[0]['start']
        # Recognized words often end late, so the label can change shortly
        # before the pause. Each word must still belong mostly to its side.
        if (onset-stop >= .10 and stop-.25 <= b and c <= onset+.10
                and min(stop-cue['start'], cue['end']-onset) >= .35
                and all(held(first, [w]) > held(second, [w]) for w in before)
                and all(held(second, [w]) > held(first, [w]) for w in after)
                and held(first, before) >= .65*sum(w['end']-w['start'] for w in before)
                and held(second, after) >= .65*sum(w['end']-w['start'] for w in after)):
            cuts.append(j)
    if len(cuts) != 1:
        return
    # Repeat without the turn edges. A reply too short to trim stays whole,
    # needs a clearer first result, and is checked against later speech from
    # the other voice, away from the change.
    limit = .16
    if brief >= .6:
        inner = a+.10, b-.10, c+.10, d-.10
    else:
        limit = .10
        inner = (a, b, c+.35, d-.10) if leading else (a+.10, b-.35, c, d)
    for span, ceiling in (((a, b, c, d), limit), (inner, .16)):
        score = _number(compare(*span))
        if score is None or not -.999 <= score < ceiling:
            return
    return cuts[0]


def _surrounded_reply(compare, one, two, before, after):
    """Confirm a short handoff by the second voice heard on both sides of it.

    The two outer turns must first prove to be one voice. The first side must
    then be unrelated to each of them, and the second side must match each of
    them far better than the first side does. Any missing result refuses.
    """
    def score(x, y):
        (left, a), (b, right) = sorted((x, y))
        return _number(compare(left, a, b, right))
    for x, y, low, high in ((one, two, -.999, .10), (before, after, .50, 1.001)):
        value = score(x, y)
        if value is None or not low <= value < high:
            return False
    for context in (before, after):
        other = score(one, context)
        if other is None or not -.999 <= other < .10:
            return False
        same = score(two, context)
        if same is None or not .40 <= same < 1.001 or same-other < .33:
            return False
    return True


def _short_break(cue, words, compare, turns, pitch, cues=(), window=None):
    """Separate two voices in a line of two or three words without a pause.

    Neither side is long enough to be trusted alone. The second voice must
    also match its own clean turn nearby, and the first must match neither.
    One actor raising the voice for a word can produce the same pattern, so a
    pitch jump is a reason to refuse here. When neither side has a measurable
    pitch, clean turns on both sides must confirm the voices instead. The text
    is never consulted, and the nearby turns are only compared, never used as
    a reference for the line.
    """
    import math
    if (not window or not pitch or len(words) < 2 or cue.get('overlap_intervals')
            or any(o['id'] != cue['id'] and o['start'] < cue['end']-.05 and o['end'] > cue['start']+.05 for o in cues)):
        return
    heard = sorted((t for t in turns or () if t['start'] < cue['end'] and t['end'] > cue['start']),
                   key=lambda t: t['start'])
    # A few frames of a neighboring turn at the edge are not a voice in this line.
    voices = [t for t in heard if min(t['end'], cue['end'])-max(t['start'], cue['start']) > .10]
    if len(voices) != 2:
        return
    first, second = voices
    if (not first.get('speaker') or not second.get('speaker') or first['speaker'] == second['speaker']
            or second['end'] <= first['end'] or not -.06 <= second['start']-first['end'] <= .12
            or any(t is not first and t is not second and t['end'] > first['start'] and t['start'] < second['end']
                   for t in heard)):
        return
    b, c = sorted((first['end'], second['start']))

    def held(turn, part):
        return sum(max(0, min(turn['end'], w['end'])-max(turn['start'], w['start'])) for w in part)
    cuts = []
    for j in range(1, len(words)):
        before, after = words[:j], words[j:]
        stop, onset = before[-1]['end'], after[0]['start']
        # _brief_handoff already judges a pause between exactly two turns.
        if ((len(heard) > 2 or onset-stop < .10) and stop-.25 <= b and c <= onset+.10
                and min(stop-cue['start'], cue['end']-onset) >= .35
                and all(held(first, [w]) > held(second, [w]) for w in before)
                and all(held(second, [w]) > held(first, [w]) for w in after)
                and held(first, before) >= .5*sum(w['end']-w['start'] for w in before)
                and held(second, after) >= .5*sum(w['end']-w['start'] for w in after)):
            cuts.append(j)
    if len(cuts) != 1:
        return
    # Audio between the label change and the word break belongs to neither voice.
    one = max(first['start'], cue['start']), min(b, words[cuts[0]-1]['end'])
    two = max(c, words[cuts[0]]['start']), min(second['end'], cue['end'])
    if min(one[1]-one[0], two[1]-two[0]) < .45:
        return

    def distance(t):
        return max(t['start']-cue['end'], cue['start']-t['end'])

    def clean(t, slack=0.):
        return (t.get('speaker') == second['speaker'] and t['end']-t['start'] >= .8 and 0 <= distance(t) <= 5
                and window[0]-slack <= t['start'] and t['end'] <= window[2]+slack
                and not any(o is not t and o['start'] < t['end'] and o['end'] > t['start'] for o in turns)
                and not any(o['start'] < t['end'] and o['end'] > t['start']
                            and any(o.get(k) for k in ('overlap_intervals', 'overlapped', 'turn_overlap',
                                                       'nonverbal', 'singing')) for o in cues))
    # Only the nearest one is tried. Searching for a turn that agrees is not evidence.
    nearby = min((t for t in turns if clean(t)), key=distance, default=None)
    if nearby is None:
        return
    values = [_number(pitch(*one)), _number(pitch(*two))]
    # A single measured side cannot rule out a jump, so it is still refused below.
    if values == [None, None]:
        # A turn at the analysis edge can round just past it. Only the audio
        # inside the analysis and closest to the line is compared.
        before, after = [min((t for t in turns if clean(t, .05) and (t['end'] <= cue['start']) == earlier),
                             key=distance, default=None) for earlier in (True, False)]
        if before and after and _surrounded_reply(
                compare, one, two, (max(before['start'], window[0], before['end']-3), before['end']),
                (after['start'], min(after['end'], window[2], after['start']+3))):
            return cuts[0]
        return
    if not all(v and 60 <= v <= 420 for v in values) or abs(12*math.log2(values[0]/values[1])) >= 5:
        return
    context =nearby['start'], min(nearby['end'], nearby['start']+3)
    for x, y, low, high in ((one, two, -.999, .10), (one, context, -.999, .16), (two, context, .50, 1.001)):
        (left, a), (b, right) = sorted((x, y))
        score = _number(compare(left, a, b, right))
        if score is None or not low <= score < high:
            return
    return cuts[0]


# An optional connective and preposition, a question word, and at most two more words.
_SHORT_QUESTION = re.compile(
    '(?:(?:а|и|но|ну|так|да) )?'
    '(?:(?:в|во|на|с|со|у|к|ко|о|об|от|из|за|по|до|для|без|про|через|под|над|перед) )?'
    '(?:кто|кого|кому|кем|ком|что|чего|чему|чем|где|куда|откуда|когда|почему|зачем|отчего|сколько|'
    'как(?:ой|ая|ое|ие|ого|ому|им|ом|ую|их|ими)?|чей|чья|чье|чьи)'
    r'(?: [а-я]+){0,2}\?[?!]*[»”"]?')


def _question_cut(words):
    """Where a short question follows the last comma of a statement, or None."""
    cut = next((j for j in range(len(words)-1, 2, -1) if words[j-1]['text'].strip().endswith(',')), None)
    if cut is None or any(re.search('[.!?…]', w['text']) for w in words[:cut]):
        return None
    question = ' '.join(w['text'].strip() for w in words[cut:]).lower().replace('ё', 'е')
    return cut if _SHORT_QUESTION.fullmatch(question) else None


def _question_break(cue, words, compare, turns, pitch, cues=()):
    """Separate a short question that ASR joined to another person's statement.

    One person can also ask this after a comma, so the wording only nominates
    the cut. The raw label must change there without overlap, the registers
    must differ, and both comparisons must find a different voice. A label
    that covers only part of the question needs a larger pitch difference.
    """
    if (not compare or not _untouched(cue, words) or cue.get('overlap_intervals')
            or any((w.get('probability') or 0) < .7 or w['start'] >= w['end'] for w in words)):
        return
    cut = _question_cut(words)
    if cut is None:
        return
    a, b, c, d = words[0]['start'], words[cut-1]['end'], words[cut]['start'], words[-1]['end']
    if (b-a < 1.2 or not .65 <= d-c <= 1.6 or not 0 <= c-b <= .6
            or any(o['id'] != cue['id'] and o['start'] < cue['end']-.05 and o['end'] > cue['start']+.05 for o in cues)):
        return
    near = [t for t in turns or () if t['start'] < cue['end'] and t['end'] > cue['start']]
    first = [t for t in near if t['end'] <= c+.06]
    second = [t for t in near if t['end'] > c+.06]
    names = [{t.get('speaker') for t in side} for side in (first, second)]
    if any(len(n) != 1 or None in n for n in names) or names[0] == names[1]:
        return
    # Recognized words often end late, so the label can change shortly before.
    stop, onset = max(t['end'] for t in first), min(t['start'] for t in second)
    if onset < max(stop, b-.25):
        return
    # The cue may begin before its first word only inside the first speaker's turn.
    if (not -.01 <= a-cue['start'] <= .25
            or a-cue['start'] > .01 and not any(t['start'] <= cue['start']+.05 and t['end'] >= a for t in first)):
        return

    def held(side, x, y):
        return sum(max(0, min(y, t['end'])-max(x, t['start'])) for t in side)
    reply = held(second, c, d)
    clear = reply >= .65*(d-c)
    if held(first, a, b) < .8*(b-a) or not clear and (reply < .3 or reply < .4*(d-c)):
        return
    # Audio under the other label belongs to neither comparison.
    left, b, c = max(a, b-3), min(b, onset), max(c, stop)
    if not _pitch_apart(pitch, left, b, c, d, 4 if clear else 5):
        return
    for inset in (0., .06):
        score = _number(compare(left+inset, b-inset, c+inset, d-inset))
        if score is None or not -.999 <= score < .22:
            return
    return cut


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
    # Two embeddings each. Rapid and very short lines are limited separately,
    # so neither can use up the other's checks.
    # Lines left when a busy window runs out stay intact.
    probes, short_probes = iter(range(16)), iter(range(16))
    def rapid_compare(*spans):
        return compare(*spans) if next(probes, None) is not None else None
    def short_compare(*spans):
        return compare(*spans) if next(short_probes, None) is not None else None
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
        handoff = question = None
        if (window and not prior and not window_cut and cue['id'] not in blocked
                and render_start <= cue['start'] and cue['end'] <= window[1]):
            handoff = _speaker_break(cue, words, compare, turns, pitch, cues, rapid_compare, window, short_compare)
            if handoff is None and russian:
                handoff = question = _question_break(cue, words, compare, turns, pitch, cues)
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
                or any(w['start'] >= w['end'] and not (handoff and w['start'] == w['end'] and not _voiced(w))
                       for w in words)
                or any(a['end'] > b['start'] for a, b in zip(words, words[1:]))
                # _question_break has already checked any lead-in before the first word.
                or not question and abs(words[0]['start'] - cue['start']) > .01 or abs(words[-1]['end'] - cue['end']) > .01
                or min(words[cut-1]['end'] - cue['start'], cue['end'] - words[cut]['start']) < .35
                or not reproduced):
            result.append(cue)
            continue
        for part in (words[:cut], words[cut:]):
            a, b = part[0]['start'], part[-1]['end']
            if question and part[0] is words[0]:
                a = cue['start']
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
