"""One optional, bounded review of Russian translations before timing and synthesis."""
import re

from . import russian
from .movie_faults import MovieConfigurationError, MovieContentFallback
from .nonverbal import translation_artifact_reason

MAX_RECHECKS = 3


def _numeric_repair(source, english):
    """A single explicit identifier or calendar year, never a unit conversion, list or range."""
    if len(re.findall(r'\d+', source)) != 1 or len(re.findall(r'\d+', english)) != 1:
        return None
    for ru, en in ((r'\b(?:в|с|до)\s+([12]\d{3})\s+год(?:у|а)\b', r'\b(?:in|since|until|before)\s+([12]\d{3})\b'),
                   (r'(?:\bномер\b|№)\s*(\d{2,8})\b', r'(?:\bnumber\b(?: is)?|\bno\.|#)\s*(\d{2,8})\b')):
        wanted, found = re.search(ru, source, re.I), re.search(en, english, re.I)
        if wanted and found and wanted[1] != found[1]:
            return 'changed_number', (english[:found.start(1)] + wanted[1] + english[found.end(1):],)


def _polarity_repair(source, english):
    """Require the same subject and modal, with nothing changed except its missing negative."""
    match = re.fullmatch(r'(я не могу|мы не можем|я не буду|мы не будем)\s+([а-яё -]+)[.!]?', source, re.I)
    if not match or re.search(r'\b(?:не|ни|ли|только|просто|иначе)\b', match[2], re.I):
        return None
    subject, _, verb = match[1].lower().split()
    modal = 'can' if verb.startswith('мо') else 'will'
    pronoun = 'I' if subject == 'я' else 'We'
    prefix = pronoun + ' ' + modal + ' '
    if not english.startswith(prefix):
        return None
    tail = english[len(prefix):]
    if not re.fullmatch(r"[A-Za-z’' -]+[.!]?", tail) or re.search(
            r"\b(?:not|never|no|nothing|hardly|barely|only|without|neither|nor)\b|n['’]t\b", tail, re.I):
        return None
    forms = ('cannot', "can't", 'can not') if modal == 'can' else ('will not', "won't")
    return 'lost_modal_negative', tuple(pronoun + ' ' + form + ' ' + tail for form in forms)


def _echo_repair(request, english, neighbours):
    """A complete second sentence copied from an adjacent, distinct spoken line."""
    text = request['text']
    if not re.fullmatch(r'[^.!?…:;]+[.!?]', text):
        return None
    parts = re.split(r'(?<=[.!?])\s+', english)
    if len(parts) != 2 or parts[0] == parts[1]:
        return None
    for side, other, index in neighbours:
        if not other or not request.get(side):
            continue
        source, spoken = other
        if not (len(spoken.split()) >= 3 and spoken == parts[index] and spoken.endswith(('.', '!', '?'))):
            continue
        if (source not in request[side] or source in text or text in source
                or not re.fullmatch(r'[^.!?…:;]+[.!?]', source)):
            continue
        # Do not "fix" speakers repeating each other, even with different punctuation.
        if set(re.findall(r'[а-яё]{3,}', source.lower())) & set(re.findall(r'[а-яё]{3,}', text.lower())):
            continue
        return 'neighbour_echo', (parts[1-index],)


def review(sources, translated_rows, translate):
    """Compare contextual translations with a single batch of distinct, isolated requests.

    The caller has already checked playable lead. A second answer only counts
    when it exactly confirms a specific correction, never just a paraphrase.
    Keep deltas in the audit and leave the spoken row schema unchanged.
    """
    requests, checks, adjacent = {}, [], {}
    for i, row in enumerate(translated_rows):
        source = sources.get(row['id'])
        if source and source.get('language') in ('ru', 'rus'):
            adjacent[i] = source['text'].strip(), row['english'].strip()
    # An isolated line already in the first batch must not be requested again.
    plain = {req['text'] for src in sources.values() if src.get('language') in ('ru', 'rus')
             for req in [russian.request(src)] if not any(req.get(k) for k in ('before', 'after', 'context'))}
    for i, (text, english) in adjacent.items():
        row = translated_rows[i]
        request = russian.request(sources[row['id']])
        if request['text'] in plain or not re.search('[а-яё]', text, re.I):
            continue
        evidence = (_numeric_repair(text, english) or _polarity_repair(text, english)
                    or _echo_repair(request, english, [('before', adjacent.get(i-1), 0),
                                                       ('after', adjacent.get(i+1), 1)]))
        if not evidence:
            continue
        key = request['text']
        if key not in requests and len(requests) >= MAX_RECHECKS:
            continue
        requests[key] = russian.alone(request)
        checks.append((row, key, evidence))
    if not requests:
        return []
    answers = list(translate(list(requests.values())))
    # Verify the entire RPC before changing any row, including a late cancellation.
    for answer in answers:
        if isinstance(answer, BaseException) and not isinstance(answer, MovieContentFallback):
            raise answer
    if len(answers) != len(requests):
        raise MovieConfigurationError('translation_batch_mismatch', 'Incomplete dialogue review batch')
    for answer in answers:
        if isinstance(answer, MovieContentFallback):
            continue
        if not (isinstance(answer, tuple) and len(answer) == 2 and all(isinstance(x, str) for x in answer)):
            raise MovieConfigurationError('translation_row_invalid', 'Malformed dialogue review result')
    results = dict(zip(requests, answers))
    audit = []
    for row, key, (reason, expected) in checks:
        answer = results[key]
        candidate = None if isinstance(answer, MovieContentFallback) else answer[0].strip()
        accepted = bool(candidate and candidate.replace('’', "'") in [s.replace('’', "'") for s in expected]
                        and answer[1] and answer[1] != 'already-English'
                        and not translation_artifact_reason(candidate, key) and not russian.problem(key, candidate)
                        and not russian.says_more(key, candidate) and ('?' not in key or '?' in candidate))
        outcome = answer.fault_code if isinstance(answer, MovieContentFallback) else (
            'confirmed' if accepted else 'unconfirmed')
        audit.append(dict(id=row['id'], reason=reason, original=row['english'], candidate=candidate,
                          adopted=accepted, outcome=outcome))
        if accepted:
            row.update(english=candidate, translation=answer[1])
    return audit
