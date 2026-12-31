"""Say a 24-hour clock time the way English is spoken: "exactly at 17:00" -> "exactly at five p.m."

The voice reads "17:00" as "seventeen o'clock", which is wrong English and fails the readback on every seed. Only a
time that the Russian line and its checked translation both write as the same HH:MM, each after a word that introduces
a time of day, is respelled. Scores, durations, citations, codes and hours that may be meant on a 12-hour clock keep
their digits. One doubtful time leaves the whole line as it was.
"""
from __future__ import annotations
from collections import Counter
import re
from .language import words

VERSION = 'spoken-clock-v1'

_COLON = re.compile(r'[0-9]+(?::[0-9]+)+')
_CLOCK = re.compile(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]')
# Part of something longer: a code, a date and time stamp, a range, a decimal.
_JOINED_BEFORE = re.compile(r'[\w./#№+-]\Z')
_JOINED_AFTER = re.compile(r'\w|[%/°]|-\w|\s?[-–—]\s?[0-9]|[.,:][0-9]')

_RU_BEFORE = re.compile(r'(?<!\w)(?:в|ровно|к|до|после|с|около|примерно|сейчас|уже|время|времени|часах)'
                        r'\s*[,:–—-]?\s*\Z', re.I)
_EN_BEFORE = re.compile(r"(?<!\w)(?:at|exactly|precisely|by|until|till|after|before|around|about|approximately|from|to|since|"
                        r"is|it['’]s|already|now|time|says|reads|shows)\s*[,:–—-]?\s*\Z", re.I)
_RU_UNIT = re.compile(r'\s+(?:минут|минуты|минуте|минутах|мин|секунд\w*|сек)\b', re.I)
_EN_UNIT = re.compile(r"[\s,]*(?:(?:hours?|hrs?|o['’]?clock|noon|midnight|minutes?|mins?|seconds?|secs?|at night|"
                      r"in the (?:morning|afternoon|evening))\b|[ap]\.?\s?m\b)", re.I)
_RU_OTHER = re.compile(r'\b(?:сч[её]т\w*|выигра\w*|проигра\w*|дов[её]л\w*|таймер\w*|тайм-?код\w*|секундомер\w*|хронометраж\w*|'
                       r'длительност\w*|продолжительност\w*|дл[ия]тся|(?:на|в) (?:видео|записи|ролике)|'
                       r'глав[аеуы]|стих[аеу]?|псал\w*|евангели\w*|коран\w*|сур[аеуы]|код\w*|соотношени\w*|пропорци\w*|'
                       r'масштаб\w*)\b', re.I)
_EN_OTHER = re.compile(r"\b(?:scor(?:e|es|ed|ing)|timer|stopwatch|time ?codes?|timestamps?|duration|lasts|lasted|chapter|verse|"
                       r"psalms?|gospel|quran|surah|codes?|ratio)\b|\b[ap]\.\s?m\b|[0-9]\s*[ap]m\b|\bo['’]clock\b", re.I)

# The hours each Russian part of the day can follow: "12:00 ночи" is midnight on a 12-hour clock.
_PARTS = {'утра': range(4, 12), 'дня': range(12, 18), 'вечера': range(16, 24), 'ночи': (22, 23, 0, 1, 2, 3, 4)}
_RU_PART = re.compile(r'(?:\s+час(?:ов|а)?)?\s+(утра|дня|вечера|ночи)\b', re.I)
_RU_EVENING = re.compile(r'\bвечер', re.I)
_RU_NIGHT = re.compile(r'\b(?:пол)?ноч', re.I)

_NAMES = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
          'seventeen eighteen nineteen').split()
_TENS = {2: 'twenty', 3: 'thirty', 4: 'forty', 5: 'fifty'}


def _parts(clock):
    """(12-hour name, minute words, 'a' or 'p') of an HH:MM time."""
    hour, minute = map(int, clock.split(':'))
    if minute < 10:
        spoken = 'oh ' + _NAMES[minute] if minute else ''
    elif minute < 20:
        spoken = _NAMES[minute]
    else:
        spoken = _TENS[minute // 10] + ('-' + _NAMES[minute % 10] if minute % 10 else '')
    return _NAMES[hour % 12 or 12], spoken, 'a' if hour < 12 else 'p'


def spell(clock):
    """'17:00' -> 'five p.m.', '00:30' -> 'twelve thirty a.m.', '12:00' -> 'noon', '00:00' -> 'midnight'."""
    if clock in ('00:00', '12:00'):
        return 'midnight' if clock == '00:00' else 'noon'
    hour, minute, half = _parts(clock)
    return ' '.join(x for x in (hour, minute, half + '.m.') if x)


def _times(text):
    """Every colon number of the text, or [] when one of them is not a separate two-digit 24-hour time."""
    found = list(_COLON.finditer(text))
    for m in found:
        if (not _CLOCK.fullmatch(m[0]) or _JOINED_BEFORE.search(text[:m.start()])
                or _JOINED_AFTER.match(text, m.end())):
            return []
    return found


def _settled(match, source, certain):
    """Whether this time of the source can only be meant on the 24-hour clock."""
    if not _RU_BEFORE.search(source[:match.start()]) or _RU_UNIT.match(source, match.end()):
        return False
    hour = int(match[0][:2])
    part = _RU_PART.match(source, match.end())
    if part and hour not in _PARTS[part[1].lower()]:
        return False
    if 1 <= hour <= 12 and _RU_EVENING.search(source):
        return False
    if 10 <= hour <= 12:
        # Written the same on both clocks: the line itself has to settle it.
        return not _RU_NIGHT.search(source) and (bool(part) or certain)
    return True


def convert(source, english):
    """(English with its times spelled out, [{'source', 'spoken'}]), or None when any of them is in doubt."""
    source, english = str(source or ''), str(english or '')
    theirs, ours = _times(source), _times(english)
    if not theirs or Counter(m[0] for m in theirs) != Counter(m[0] for m in ours):
        return None
    if _RU_OTHER.search(source) or _EN_OTHER.search(english):
        return None
    certain = any(not 10 <= int(m[0][:2]) <= 12 for m in theirs)
    if not all(_settled(m, source, certain) for m in theirs):
        return None
    if any(not _EN_BEFORE.search(english[:m.start()]) or _EN_UNIT.match(english, m.end()) for m in ours):
        return None
    spoken, last = '', 0
    for m in ours:
        form = spell(m[0])
        if form.endswith('.') and english.startswith('.', m.end()):
            form = form[:-1]      # one period closes both "p.m." and the sentence
        spoken += english[last:m.start()] + form
        last = m.end()
    return spoken + english[last:], [{'source': m[0], 'spoken': spell(m[0])} for m in ours]


def speak(sources, rows):
    """Respell the checked translations of Russian lines in place. Each changed row keeps the translation it had under
    'spoken_clock'. Returns these records by line id."""
    records = {}
    for row in rows:
        source = sources[row['id']]
        found = convert(source['text'], row['english']) if source.get('language') in ('ru', 'rus') else None
        if found:
            record = {'version': VERSION, 'translated': row['english'], 'times': found[1]}
            row.update(english=found[0], spoken_clock=record)
            records[row['id']] = record
    return records


def translated(cue):
    """The translation as the translator wrote it, for comparison with another answer of the translator."""
    return (cue.get('spoken_clock') or {}).get('translated') or cue['english']


def shorter(cue, english):
    """A checked shorter translation of the cue with its times spelled the same way, or None when they cannot be."""
    if not cue.get('spoken_clock') or not english:
        return english
    found = convert(cue['text'], english)
    return found[0] if found else None


def as_spoken(heard, record):
    """The readback with the recognizer's spelling of exactly these times ("5pm", "5:00 p.m.") written as they were sent
    to the voice. Another hour, minute or half of the day, or a missing one, stays as it was heard."""
    for time in (record or {}).get('times') or ():
        if time['spoken'] in ('noon', 'midnight'):
            continue
        hour, minute, half = _parts(time['source'])
        number, digits = _NAMES.index(hour), time['source'][3:]
        spelled = r'[\s-]+' + r'[\s-]+'.join(re.split(r'[\s-]', minute))
        minutes = rf'(?:[:. ]{digits}|{spelled})' if minute else r'(?:[:.]00)?'
        heard = re.sub(rf'(?<![\w:])(?<!\d[.,-])(?<!ty-)(?:{number}|{hour}){minutes}\s*{half}\.?\s?m\b\.?',
                       time['spoken'], heard, flags=re.I)
    return heard


def _count(text, form):
    tokens, form = words(text), words(form)
    return sum(tokens[i:i+len(form)] == form for i in range(len(tokens)))


def changes(english, heard, record):
    """['clock_changed'] when a respelled time is not heard whole. A lost or wrong a.m./p.m. is neither a number nor a
    negation, and too short for the check of the last words. `heard` is the result of as_spoken."""
    forms = {time['spoken'] for time in (record or {}).get('times') or ()}
    return ['clock_changed'] if any(_count(english, form) != _count(heard, form) for form in forms) else []
