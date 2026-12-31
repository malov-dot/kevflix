"""One optional, bounded review of Russian translations before timing and synthesis."""
import re

from . import hymt, russian
from .movie_faults import MovieConfigurationError, MovieContentFallback
from .nonverbal import translation_artifact_reason

MAX_RECHECKS = 3


def _setup(source):
    """A substantial statement followed by one question in the same cue."""
    if not source.endswith('?') or source.count('?') != 1 or len(source.split()) < 10:
        return
    for boundary in re.finditer(r'[,;:.!—]\s+', source):
        head, tail = source[:boundary.start()].strip(), source[boundary.end():]
        if len(head.split()) >= 6 and len(tail.split()) >= 3:
            return head, tail


_ORDINALS = dict(zip('first second third fourth fifth sixth seventh eighth ninth tenth'.split(),
                     'one two three four five six seven eight nine ten'.split()))


def _counts(text):
    # "the fourth time" and "four times" should agree.
    text = re.sub(r'\b(\d+)(?:st|nd|rd|th)\b', r'\1', text.lower())
    return re.sub(r'\b[a-z]+\b', lambda m: _ORDINALS.get(m[0], m[0]), text)


def _participants(tail, english=None):
    speakers = {'мы': r'we|us', 'я': 'i|me', 'ты': 'you', 'вы': 'you',
                'он': 'he|him', 'она': 'she|her', 'они': 'they|them'}
    return {word for word in re.findall('[а-яё]+', tail.lower()) if word in speakers
            and (english is None or re.search(r'\b(?:' + speakers[word] + r')\b', english, re.I))}


# Subject: (English subject, its other English forms, its other Russian forms).
_SUBJECTS = {
    'я': ('i|let me', 'me|my|mine|myself', r'мн(?:е|ой|ою)|меня|мо(?:й|я|е|и|ю|его|ему|ей|их|им|ими|ем)'),
    'мы': ('we|let[\'’]?s', 'us|our|ours|ourselves', r'нас|нами?|наш[а-я]*'),
    'ты': ('you', 'your|yours|yourself', r'теб[яе]|тобой|тво[а-я]+'),
    'вы': ('you', 'your|yours|yourself|yourselves', r'вас|вами?|ваш[а-я]*'),
    'он': ('he|it', 'him|his|its|this|that', r'н?е(?:го|му)|н?им|нем'),
    'она': ('she|it', 'her|hers|its|this|that', r'н?е[ей]'),
    'они': ('they', 'them|their|theirs|these|those', r'н?(?:их|им|ими)')}
_PRESENT = {'я': r'[а-я]+[ую](?:сь)?|[а-я]*дам', 'мы': r'[а-я]{2,}[еи]м(?:ся)?', 'ты': r'[а-я]+шь(?:ся)?',
            'вы': r'[а-я]+ете(?:сь)?', 'он': r'[а-я]{2,}[еи]т(?:ся)?|[а-я]*даст', 'она': r'[а-я]{2,}[еи]т(?:ся)?|[а-я]*даст',
            'они': r'[а-я]{2,}[уюая]т(?:ся)?'}
_PAST = r'[а-я]+(?:л(?:а|о|и)?|лся|л[аои]сь)|[а-я]*(?:мог|лег)'
# Without "я", only endings and common verbs that an object ("воду", "кружку") cannot share.
_FIRST_PERSON = (r'[а-я]{2,}(?:[ая]ю|ею|[ую]сь)|хочу|(?:по|с)?могу|буду|иду|приду|(?:вы|до|за|на|по|подо|у)йду'
                 r'|(?:вы|за|по|при|у)?еду|(?:подо)?жду|[а-я]*кажу|люблю')
_ORDER = r'[а-я]+(?:(?:й|(?<!ш)ь)(?:те|ся|тесь)?|и(?:те|сь|тесь)?)|(?:по|съ|до)?ешь(?:те)?'
# "У меня дома ещё есть": the owner is genitive, so no nominative subject or finite verb shows the clause.
_OWNERS = dict(меня='я', тебя='ты', него='он', нее='она', нас='мы', вас='вы', них='они')
# Owner: (English subject, its possessives). "Take it" does not account for "he".
_OWNS = {'я': ('i', 'my|mine'), 'ты': ('you', 'your|yours'), 'он': ('he', 'his'), 'она': ('she', 'her|hers'),
         'мы': ('we', 'our|ours'), 'вы': ('you', 'your|yours'), 'они': ('they', 'their|theirs')}
# After these words "есть" can mean "to eat", or the possession is negated.
_NOT_OWNED = (r'не|нет|нечего|нечем|некому|некогда|негде|можно|нельзя|надо|нужно|пора|хо(?:чу|чешь|чет|тим|тите|тят|чется|тел[аи]?)'
              r'|люб(?:лю|ишь|ит|им|ите|ят)|буд(?:у|ешь|ет|ем|ете|ут)|мо(?:гу|жешь|жет|жем|жете|гут)|прос(?:ит|ят)')
_POSSESSION = re.compile(r'у (' + '|'.join(_OWNERS) + r')(?: (?!(?:' + _NOT_OWNED + r')\b)[а-я]+){1,3} есть')
# English can imply the owner: "plenty left", "there's more", "lots at home".
_IMPLIED = re.compile(r"\b(?:plenty|got|there(?:['’]s| is| are))\b"
                      r'|^(?:still|lots|loads|tons|more|another|spare|extra|some|many|much|one more|a few|enough(?= ))\b')
_LEADS = set('и а но ну да не же вот так то уже сейчас потом тогда скоро сразу тоже только просто лучше сегодня завтра '
             'пожалуйста'.split())
_SUBORDINATE = set('что чтобы чтоб если когда пока хотя потому поскольку раз как где куда откуда зачем почему кто чем '
                   'будто словно'.split())
# "Садись, прошу тебя" is one request, and "думаю, он придёт" is one statement.
_ASIDES = set('прошу умоляю говорю сказал сказала говорил говорила думаю думаем считаю считаем полагаю полагаем надеюсь '
              'надеемся верю верим знаю знаем знаешь знаете вижу видишь видите слышу слышишь слышите понимаю понимаешь '
              'понимаете'.split())
_NOT_VERBS = set('ему нему кому тому этому почему потому сразу одну эту всю свою мою твою нашу вашу всем совсем этим '
                 'своим моим твоим нашим вашим если или опять здесь очень есть теперь хоть'.split())
_FILLERS = set('да нет ну эй ой ох ах вот так ладно хорошо пожалуйста yes no oh hey well ok okay please now'.split()) | {'come on'}


def _parts(text):
    """Distinct pieces of a line between its punctuation, without repeats and interjections."""
    pieces = (' '.join(re.findall(r"[\w'’-]+", piece)) for piece in
              re.split(r'[,;:.!?…—–]+|\b(?:and|but|then|because)\b', text.lower()))
    return [piece for piece in dict.fromkeys(pieces) if piece and piece not in _FILLERS]


def _clause(text):
    """(subject, tense) of an independent finite clause, from its word forms alone."""
    words = re.findall('[а-я]+', text.lower().replace('ё', 'е'))
    if 'не' not in words and _ASIDES.intersection(words) or any(w.startswith('котор') for w in words):
        return
    while words and words[0] in _LEADS:
        words.pop(0)
    if not words or words[0] in _SUBORDINATE:
        return
    owned = _POSSESSION.fullmatch(' '.join(words))
    if owned:
        return _OWNERS[owned[1]], 'has'
    verbs = [w for w in words if w not in _NOT_VERBS]
    subject = next((w for w in words if w in _SUBJECTS), None)
    if subject:
        for word in verbs:
            if word not in _SUBJECTS and re.fullmatch(_PAST, word):
                return subject, 'past'
            if word not in _SUBJECTS and re.fullmatch(_PRESENT[subject], word):
                return subject, 'present'
    elif re.fullmatch(_FIRST_PERSON, words[0]):
        return 'я', 'present'
    if words[0] in ('ты', 'вы'):
        words.pop(0)
    if words and words[0] in verbs and words[0] not in _SUBJECTS and re.fullmatch(_ORDER, words[0]):
        return 'order', 'order'


def _implies_possession(source, english):
    """Idiomatic wording can say that there is more without naming the owner."""
    if any(_IMPLIED.search(part) for part in _parts(english)):
        return True
    # "Turn left" is a direction when the Russian has one too.
    return bool(re.search(r'\bleft\b', english, re.I) and not re.search(r'\b(?:на|с|в)?лев', source, re.I))


def _missing_clause(source, english):
    """An independent clause with its own person or tense that left no trace in a short translation."""
    spoken = _parts(english)
    if len(spoken) >= len(_parts(source)) or len(english.split()) > len(source.split()) + 1:
        return
    clauses = [(piece.strip(), clause) for piece in re.findall(r'[^,;:.!?…—–]+[,;:.!?…—–]*', source)
               for clause in [_clause(piece)] if clause]
    for i, (piece, (subject, tense)) in reversed(list(enumerate(clauses))):
        # A possession clause is only checked itself. It says nothing about the person or tense of the rest.
        others = [other for j, other in enumerate(clauses) if j != i and other[1][1] != 'has']
        if subject == 'order' or not others:
            continue
        if tense == 'has' and (clauses[0][1][0] != 'order' or '?' in piece and '?' in english
                               or _implies_possession(source, english)):
            continue
        if any(other != subject for _, (other, _) in others):
            forms, oblique, russian_forms = _SUBJECTS[subject]
            if tense == 'has':
                forms, oblique = _OWNS[subject]
            # "Help me" does not account for "я" when another clause has its own "мне".
            rest = ' '.join(text for text, _ in others).lower().replace('ё', 'е')
            if not re.search(r'\b(?:' + russian_forms + r')\b', rest):
                forms += '|' + oblique
            missing = not re.search(r'\b(?:' + forms + r')\b', english, re.I)
        else:
            missing = len(spoken) < 2 and any(other != tense for _, (_, other) in others)
        if missing:
            return piece.rstrip(' ,;:.!?…—–') + ('?' if '?' in piece else '.')


_MONTHS = 'January February March April May June July August September October November December'.split()
_MONTH_DAYS = 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31
_DAY_WORDS = ('first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth '
              'fifteenth sixteenth seventeenth eighteenth nineteenth twentieth twenty-first twenty-second twenty-third '
              'twenty-fourth twenty-fifth twenty-sixth twenty-seventh twenty-eighth twenty-ninth thirtieth thirty-first').split()
_RU_MONTHS = 'января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split()
_RU_DAYS = dict(zip('перв втор трет четверт пят шест седьм восьм девят десят одиннадцат двенадцат тринадцат четырнадцат '
                    'пятнадцат шестнадцат семнадцат восемнадцат девятнадцат двадцат тридцат'.split(), [*range(1, 21), 30]))

# Any case of a month name, with or without a day.
_RU_MONTH = re.compile(r'\b(?:(?:январ|феврал|апрел|июн|июл|сентябр|октябр|ноябр|декабр)(?:ь|я|ю|е|ем)'
                       r'|(?:март|август)(?:а|у|е|ом)?|ма(?:й|я|ю|е|ем))\b')
# "5 мая", "5-го мая", "двадцать пятого мая". Not the end of "5-10 мая" or of a larger spoken number.
_RU_DATE = re.compile(
    r'(?<![\w.,:/–-])(?<!сорок )(?<!десят )(?<!девяносто )(?<! сто )(?<!сот )'
    r'(?:(\d{1,2})(?:-?(?:го|ого|е|ое|му|ому))?'
    r'|(?:(двадцать|тридцать)\s+)?(' + '|'.join(_RU_DAYS) + r')(?:о(?:е|го|му|м)|ым|ье(?:го|му|м)?|ьим))'
    r'\s+(' + '|'.join(_RU_MONTHS) + r')\b')
_DAY_NAMES = '|'.join(sorted(_DAY_WORDS, key=len, reverse=True)).replace('-', '[- ]')
# "March 5", "March the fifth", "5 March", "the 5th of March". The month keeps its capital: "may" and "march" are verbs.
_EN_DATE = re.compile(
    r'(?:(?<![\w.,:/$–-])(?i:(?P<before>\d{1,2}(?:st|nd|rd|th)?|(?:' + _DAY_NAMES + r')(?=\s+of\b))\s+(?:of\s+)?)'
    r'|\b(?P<article>[Aa]n?)\s+)?'
    r'\b(?P<month>' + '|'.join(_MONTHS) + r')\b'
    r'(?:\s+(?i:(?:the\s+)?(?P<after>\d{1,2}(?:st|nd|rd|th)?|' + _DAY_NAMES + r'))(?![\w:/%]|[.,–-]\d))?')


def _source_dates(source):
    """{day: month index}, only when every month named belongs to a valid date and no day has two months."""
    text = source.lower().replace('ё', 'е')
    matches = list(_RU_DATE.finditer(text))
    if len(matches) != len(_RU_MONTH.findall(text)):
        return {}
    dates = {}
    for match in matches:
        number, tens, word, name = match.groups()
        month = _RU_MONTHS.index(name)
        day = int(number) if number else _RU_DAYS[word]
        if tens:
            if day > 9:
                return {}
            day += 20 if tens == 'двадцать' else 30
        if not 1 <= day <= _MONTH_DAYS[month] or dates.setdefault(day, month) != month:
            return {}
    return dates


def _english_dates(english):
    """(match, day, month index) of each date. A month between two possible days is not one."""
    found = []
    for match in _EN_DATE.finditer(english):
        if bool(match['before']) == bool(match['after']):
            continue
        day = match['before'] or match['after']
        digits = re.match(r'\d+', day)
        found.append((match, int(digits[0]) if digits else _DAY_WORDS.index(day.lower().replace(' ', '-')) + 1,
                      _MONTHS.index(match['month'])))
    return found


def repair_months(source, english):
    """Restore the month of an explicit Russian date whose day was translated correctly. Everything else stays."""
    dates = _source_dates(source)
    found = _english_dates(english) if dates else []
    for match, day, month in reversed(found):
        wanted = dates.get(day)
        if wanted is None or wanted == month or any(d == day and m != month for _, d, m in found):
            continue
        name, start = _MONTHS[wanted], match.start('month')
        if match['article']:
            # "a March 5 flight" becomes "an April 5 flight".
            name = match['article'][0] + ('n ' if name[0] in 'AO' else ' ') + name
            start = match.start('article')
        english = english[:start] + name + english[match.end('month'):]
    return english


def repair_dates(sources, rows):
    """repair_months for the Russian rows, in place. Returns {id: wording before the repair}."""
    changed = {}
    for row in rows:
        source = sources.get(row['id'])
        if source and source.get('language') in ('ru', 'rus'):
            english = repair_months(source['text'], row['english'])
            if english != row['english']:
                changed[row['id']] = row['english']
                row['english'] = english
    return changed


def _loses_date(source, english, shorter):
    dates = _source_dates(source).items()
    kept = {(day, month) for _, day, month in _english_dates(shorter)}
    return any((day, month) in dates and (day, month) not in kept for _, day, month in _english_dates(english))


def drops_setup(source, english, shorter):
    """Prevent a timing rewrite from undoing a clause, role, date or question setup."""
    if _loses_date(source, english, shorter):
        return True
    # A double object can collapse into a noun compound. Require the same
    # verb stem and both nouns in order with both determiners stripped.
    for verb, recipient, item in re.findall(
            r'\b([a-z]{3,}) (?:my|your|our|his|her|their) ([a-z]+) an? ([a-z]+)\b', english.lower()):
        stem = re.sub(r'(?<=[a-z]{3})(?:ing|ed|es|s|e)$', '', verb)
        if re.search(r'\b' + stem + r'(?:ing|ed|es|s|e)? ' + recipient + ' ' + item + r'\b', shorter.lower()):
            return True
    # A promise shortened to the same transitive verb and its object alone
    # sounds like an order. Leave elliptical greetings and new wording alone.
    subject = re.match(r'^(я|мы)\s+[^,;.!?]+[.!]?$', source, re.I)
    if subject:
        who = 'i' if subject[1].lower() == 'я' else 'we'
        promise = re.search(r"\b" + who + r"(?:['’]ll| will) ([a-z]+) "
                            r"(it|them|him|her|this|that|these|those|the|your|my|our)\b", english, re.I)
        if promise and re.match(r'^(?:please )?' + promise[1] + ' ' + promise[2] + r'\b', shorter, re.I):
            return True
    if _ELLIPSIS.fullmatch(shorter) and hymt.explicit_complement(source):
        return True
    if _marriage_error(source, shorter) and not _marriage_error(source, english):
        return True
    if _missing_clause(source, shorter) and not _missing_clause(source, english):
        return True
    if _literal_wording(source, shorter) and not _literal_wording(source, english):
        return True
    parts = _setup(source)
    if not parts:
        return False
    from .verified_speech import critical_readback_changes
    _, tail = parts
    return (len(shorter.split()) * 5 <= len(english.split()) * 3
            or bool(_participants(tail, english) - _participants(tail, shorter))
            or 'number_changed' in critical_readback_changes(_counts(english), _counts(shorter)))


_ELLIPSIS = re.compile(r'((?:I|We) (?:hope|think|suppose|believe|guess)) so[.!]?', re.I)


def _marriage_error(source, english):
    """Only a simple status assertion. Mixed statuses, events and negatives are ambiguous."""
    role = hymt.prospective_role(source)
    if (not role or re.search(r'\b(?:не|нет|женат\w*|замуж\w*|женил\w*|свадьб\w*|брак\w*|муж|жена)\b', source, re.I)
            or not re.search(r"\b(?:is|are|'s|'re|’s|’re) (?:already |now )?married[.!]?$", english, re.I)):
        return
    # The second translation must agree word for word outside the status.
    if role[0].lower().startswith('помолвлен'):
        status = 'engaged'
    else:
        noun = 'bride' if role[0].lower() == 'невеста' else 'groom'
        status = rf'(?:a {noun}(?:-to-be)?|of marriageable age|old enough to marry)'
    return 'changed_relationship', re.compile(re.escape(english[:english.lower().rindex('married')])
                                              + status + r'[.!]?', re.I)


def _confirmed_complement(source, original, candidate, witness):
    """A separate translation of the complement must support the added action."""
    if isinstance(witness, MovieContentFallback) or not witness[1] or witness[1] == 'already-English':
        return False
    clause, subject = hymt.explicit_complement(source).groups()
    pronoun = {'я': 'i', 'мы': 'we', 'ты': 'you', 'вы': 'you', 'они': 'they', 'он': 'he', 'она': 'she'}[subject.lower()]
    lead = _ELLIPSIS.fullmatch(original)[1]
    rest = re.fullmatch(re.escape(lead) + r' (?:that )?(' + pronoun + r"\b[^.!?]+)[.!]?", candidate, re.I)
    separate = witness[0].strip()
    if (not rest or not re.match(pronoun + r'\b', separate, re.I)
            or translation_artifact_reason(separate, clause) or russian.problem(clause, separate)
            or russian.says_more(clause, separate)):
        return False
    from .verified_speech import critical_readback_changes
    if critical_readback_changes(separate, rest[1]):
        return False
    def content(line):
        # Keep word order and short objects (me, us, it). An auxiliary can
        # differ between a standalone prediction and an embedded clause.
        words = re.findall(r'\b[a-z]+\b', line.lower())[1:]
        if words and words[0] in ('will', 'll', 'can', 'would', 'could'):
            words = words[1:]
        return words
    expected = content(separate)
    return bool(expected and expected == content(rest[1]))


def _restored(source, original, candidate, witness):
    """Require independent evidence of missing content, beyond a longer answer."""
    if isinstance(witness, MovieContentFallback) or not witness[1] or witness[1] == 'already-English':
        return False
    head, tail = _setup(source)
    prefix = witness[0].strip()
    if (not prefix or '?' in prefix or translation_artifact_reason(prefix, head)
            or russian.problem(head, prefix) or russian.says_more(head, prefix)
            or not candidate.endswith('?') or candidate.count('?') != 1
            or len(candidate.split()) < max(len(original.split()) + 3, len(source.split()) * .7)
            or len(candidate.split()) > len(source.split()) * 1.6):
        return False
    from .verified_speech import critical_readback_changes
    if critical_readback_changes(_counts(prefix), _counts(candidate)):
        return False
    if re.search(r'\bне\b', head, re.I) and not re.search(r"\b(?:not|never|cannot)\b|n['’]t\b", prefix, re.I):
        return False
    # The final question must still refer to its explicit subject.
    if _participants(tail) - _participants(tail, candidate):
        return False
    def content(text):
        words = set(re.findall(r'\b[a-z]{4,}\b', _counts(text))) - {
            'this', 'that', 'these', 'those', 'they', 'then', 'when', 'what', 'where',
            'with', 'have', 'been', 'from', 'will', 'would', 'could', 'just', 'your', 'cannot'}
        return {re.sub(r'(?<=[a-z]{4})(?:ing|ed|s)$', '', word) for word in words}
    missing = content(prefix) - content(original)
    return len(missing & content(candidate)) >= max(2, len(missing) * .6)


_NOT = re.compile(r"\b(?:not|never|cannot)\b|n['’]t\b", re.I)
_LIGHT = set('a an the i me my we us our you your he him his she her it its they them their this that and to of at in on '
             'for with am is are was were be been do does did will would can could have has had not never cannot no just '
             'now too so please let'.split())


def _stem(word):
    # "sit" and "sitting", "come" and "coming" should agree.
    return re.sub(r'([a-z])\1$', r'\1', re.sub(r'(?<=[a-z]{2})(?:ing|ed|es|s|e)$', '', word))


def _content(text):
    words = set(re.findall('[a-z]+', re.sub(r"\b\w*n['’]t\b|['’]\w+", ' ', text.lower()))) - _LIGHT
    return {_stem(word) for word in words}


def _regained(source, clause, original, candidate, witness):
    """The fuller answer must keep the first one and add only what the lost clause says by itself."""
    if isinstance(witness, MovieContentFallback) or not witness[1] or witness[1] == 'already-English':
        return False
    separate = witness[0].strip()
    who, tense = _clause(clause)
    subject = r'\b(?:' + (_OWNS if tense == 'has' else _SUBJECTS)[who][0] + r')\b'
    if (not separate or translation_artifact_reason(separate, clause) or russian.problem(clause, separate)
            or russian.says_more(clause, separate) or _missing_clause(source, candidate)
            or not re.search(subject, separate, re.I) or not re.search(subject, candidate, re.I)
            or candidate.count('?') > source.count('?')
            or len(candidate.split()) > len(original.split()) + len(separate.split()) + 3):
        return False
    from .verified_speech import critical_readback_changes
    if 'number_changed' in critical_readback_changes(_counts(original + ' ' + separate), _counts(candidate)):
        return False
    if re.search(r'\bне\b', clause, re.I) and not _NOT.search(separate):
        return False
    first, added, parts = _content(original), _content(separate), _parts(candidate)
    own = ' '.join(part for part in parts if _content(part) & added)
    rest = ' '.join(part for part in parts if not _content(part) & added)
    missing = added - first
    return bool(missing and len(missing & _content(own)) >= len(missing) * .6
                and len(first & _content(candidate)) >= len(first) * .6
                and bool(_NOT.search(own)) == bool(_NOT.search(separate))
                and bool(_NOT.search(rest)) == bool(_NOT.search(original)))


# "Let's switch to you", "say 'you' to me". English has no second "you" to switch to.
_LITERAL_YOU = re.compile(
    r'''["“‘'«]you[,.!?]?["”’'»](?!\w)|\b(?:(?:switch(?:ed|ing)?|chang(?:e|ed|ing)|mov(?:e|ed|ing)|shift(?:ed|ing)?|go(?:ing)?'''
    r'''|us(?:e|ed|ing)|say(?:ing)?)(?: over)?(?: to| on)?|on) you(?=\s*(?:[.,;:!?…—–]|$))''', re.I)
# What the choice between "ты" and "вы" is about. Without any of it a new wording proves nothing.
_REGISTER = re.compile(
    r"\b(?:(?:in)?formal\w*|ceremon\w+|casual\w*|(?:un|over)?familiar\w*|first[- ]names?|(?:dis)?respect(?:ful\w*)?|(?:im)?polite\w*"
    r"|manners|friend\w*|distance|(?:that|so) close|closer|close enough|sir|ma['’]am)\b", re.I)


def _literal_agent(english):
    """The noun in "joke the joker": a verb right before the noun made from it. "The teacher teaches" is ordinary."""
    for verb, noun in re.findall(r'\b([a-z]{3,})[ -](?=(?:(?:an?|the|this|that|my|your|his|her|our|their) )?([a-z]{3,}[eo]rs?)\b)',
                                 english.lower()):
        if _stem(verb) == re.sub(r'([a-z])\1$', r'\1', re.sub('[eo]rs?$', '', noun)):
            return noun


def _literal_wording(source, english):
    """Wording that only makes sense in Russian. Both the line and its translation must show it."""
    if hymt.address_forms(source) and _LITERAL_YOU.search(english):
        return 'literal_address', None
    noun = _literal_agent(english) if hymt.shared_root(source) else None
    if noun:
        return 'literal_same_root', noun


def _reworded(reason, noun, source, original, candidate):
    """The new wording must replace the literal part and keep the rest of the line."""
    if _literal_wording(source, candidate) or drops_setup(source, original, candidate):
        return False
    was, now = (bool(russian._NEGATIVE.search(text)) for text in (original, candidate))
    if reason == 'literal_address':
        # "Let's not be so formal" may add a negative. None may be lost.
        if not _REGISTER.search(candidate) or was and not now:
            return False
    # A noun that comes back was meant literally: "teach the teachers".
    elif was != now or re.search(r'\b' + noun.rstrip('s') + r's?\b', candidate, re.I):
        return False
    from .verified_speech import critical_readback_changes
    if 'number_changed' in critical_readback_changes(_counts(original), _counts(candidate)):
        return False
    rest = _content(' '.join(piece for piece in re.split('[,;:.!?…—–]+', original)
                             if not _LITERAL_YOU.search(piece) and not _literal_agent(piece)))
    return (len(rest & _content(candidate)) >= len(rest) * .6
            and len(candidate.split()) * 2 >= len(original.split()))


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


def _confirmed(reason, expected, key, original, candidate, results):
    if reason == 'missing_setup':
        return _restored(key, original, candidate, results[expected])
    if reason == 'missing_complement':
        return _confirmed_complement(key, original, candidate, results[expected])
    if reason == 'missing_clause':
        return _regained(key, expected, original, candidate, results[expected])
    if reason == 'changed_relationship':
        return bool(expected.fullmatch(candidate))
    if reason in ('literal_address', 'literal_same_root'):
        return _reworded(reason, expected, key, original, candidate)
    return candidate.replace('’', "'") in [s.replace('’', "'") for s in expected]


def review(sources, translated_rows, translate):
    """Compare contextual translations with a single batch of distinct, isolated requests.

    The caller has already checked playable lead. A second answer only counts
    when it confirms a specific correction or independently corroborates a lost clause.
    Keep deltas in the audit and leave the spoken row schema unchanged.
    """
    requests, checks, adjacent, omissions = {}, [], {}, {}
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
        if not re.search('[а-яё]', text, re.I):
            continue
        lost = None
        if len(english.split()) * 5 <= len(text.split()) * 3 and english.endswith('?'):
            parts = _setup(text)
            if parts:
                lost = parts[0], 'missing_setup'
        if not lost and _ELLIPSIS.fullmatch(english):
            complement = hymt.explicit_complement(text)
            if complement:
                lost = complement[1], 'missing_complement'
        if not lost:
            clause = _missing_clause(text, english)
            if clause:
                lost = clause, 'missing_clause'
        if lost and lost[0] not in plain:
            omissions.setdefault(text, (request, *lost, []))[3].append(row)
        if request['text'] in plain:
            continue
        evidence = (_numeric_repair(text, english) or _polarity_repair(text, english)
                    or _marriage_error(text, english)
                    or _echo_repair(request, english, [('before', adjacent.get(i-1), 0),
                                                       ('after', adjacent.get(i+1), 1)])
                    or _literal_wording(text, english))
        if not evidence:
            continue
        key = request['text']
        if key not in requests and len(requests) >= MAX_RECHECKS:
            continue
        requests[key] = russian.alone(request)
        checks.append((row, key, evidence))
    # Exact repairs have first claim on the existing batch limit. A distinct
    # minimum length keeps this request useful even for an isolated first pass.
    for text, (request, head, reason, rows) in omissions.items():
        if len(requests) + 2 > MAX_RECHECKS or text in requests or head in requests:
            continue
        # A lost clause can be two words long. Never push a short line to pad.
        floor = len(rows[0]['english'].split()) + 2 if reason == 'missing_clause' else 5
        requests[text] = dict(russian.alone(request), min_words=max(floor, min(60, round(.8 * len(text.split())))))
        requests[head] = dict(text=head, language=request['language'])
        checks.extend((row, text, (reason, head)) for row in rows)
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
        accepted = bool(candidate
                        and answer[1] and answer[1] != 'already-English'
                        and not translation_artifact_reason(candidate, key) and not russian.problem(key, candidate)
                        and not russian.says_more(key, candidate) and ('?' not in key or '?' in candidate)
                        and _confirmed(reason, expected, key, row['english'], candidate, results))
        outcome = answer.fault_code if isinstance(answer, MovieContentFallback) else (
            'confirmed' if accepted else 'unconfirmed')
        audit.append(dict(id=row['id'], reason=reason, original=row['english'], candidate=candidate,
                          adopted=accepted, outcome=outcome))
        if accepted:
            row.update(english=candidate, translation=answer[1])
    return audit
