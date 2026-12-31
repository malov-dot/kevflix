"""Hy-MT3-7B (Tencent, Apache-2.0): the dedicated translation model of the movie path, read from its Q8_0 GGUF file.

Used through the same translator object as Qwen3-8B (relay.language.Qwen3Translator): settings translation_engine "qwen3" with a
translation_llm_model folder that holds this model (config.json of type hunyuan_v1_dense, its tokenizer files and one *.gguf).
Qwen3-8B translated spoken Russian word by word ("Here's love", "Jeez!" for the name Zhenya); this model is made for translation,
takes the surrounding conversation as background, and tolerates recognizer mistakes.

The 8-bit weights are used exactly as stored (int8 codes and one float16 scale per 32 weights): nothing is quantized at start, so the
load reads 8.7 GB instead of 16.4 GB. Nothing here imports torch or reads weights until a model is built.
"""
from __future__ import annotations

import json
import re
import struct
import threading
from os.path import commonprefix
from pathlib import Path

MODEL_TYPE = 'hunyuan_v1_dense'
BASIS = 'hy-mt3-7b-q8-to-English'
_BLOCK = 32
_TYPES = {0: ('F32', 4), 1: ('F16', 2), 8: ('Q8_0', None), 30: ('BF16', 2)}
_SCALARS = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
_LAYER = {'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj',
          'attn_q_norm': 'self_attn.query_layernorm', 'attn_k_norm': 'self_attn.key_layernorm', 'attn_norm': 'input_layernorm',
          'ffn_norm': 'post_attention_layernorm', 'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj'}


def _config(model_dir):
    try:
        value = json.loads((Path(model_dir) / 'config.json').read_text(encoding='utf-8-sig'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def weights_file(model_dir):
    files = sorted(Path(model_dir).glob('*.gguf'))
    return files[0] if len(files) == 1 else None


def is_model(model_dir):
    return bool(str(model_dir or '').strip()) and Path(model_dir).is_dir() and _config(model_dir).get('model_type') == MODEL_TYPE


def read_index(path):
    """{tensor name: (type, shape as torch sees it, absolute offset, bytes)} of a GGUF v3 file; the metadata is skipped."""
    with open(path, 'rb') as f:
        def take(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def text():
            return f.read(take('<Q')).decode('utf-8', 'replace')

        def skip(kind):
            if kind == 8:
                f.seek(take('<Q'), 1)
            elif kind == 9:
                inner, count = take('<I'), take('<Q')
                if inner in _SCALARS:
                    f.seek(count * struct.calcsize(_SCALARS[inner]), 1)
                else:
                    for _ in range(count):
                        skip(inner)
            else:
                return take(_SCALARS[kind])
        if f.read(4) != b'GGUF' or take('<I') != 3:
            raise ValueError('not a GGUF version 3 file')
        tensors, pairs, alignment, rows = take('<Q'), take('<Q'), 32, []
        for _ in range(pairs):
            name = text()
            value = skip(take('<I'))
            if name == 'general.alignment' and value:
                alignment = int(value)
        for _ in range(tensors):
            name = text()
            shape = tuple(reversed([take('<Q') for _ in range(take('<I'))]))
            rows.append((name, take('<I'), shape, take('<Q')))
        base = (f.tell() + alignment - 1) // alignment * alignment
    size, index = Path(path).stat().st_size, {}
    for name, kind, shape, offset in rows:
        if kind not in _TYPES:
            raise ValueError('tensor %s has unsupported GGUF type %d (the Q8_0 file is required)' % (name, kind))
        label, width = _TYPES[kind]
        count = 1
        for n in shape:
            count *= n
        nbytes = count // _BLOCK * 34 if width is None else count * width
        if base + offset + nbytes > size:
            raise ValueError('the GGUF file is truncated at %s' % name)
        index[name] = (label, shape, base + offset, nbytes)
    return index


def short_batch_fits(config, count, width, *, reserved_rows, reserved_width, new_tokens):
    """Fit short dialogue in the existing lease. Bound prefill and decode separately.
    Allow up to four rows, reserving the full output length for every row, including
    padded positions. Leave 10 percent spare on each of the two variable terms.
    """
    if reserved_rows != 2 or not 2 < count <= 4 or not 0 < width <= reserved_width:
        return False
    try:
        hidden, inter, layers, vocab, heads, dim = (
            int(getattr(config, k)) for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers',
                                              'vocab_size', 'num_key_value_heads', 'head_dim'))
    except (TypeError, ValueError, AttributeError):
        return False
    if min(hidden, inter, layers, vocab, heads, dim) <= 0:
        return False
    kv = 4 * layers * heads * dim
    def terms(n, w):
        return (n * (w * (kv + (4 * inter + 4 * hidden) * 2) + vocab * 8),
                n * ((w + new_tokens) * kv + vocab * 8))
    return all(10 * used <= 9 * limit for used, limit in
               zip(terms(count, width), terms(reserved_rows, reserved_width)))


def report(model_dir, *, batch, input_tokens, new_tokens, overhead_tokens):
    """Static check and memory estimate, in the shape of relay.language.qwen3_model_report. No model library, no weights read."""
    path, problems = Path(model_dir), []
    result = {'ok': False, 'problems': problems, 'path': str(path), 'shard_files': [], 'weights_bytes': 0, 'footprint_mib': None,
              'quantization': 'int8'}
    config, file = _config(path), weights_file(path)
    for name in ('tokenizer.json', 'tokenizer_config.json', 'generation_config.json'):
        if not (path / name).is_file():
            problems.append('%s is missing' % name)
    if file is None:
        problems.append('exactly one .gguf weights file is required')
        return result
    result['shard_files'].append(file.name)
    result['weights_bytes'] = file.stat().st_size
    try:
        index = read_index(file)
        hidden, inter, layers, vocab = (int(config[k]) for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers', 'vocab_size'))
        heads, head_dim = int(config['num_key_value_heads']), int(config['head_dim'])
        missing = [n for n in expected_names(layers) if n not in index]
        if missing:
            problems.append('the weights file lacks %s' % ', '.join(missing[:3]))
        resident = sum(nbytes for _, _, _, nbytes in index.values())
        rows = input_tokens + overhead_tokens
        kv = 2 * layers * heads * head_dim * 2
        runtime = (max(batch * (rows + new_tokens) * kv, batch * rows * (kv + (4 * inter + 4 * hidden) * 2))
                   + inter * hidden * 4 + batch * vocab * 8)
    except (KeyError, TypeError, ValueError, OSError, struct.error) as error:
        problems.append('unusable model files (%s: %s)' % (type(error).__name__, error))
        return result
    mib = 1 << 20
    weights_mib, headroom_mib = -(-resident // mib), -(-runtime // mib)
    result.update(resident_weights_bytes=resident, footprint_mib=weights_mib + headroom_mib,
                  budget={'resident_weights_bytes': resident, 'headroom_bytes': runtime, 'resident_mib': weights_mib, 'headroom_mib': headroom_mib,
                          'footprint_mib': weights_mib + headroom_mib, 'batch_rows': batch, 'prompt_tokens': rows, 'new_tokens': new_tokens})
    result['ok'] = not problems
    return result


def expected_names(layers):
    return ['token_embd.weight', 'output_norm.weight'] + ['blk.%d.%s.weight' % (n, k) for n in range(layers) for k in _LAYER]


def _module_name(name):
    if name == 'token_embd.weight':
        return 'embed_tokens'
    if name == 'output_norm.weight':
        return 'norm'
    _, layer, kind, _ = name.split('.')
    return 'layers.%s.%s' % (layer, _LAYER[kind])


_Q8 = None
_LOCK = threading.Lock()


def _q8_linear():
    global _Q8
    with _LOCK:
        if _Q8 is None:
            import torch
            import torch.nn.functional as functional

            class Q8Linear(torch.nn.Module):
                """nn.Linear without bias whose weight stays 8-bit: int8 codes and one float16 scale per 32 columns, as stored.
                forward() rebuilds this one matrix in the activation type for the call and frees it."""

                def __init__(self, rows, columns, device=None):
                    super().__init__()
                    self.in_features, self.out_features = int(columns), int(rows)
                    self.register_buffer('codes', torch.empty((rows, columns // _BLOCK, _BLOCK), dtype=torch.int8, device=device))
                    self.register_buffer('scales', torch.empty((rows, columns // _BLOCK, 1), dtype=torch.float16, device=device))

                def load(self, raw):
                    """raw: uint8 tensor of the stored blocks (float16 scale, then 32 int8 codes, 34 bytes each)."""
                    raw = raw.view(self.out_features, self.in_features // _BLOCK, 34)
                    self.scales.copy_(raw[..., :2].contiguous().view(torch.float16))
                    self.codes.copy_(raw[..., 2:].contiguous().view(torch.int8))

                def weight_as(self, dtype):
                    return (self.codes * self.scales).to(dtype).view(self.out_features, self.in_features)

                def forward(self, x):
                    return functional.linear(x, self.weight_as(x.dtype))

            _Q8 = Q8Linear
    return _Q8


def stored(file, index):
    """(name, uint8 array) of every tensor in file order, each read by itself with plain reads. Never a memory map: its pages
    count as this program's memory, and the whole 8.7 GB file is above the bound at which the lease guard ends the worker."""
    import numpy as np
    with open(file, 'rb') as handle:
        for name, (_, _, offset, nbytes) in sorted(index.items(), key=lambda item: item[1][2]):
            handle.seek(offset)
            data = np.empty(nbytes, dtype=np.uint8)
            if handle.readinto(data) != nbytes:
                raise ValueError('%s ends inside %s' % (file, name))
            yield name, data


def build(model_dir, device):
    """HunYuanDenseV1ForCausalLM on `device`: bf16 activations, embeddings and norms; the large matrices 8-bit as stored."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
    path, file = Path(model_dir), weights_file(model_dir)
    index, config = read_index(file), AutoConfig.from_pretrained(str(path), local_files_only=True)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    linear = _q8_linear()
    for name, (kind, shape, _, _) in index.items():
        if kind == 'Q8_0':
            parent, leaf = _module_name(name).rsplit('.', 1)
            setattr(model.model.get_submodule(parent), leaf, linear(*shape, device='meta'))
    model.to_empty(device=device)
    model.tie_weights()
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config, device=device)
    floats, filled = {'F32': torch.float32, 'F16': torch.float16, 'BF16': torch.bfloat16}, set()
    with torch.no_grad():
        for name, data in stored(file, index):
            kind, shape = index[name][:2]
            target = model.model.get_submodule(_module_name(name))
            raw = torch.from_numpy(data).to(device)
            if kind == 'Q8_0':
                target.load(raw)
            else:
                value = raw.view(floats[kind]).view(shape)
                if tuple(target.weight.shape) != tuple(shape):
                    raise ValueError('%s is %s, the model needs %s' % (name, shape, tuple(target.weight.shape)))
                target.weight.copy_(value)
            filled.add(name)
            del raw
    left = [n for n in expected_names(config.num_hidden_layers) if n not in filled]
    if left or any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise ValueError('the model was not completely filled (%s)' % ', '.join(left[:3]))
    model.generation_config = GenerationConfig(eos_token_id=config.eos_token_id, pad_token_id=config.pad_token_id, bos_token_id=config.bos_token_id)
    model.eval()
    model.requires_grad_(False)
    return model


def rules_first(text):
    """message() with the same words in another order: what never changes comes first, so a server that keeps the start of its
    last prompt reads only the new part (relay/processor_translate.py)."""
    background, rest = text.split('\n\n[Source Text]\n', 1)
    source, tasks = rest.rsplit('\n\n[Translation Tasks]\n', 1)
    tasks = [line.split('. ', 1)[1] for line in tasks.split('\n')]
    # A single row can have direction, question and length instructions.
    # Preserve them all, keeping only the actual budget after the source.
    length = ''
    if tasks[-2].startswith(('Use at least ', 'Use between ', 'It has to be said quickly:')):
        length = '\n\n[Length]\n' + tasks.pop(-2)
    always = '\n'.join('%d. %s' % (i, task) for i, task in enumerate(tasks, 1))
    return '[Translation Tasks]\n%s\n\n%s\n\n[Source Text]\n%s%s' % (
        always, background, source, length)


def explicit_complement(text):
    """Short attitude + explicit subject and predicate, distinct from an elliptical reply."""
    return re.fullmatch(
        r'(?:(?:я|мы)\s+)?(?:надеюсь|надеемся|думаю|думаем|считаю|считаем|полагаю|полагаем|верю|верим)'
        r',\s*(?:что\s+)?((я|мы|ты|вы|они|он|она)\s+[а-яё-]{3,}(?:\s+[а-яё-]+){0,5})[.!]?', text, re.I)


def prospective_role(text):
    return re.search(r'\b(?:невеста|жених|помолвлен[аы]?)\b', text, re.I)


# "На ты" at the end of a phrase or before a word that goes with it. "На, ты возьми" without its comma stays out.
_ADDRESS = re.compile(
    r'(?<!\bиду )(?<!\bидём )(?<!\bидем )\bна\s+[«"„“]?(?:ты|вы)(?:[»"”“]|(?=\s*(?:[,.!?…;:—–]|$)'
    r'|\s+(?:со?|и|или|уже|давай(?:те)?|будем|перей\w+|переш\w+|переход\w+|обращ\w+|разговар\w+|можно|лучше)\b))'
    r'|\bвыка(?:ть|й(?:те)?|ю|ешь|ет|ем|ете|ют|л[аи]?)\b', re.I)
# "Тыкать" is also "to poke": require a person, no object after it and nothing to poke with or into.
_FAMILIAR = r'тыка(?:ть|й(?:те)?|ю|ешь|ет|ем|ете|ют|л[аи]?)'
_TO_WHOM = r'(?:мне|нам|тебе|вам|ему|ей|им)'
_FAMILIARITY = re.compile(r'\b(?:%s\s+(?:не\s+)?%s|%s\s+%s)(?=\s*(?:[,.!?…;:—–]|$))' % (
    _TO_WHOM, _FAMILIAR, _FAMILIAR, _TO_WHOM), re.I)
_POKING = re.compile(r'\b(?:во?|под|сюда|туда|эт\w+|пальц\w*|палк\w*|нос\w*)\b', re.I)


def address_forms(text):
    """The speaker talks about saying "ты" or "вы". Merely using either word does not count."""
    return bool(_ADDRESS.search(text) or _FAMILIARITY.search(text) and not _POKING.search(text))


# Neighbours that share letters through grammar, counting or chance: "друг друга", "после последнего", "пять пятьдесят".
_ORDINARY = re.compile(
    r'(?:эт|котор|как|так|сам|сво|тво|наш|ваш|теб|себ|мое|одн|кажд|перв|двадцат|тридцат|пят|шест|сем[иь]|восем|девят|десят'
    r'|бы[лт]|буд|мож)[а-я]*|друг|просто|после|против|хоть|лишь|ведь|давай'
    # Pronouns and adverbs built on one particle are not derived from each other: "никто никогда", "всем всего".
    r'|ник(?:то|ого|ому|ем|огда|уда|ак[а-я]*)|нич(?:то|его|ему|ем|ей|ь[а-я]+)|нек(?:то|ого|ому|ем|огда|уда|отор[а-я]*)'
    r'|вс(?:его|ему|ем|еми|ех|ей|егда|юду|як[а-я]*)|пото(?:м|му)')
_PREFIX = re.compile(r'^(?:пере|при|про|пре|под|раз|рас|вы(?!ка)|за|на|до|по|от|об|из|ис)')
# What may stand between a verb and the noun made from it: a short modal, particles, a preposition.
_LINK = (r'(?:можно|нельзя|надо|нужно|пора|мог(?:у|ут|л[аио])?|мож(?:ешь|ет|ем|ете)|буд(?:у|ут|ешь|ет|ем|ете)'
         r'|хо(?:чу|чешь|чет|тим|тите|тят)|не|ни|же|ли|бы|уж|вот|ведь|только|лишь|хоть'
         r'|во?|на|за|под|над|со?|ко?|об?|от|из|у|по|до|для|без|через|про|при)')
# A verb form, then its whole stem again with the suffix of a doer or a tool. Verb endings that a noun can share
# ("лесу", "школа") are left out, and the noun has to come second: "писатель не может писать" is ordinary.
_DERIVATION = re.compile(
    r'(?<![А-Яа-я])(?i:([а-я]{3,})(?:(?:[ыио]ва|ну?|[аяеиоу])?(?:т[ьи]|[еи]шь|[еи]те?|[уюая]т)'
    r'|(?:[ыио]ва|ну|[аяеиоу])л[аои]?|[аяе](?:ю|ем|й|йте)|нем)(?:ся|сь)?)'
    r'(?=(?:\s+%s){0,3}\s+(?=[а-я])(?i:\1)[аяеиоу]?(?:тел|льщик|льник|щик|чик|ник|лк|ач|ун|е?ц)'
    r'(?:ь|[аяуюеиыо]|[ое]м|[ое]й|ов|[ая]ми?|[ая]х)?(?![А-Яа-я]))' % _LINK)


def shared_root(text):
    """Two different neighbouring words of one root, as in set phrases and wordplay. A word repeated for emphasis is not one.
    A verb and the doer or tool named after it also count across a short modal, particles and a preposition."""
    for match in _DERIVATION.finditer(text.replace('ё', 'е').replace('Ё', 'Е')):
        # "Задать можно задачу" shares little more than a verb prefix.
        if len(_PREFIX.sub('', match[1].lower())) >= 3:
            return True
    # A capital on the second word means a name: "Иван Иванович".
    for match in re.finditer(r'(?<![А-Яа-яЁё])([А-ЯЁа-яё]{4,})(?=(?:\s+|-)([а-яё]{4,})(?![А-Яа-яЁё]))', text):
        first, second = (word.lower().replace('ё', 'е') for word in match.groups())
        if (first == second or _ORDINARY.fullmatch(first) or _ORDINARY.fullmatch(second)
                or first.endswith('ым') and second.endswith('о')):  # "давным-давно" is emphasis too
            continue
        common = commonprefix((first, second))
        # "Посмотрел посмеялся" shares little more than a verb prefix.
        root = _PREFIX.sub('', common)
        if len(root) >= 3 and len(common) * 5 >= min(len(first), len(second)) * 3:
            return True
    return False


def message(text, language, words=None, fuller=None, topic='', before='', after='', note=''):
    """The user message for one line: the conversation around it as background, then what a dub needs.
    note: one line on what was wrong with the previous answer (russian.RETRY_NOTES)."""
    russian = language in ('ru', 'rus', 'Russian')
    first_person = russian and re.fullmatch(r'(?:я|мы)\s+[^,;.:—–!?]+[.!]?', text, re.I)
    # A standalone shout immediately before a reply can override the reply's
    # grammatical person. Remove just that shout, keeping earlier references.
    if first_person and before:
        before = re.sub(r'(?:^|(?<=[.!?])\s+)(?:—\s*)?[а-яё-]+!+\s*$', '', before, flags=re.I).rstrip()
    background = ['Spoken dialogue transcribed by ear. A word can be misheard. Use the surrounding conversation to resolve sound-alikes.']
    if topic:
        background.append('Situation: %s.' % topic)
    if before:
        background.append('Just before: ' + before)
    question = russian and '?' in text
    if after and not question:
        background.append('Just after: ' + after)
    tasks = ['Write natural spoken English for a voice actor. Match the register and emotion. Use English equivalents for idioms and terms of affection.',
             'Keep every sentence and reply, including questions, exclamations, negatives, names, numbers, family relationships, who is a man or a woman and who does what to whom. '
             'Use contractions. Omit only stutters and empty fillers. Do not add information.']
    if russian:
        tasks[0] = ('Use concise, grammatical spoken English that fits the same time. Keep tone, formality, speaker, intent and tense. '
                    'Translate slang and idioms by meaning. Recognize game names, titles and spoken letters in context. '
                    'Keep short replies short. Never include another speaker’s words from context. '
                    'Never write out the name of a punctuation mark unless the speaker says it.')
        if first_person:
            tasks.append('Keep the explicit first-person subject and its action. The speaker is making a statement, not giving an order.')
        if before and re.match(r'^[А-ЯЁ][а-яё-]+\s*[—–:]\s+[а-яё-]+\s+\S', text):
            # A transcribed dash may separate a vocative from a comment
            # on the previous turn. It can also introduce a real definition.
            tasks.append('Use the preceding turn to decide whether the opening name is the subject or the listener. '
                         'If addressing the listener, set the name off with a comma and keep the topic of the previous speaker distinct.')
        elif re.search(r'[а-яё]\s*[-–—]\s*это\b', text, re.I):
            tasks.append('The dash before "это" may be a real dash or only a pause. Judge by the sense and the nearby lines: words that '
                         'address someone stay an address, and words for what is being described stay the subject.')
        if fuller and not words and explicit_complement(text):
            tasks.append('Say what the speaker hopes or believes. Keep the subject and action of the following clause even in a short line.')
        if prospective_role(text):
            tasks.append('Distinguish marriageable age, an engagement and an actual marriage. Preserve the relationship status given.')
        if address_forms(text):
            tasks.append('The speaker is discussing the familiar and the polite Russian "you", which sound the same in English. Express what '
                         'the choice means between these people, such as closeness, respect or distance, and what the speaker wants. '
                         'Never present it as a change of the word "you".')
        if shared_root(text):
            tasks.append('Two neighbouring words share a root. If they form a set phrase or wordplay, give its sense in natural English '
                         'instead of repeating a word or inventing a noun from the verb. If they are meant literally, translate them plainly.')
        if words:
            tasks.append('Shorten by rephrasing. Keep necessary articles and possessives.')
    if russian and re.search(
            r'\b(?:вам|тебе|ему|ей|им)\b',text,re.I) and re.search(
            r'\b(?:предлож|предлаг|подар|переда|показа|покаж|прин[её]с|отда|дава|отправ|помо)[а-яё]*|\b(?:дай|дам|дал)\b',text,re.I):
        tasks.append('Preserve the direction of the action. Keep the giver or helper and the recipient distinct. '
                     'Keep the object and any additional item mentioned.')
    if question:
        if not any(p in text.rstrip('?!') for p in '.?!'):
            tasks[1] = tasks[1].replace('sentence and reply', 'sentence')
        tasks.append('Translate each question as an English question ending in a question mark. Never answer it. Preserve who asks whom.')
        if len(text.split()) >= 10 and re.search(r'[,;:.!—]\s', text):
            tasks.append('Translate the opening statement as well as the question. Keep its actions, counts and negation.')
    if note:
        tasks.append(note)       # before the length: rules_first() looks for that one next to last
    if words and fuller:
        tasks.append('Use between %d and %d words.' % (min(words, fuller), max(words, fuller)))
    elif words:
        tasks.append('It has to be said quickly: use at most %d words, without losing the point.' % words)
    elif fuller:
        tasks.append('Use at least %d words, if that stays natural.' % fuller)
    tasks.append('Translate only the [Source Text] into English, taking the background information into consideration. Output only the translation.')
    return '[Background Information]\n%s\n\n[Source Text]\n%s\n\n[Translation Tasks]\n%s' % (
        '\n'.join(background), text, '\n'.join('%d. %s' % (i, t) for i, t in enumerate(tasks, 1)))
