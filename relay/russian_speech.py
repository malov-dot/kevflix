"""Russian speech recognition with GigaAM-v4 (ai-sage, MIT), used by relay.language.LanguageTools for Russian only.

Whisper Turbo wrote casual Russian without punctuation, invented "Субтитры сделал DimaTorzok" in quiet scenes and misheard names;
every later step (sentence cuts, translation, speakers) inherited that. GigaAM is a Russian model (6.0 % word errors over its
nine public test sets, Whisper large-v3 16.0 %), writes sentences with punctuation, does not invent text in silence, and is
small enough for the processor: about 2.5 s for a 36 s window, no graphics memory.

settings russian_asr_model: its folder ("" or absent = off, Whisper does Russian as before); russian_asr_device: "cpu" (default)
or "cuda". The two small packages it needs (omegaconf, hydra-core) are looked up in <folder>-deps when not installed.
"""
from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path

RATE = 16000
PIECE_SECONDS = 22.0          # the model takes at most 30 s at once: speech regions are joined up to this length
CUT_SEARCH_SECONDS = 7.0         # a cut is looked for in this last part of a piece
PAD_SECONDS = .20
SENTENCE_GAP_SECONDS = 1.20   # silence that ends a line even in the middle of a sentence
SENTENCE_MAX_SECONDS = 14.0
WORD_PROBABILITY = .90        # the model reports no word confidence; the later checks need a neutral, clear value
WORD_SECONDS, LETTER_SECONDS = .12, .07
LETTER_TAIL_SECONDS = .30      # a word may ring on this long after its last letter was recognized
_END = re.compile(r'[.!?…]["»)]*$')
_lock = threading.Lock()


def configured(settings):
    data = getattr(settings, 'data', settings)
    folder = str(data.get('russian_asr_model') or '').strip()
    return folder if folder and (Path(folder) / 'model.safetensors').is_file() else ''


def quiet_cuts(samples):
    """[(start, end)] covering ALL of the sound in pieces of at most PIECE_SECONDS, cut at the quietest moment near the limit."""
    import numpy as np
    size, limit, width = len(samples), int(PIECE_SECONDS * RATE), int(.3 * RATE)
    out, start = [], 0
    while size - start > limit:
        low = start + int((PIECE_SECONDS - CUT_SEARCH_SECONDS) * RATE)
        loudness = np.convolve(np.asarray(samples[low:start + limit], dtype=np.float64) ** 2, np.ones(width) / width, 'valid')
        cut = low + int(loudness.argmin()) + width // 2
        out.append((start, cut))
        start = cut
    return out + [(start, size)]


def speech_regions(samples):
    """[(start, end)] in seconds where the speech detector hears a voice."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return [(r['start'] / RATE, r['end'] / RATE) for r in get_speech_timestamps(samples, VadOptions(
        threshold=.35, min_silence_duration_ms=250, speech_pad_ms=120))]


def without_strays(segments, regions):
    """Drop a single word ('Угу.') heard where the detector finds no voice at all: that is music or noise. Longer sentences stay."""
    return [s for s in segments if len(s['words']) > 1 or any(a < s['end'] and s['start'] < b for a, b in regions)]


def sentences(words):
    """Recognizer segments (the shape LanguageTools.speech returns) from timed words: one per sentence."""
    result, group = [], []

    def close():
        if group:
            text = ' '.join(w['text'].strip() for w in group)
            result.append({'start': group[0]['start'], 'end': group[-1]['end'], 'text': text, 'log_probability': -.15,
                           'no_speech_probability': .02, 'words': [dict(w) for w in group]})
            group.clear()
    for word in words:
        if group and (word['start'] - group[-1]['end'] >= SENTENCE_GAP_SECONDS
                      or word['end'] - group[0]['start'] > SENTENCE_MAX_SECONDS):
            close()
        group.append(word)
        if _END.search(word['text']):
            close()
    close()
    return result


def letters_end(pieces, frames, shift):
    """End of a word in seconds from its recognized pieces. The model writes a comma or full stop only when the next word begins:
    timed by that mark a word lasted up to 12 s, the pause after it vanished and two sentences became one line."""
    end = (frames[-1] + 1) * shift
    heard = [f for text, f in zip(pieces, frames) if any(c.isalnum() for c in text)]
    return min(end, (heard[-1] + 1) * shift + LETTER_TAIL_SECONDS) if heard else end


def spoken_lengths(words):
    """A word the model recognized in one step lasted .04 s ("Да.") and its line was refused as uncertain: every word lasts at least as
    long as its letters take to say, never past the start of the next word."""
    for word, following in zip(words, words[1:] + [None]):
        least = word['start'] + WORD_SECONDS + LETTER_SECONDS * sum(c.isalnum() for c in word['text'])
        if following is not None:
            least = min(least, following['start'])
        word['end'] = round(max(word['end'], least), 3)
    return words


def use_letter_times(module):
    """Have the model's own word builder end each word at its letters (its files stay as they are)."""
    original = module.frames_to_words
    if getattr(original, 'letter_times', False):
        return

    def frames_to_words(tokenizer, token_ids, token_frames, frame_shift):
        words, groups, pieces, frames = original(tokenizer, token_ids, token_frames, frame_shift), [], [], []

        def commit():
            if ''.join(pieces).strip():
                groups.append((list(pieces), list(frames)))
            pieces.clear()
            frames.clear()
        for token_id, frame in zip(token_ids, token_frames):          # the same grouping as the original
            char = tokenizer.id_to_str(token_id)
            if char.startswith('\u2581'):
                commit()
                char = char[1:]
            elif char == ' ':
                commit()
                continue
            pieces.append(char)
            frames.append(frame)
        commit()
        if len(groups) == len(words):
            for word, (parts, at) in zip(words, groups):
                word.end = letters_end(parts, at, frame_shift)
        return words
    frames_to_words.letter_times = True
    module.frames_to_words = frames_to_words


class RussianRecognizer:
    def __init__(self, folder, device='cpu', threads=4):
        self.folder, self.device, self.threads, self.model = str(folder), str(device or 'cpu'), int(threads), None

    def load(self):
        with _lock:
            if self.model is not None:
                return self.model
            for path in (self.folder + '-deps', self.folder):
                if os.path.isdir(path) and path not in sys.path:
                    sys.path.append(path)
            import modeling_gigaam
            from modeling_gigaam import GigaAMModel
            use_letter_times(modeling_gigaam)
            options = {'fp16_encoder': True} if self.device.startswith('cuda') else {}
            self.model = GigaAMModel.from_pretrained(self.folder, device=self.device, local_files_only=True, **options).eval()
            return self.model

    def words(self, samples, offset=0., *, spoken_numbers=False):
        """Timed words of one piece (at most 30 s). spoken_numbers: numbers as words (the model's plain transcript)."""
        import torch
        model = self.load()
        core = getattr(model, 'model', model)
        with _lock, torch.inference_mode():
            before = torch.get_num_threads()
            if not self.device.startswith('cuda'):
                torch.set_num_threads(max(self.threads, 1))
            try:
                wav = torch.from_numpy(samples)[None]
                size = torch.tensor([wav.shape[-1]])
                device = next(core.parameters()).device
                encoded, lengths = core.forward(wav.to(device), size.to(device), None)
                found = core._decode(encoded, lengths, size.to(device), True)
            finally:
                if not self.device.startswith('cuda'):
                    torch.set_num_threads(before)
        _, words = found['raw' if spoken_numbers and 'raw' in found else 'e2e' if 'e2e' in found else next(iter(found))][0]
        return [{'start': round(float(w.start) + offset, 3), 'end': round(max(float(w.end), float(w.start) + .04) + offset, 3),
                 'text': ' ' + str(w.text).strip(), 'probability': WORD_PROBABILITY} for w in words or [] if str(w.text).strip()]

    def speech(self, wav, *, vad=True, spoken_numbers=False):
        """(segments, info) in the shape of LanguageTools.speech for a Russian mono 16 kHz file."""
        import numpy as np
        import soundfile as sf
        samples, rate = sf.read(str(wav), dtype='float32', always_2d=True)
        samples = np.ascontiguousarray(samples.mean(axis=1), dtype=np.float32)
        if rate != RATE:
            from scipy.signal import resample_poly
            samples = resample_poly(samples, RATE, rate).astype('float32')
        # Everything is read. Cutting by the speech detector first lost quiet lines and left broken word ends (2026-12-23).
        words = []
        for a, b in quiet_cuts(samples):
            if b - a >= .12 * RATE:
                words += self.words(samples[a:b], a / RATE, spoken_numbers=spoken_numbers)
        limit = len(samples) / RATE
        for word in spoken_lengths(words):
            word['end'] = min(word['end'], max(limit, word['start'] + .04))
        found = sentences(words)
        if vad and any(len(x['words']) == 1 for x in found):
            found = without_strays(found, speech_regions(samples))
        return found, {'language': 'ru', 'probability': 1.0}
