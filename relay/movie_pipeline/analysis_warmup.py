"""One-time warm-up of the analysis worker (relay.movie_pipeline). Runs inside the worker's own process.

The models themselves load in seconds; what made the first dub of a session slow was the first CALL of each step (CUDA and
cuDNN kernel set-up, the language-detector tables, the speaker pipeline's first batch, Qwen3's first generate): about 20 s of
speech analysis plus about 25 s of translation, paid by the first chunk while the TV showed "Preparing". The same calls on a
generated voice-like clip take about 7 s and leave the real first chunk about 1 s of analysis.

Nothing here is cached, counted or reported as analysis: each tool is called directly, below the worker's raw-inference
cache, so no row exists for the generated clip. Ordinary failures leave a step cold. Cancellation and resource
holds still reach the worker's guarded request handler.
"""
from __future__ import annotations

import time
import uuid

from relay.movie_faults import MovieCancelled, MovieResourceWait

SAMPLE_ROW = ('Esto es una prueba de una frase corta para el detector de idioma.', 'es')
CLIP_SECONDS = 10.0
RATE = 16000


def voice_like_clip(seconds=CLIP_SECONDS, rate=RATE):
    """A repeatable synthetic voice: gliding pitch, harmonics, a slow formant sweep and a 4 Hz syllable gate, plus faint noise."""
    import numpy as np
    t = np.arange(int(seconds * rate)) / rate
    pitch = 110 + 25 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / rate
    voice = sum(np.sin(h * phase) / h for h in range(1, 30))
    shape = 0.6 + 0.4 * np.sin(2 * np.pi * 3.3 * t)
    gate = np.sin(2 * np.pi * 4.0 * t) > -0.3
    noise = 0.01 * np.random.default_rng(1).standard_normal(len(t))
    return (0.25 * voice * shape * gate + noise).astype('float32')


def _step_failure(error):
    # LanguageTools can wrap a backend MemoryError as a configuration fault.
    for cause in (error, error.__cause__):
        if isinstance(cause, (MemoryError, MovieCancelled, MovieResourceWait)):
            raise cause
    return '%s: %s' % (type(error).__name__, str(error)[:160])


def run(worker, translation, io_dir, part='all'):
    """part 'first': only what the first window of a video marked Russian needs (its own recognizer, speakers, translator);
    'rest': the other models, run once no real request waits; 'all': everything (the language is not known).

    Warm every step the first real chunk uses. `worker` is the analysis child's worker object; `translation` also loads
    the translator and generates once. Returns {'seconds', 'steps': {name: seconds | 'skipped' | 'Type: message'}}."""
    import soundfile as sf
    started = time.perf_counter()
    steps = {}

    def step(name, call):
        begun = time.perf_counter()
        try:
            result = call()
            steps[name] = round(time.perf_counter() - begun, 2)
            return result
        except Exception as error:  # noqa: BLE001 - one cold step is not a failure of the worker
            steps[name] = _step_failure(error)

    # Only the serial window worker handles these futures. The background
    # loader takes no WAV and uses LanguageTools' normal single-instance lock.
    # Join at the existing idle warm-up, never in front of the first window.
    if part == 'rest' and getattr(worker, 'listener_load', None) is not None:
        pending, worker.listener_load = worker.listener_load, None
        step('listener_load_wait', pending.result)

    path = io_dir / ('warmup-%s.wav' % uuid.uuid4().hex)
    try:
        sf.write(str(path), voice_like_clip(), RATE, subtype='PCM_16')
        spans = [[0.0, 6.0], [6.0, 9.0]]
        language = worker.language
        if getattr(worker, 'generic', False):
            step('text_language', lambda: language.text_language(SAMPLE_ROW[0], None))     # only the older engine asks for it
            steps['speech'] = steps['language_id'] = steps['audio_events'] = steps['speakers'] = 'skipped'
        else:
            streaming = False
            if worker.speakers is not None and part != 'rest' and callable(getattr(worker.speakers, 'start_diart', None)):
                streaming = step('diart_start', worker.speakers.start_diart) is True
            if part in ('first', 'all') and language._russian_recognizer() is not None:
                step('russian', lambda: list(language.speech(str(path), 'ru', vad=False)))
            if part == 'rest' and callable(getattr(language, '_first_listener', None)) and language._first_listener() is not None:
                # Only what every line needs; the large recognizer would hold up the second window for 20 to 30 seconds.
                step('first_listener', lambda: language.speech(str(path), 'en', vad=False, beam_size=1, finished_line=True))
            elif part != 'first':
                step('speech', lambda: list(language.speech(str(path), None, vad=False, beam_size=5)))
                step('language_id', lambda: language.language_id(str(path), spans))
                if worker.audio_events is not None and worker.audio_events.available:
                    step('audio_events', lambda: worker.audio_events.classify_spans(str(path), spans))
                else:
                    steps['audio_events'] = 'skipped'
            # Streaming Diart is already loading in parallel. The offline
            # diarizer remains available on demand if the sidecar fails.
            if streaming:
                steps['speakers'] = 'diart-started'
            elif worker.speakers is not None and part != 'rest':
                from relay.speakers import diarize
                speakers = worker.speakers
                step('speakers', lambda: diarize(speakers.config, str(path), 0, pipeline=speakers.pipeline, device=speakers.device))
            else:
                steps['speakers'] = 'skipped'
        if translation and part != 'rest' and not getattr(worker, 'generic', False):
            pool = getattr(worker, 'listener_pool', None)
            if (part == 'first' and getattr(worker, 'device', None) == 'cuda' and pool is not None
                    and getattr(worker, 'listener_load', None) is None and language.first_listener is None):
                worker.listener_load = step('listener_submit', lambda: pool.submit(language._first_listener))
            step('translation', lambda: language.english_batch([SAMPLE_ROW]))
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    return {'seconds': round(time.perf_counter() - started, 2), 'steps': steps}
