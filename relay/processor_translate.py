"""Hy-MT3 on the processor, for the time the card belongs to Sem (relay/app_runtime/processor_lease.py).

ProcessorTranslator lives in the analysis worker. That worker may not open a network connection, not even to this computer, so
the llama.cpp server (MIT, ggml-org) is started and asked by a small helper: `python processor_translate.py`, JSON lines on
stdin/stdout. The helper ends its server when its input closes. Several lines are translated at once, and the instructions come
first in every prompt: the server keeps them and only reads what is new."""
import contextlib
import itertools
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

AT_ONCE = 6                                          # lines the server works on at once: a window's lines take SHARED of them,
SHARED = 4                                           # the rest stay free for a line that is being voiced right now
CONTEXT = 1536                                       # tokens for one line: prompt (at most ~1,200) and answer
BASIS = 'HyMT3-7B-gguf-processor'
LAYOUT = 'rules-first-v1'
READY_S, LINE_S = 180.0, 90.0
FLAGS = 0x08000000 | 0x00004000                      # no window, below normal priority


def threads():
    return max(4, min(16, (os.cpu_count() or 8) - 4))


def helper(server, model):
    """The helper process: starts the server on a free local port with a private key, then answers requests as they come, side by side."""
    from concurrent.futures import ThreadPoolExecutor
    import secrets
    import socket
    import time
    import urllib.request
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    key = secrets.token_hex(16)
    count = str(threads())
    child = subprocess.Popen([server, '-m', model, '--host', '127.0.0.1', '--port', str(port), '-t', count, '-tb', count,
                              '-c', str(CONTEXT * AT_ONCE), '-np', str(AT_ONCE), '-ngl', '0', '--no-webui'],
                             env=dict(os.environ, LLAMA_API_KEY=key, CUDA_VISIBLE_DEVICES=''),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=FLAGS if os.name == 'nt' else 0)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ask(path, body=None, timeout=5.0):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path), data,
                                         {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
        with opener.open(request, timeout=timeout) as reply:
            return json.loads(reply.read())

    def line(prompt, maximum):
        try:
            found = ask('/completion', {'prompt': prompt, 'n_predict': maximum, 'temperature': 0, 'top_k': 1,
                                        'cache_prompt': True}, LINE_S)
            return {'text': found['content'], 'complete': found.get('stop_type') != 'limit'}
        except Exception as error:  # noqa: BLE001 -- this line alone reports it
            return {'error': '%s: %s' % (type(error).__name__, error)}

    writing, shared = threading.Lock(), ThreadPoolExecutor(SHARED)

    def send(value):
        with writing:
            sys.stdout.write(json.dumps(value) + '\n')
            sys.stdout.flush()

    def answer(message):
        prompts, maximum = message['prompts'], int(message['maximum'])
        if len(prompts) > 1:
            lines = list(shared.map(lambda p: line(p, maximum), prompts))
        else:                                        # a shorter wording for the line being voiced: it does not wait for a window
            lines = [line(p, maximum) for p in prompts]
        send({'id': message['id'], 'lines': lines})
    try:
        end = time.monotonic() + READY_S
        while True:
            if child.poll() is not None:
                send({'fatal': 'the translation server ended with code %s' % child.returncode})
                return 1
            try:
                ask('/health', timeout=1.0)
                break
            except Exception:  # noqa: BLE001 -- still loading
                if time.monotonic() > end:
                    send({'fatal': 'the translation server did not get ready'})
                    return 1
                time.sleep(.2)
        send({'ready': True, 'threads': int(count), 'at_once': AT_ONCE})
        with ThreadPoolExecutor(8) as requests:
            for raw in sys.stdin:
                requests.submit(answer, json.loads(raw))
        return 0
    finally:
        child.kill()
        child.wait(10)


class Server:
    """The helper as the analysis worker sees it. Requests may overlap; each gets its own answer."""

    def __init__(self, server, model):
        self.process = subprocess.Popen([sys.executable, '-I', '-B', str(Path(__file__).resolve()), str(server), str(model)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                        encoding='utf-8', creationflags=FLAGS if os.name == 'nt' else 0)
        self._writing, self._waiting, self._ids, self._ended = threading.Lock(), {}, itertools.count(1), False
        try:
            self.info = self._read()
        except BaseException:
            self.close()
            raise
        threading.Thread(target=self._collect, daemon=True).start()

    def _read(self):
        found = json.loads(self.process.stdout.readline() or '{"fatal": "the translation helper ended"}')
        if 'fatal' in found:
            raise RuntimeError(found['fatal'])
        return found

    def _collect(self):
        try:
            while True:
                found = self._read()
                self._waiting.pop(found['id']).put(found['lines'])
        except Exception:  # noqa: BLE001 -- the helper is gone: every open request is told
            with self._writing:
                self._ended = True
                for box in self._waiting.values():
                    box.put(None)

    def ask(self, prompts, maximum):
        box = queue.Queue()
        with self._writing:
            if self._ended:
                raise RuntimeError('the translation helper ended')
            number = next(self._ids)
            self._waiting[number] = box
            self.process.stdin.write(json.dumps({'id': number, 'prompts': prompts, 'maximum': maximum}) + '\n')
            self.process.stdin.flush()
        lines = box.get()
        if lines is None:
            raise RuntimeError('the translation helper ended')
        return lines

    def alive(self):
        return self.process.poll() is None

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(8)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait(5)


def translator(folder, server, model, *, start=Server):
    """A Qwen3Translator whose model is the processor's server; checks, limits and answers are the same code."""
    from . import hymt, language, russian

    class ProcessorTranslator(language.Qwen3Translator):
        def __init__(self):
            self.model_dir, self.device_name, self.quantization = str(folder), 'cpu', 'none'
            self.hymt, self.max_input = True, language.HYMT_MAX_INPUT_TOKENS
            self.batch, self.parked = 64, False       # the helper decides how many lines run at once
            # Requests may overlap: the next window's lines and a shorter wording for a line being voiced. Only loading is guarded.
            self._lock, self._loading = contextlib.nullcontext(), threading.Lock()
            self.tokenizer = self.model = self.state = None
            self.eos_ids = set()

        def load(self):
            with self._loading:
                if self.model is not None and self.model.alive():
                    return
                try:
                    if self.tokenizer is None:
                        from transformers import AutoTokenizer
                        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
                    self.model = start(server, model)
                except Exception as error:
                    self.model = None
                    raise language.backend_fault('translation_load', error, 'cpu') from error
                self.state = {'backend': 'llama.cpp', 'compute_type': Path(model).stem, 'device': 'cpu', **self.model.info}

        def _message(self, text, code, words, fuller=None, topic='', before='', after=''):
            return hymt.rules_first(super()._message(text, code, words, fuller, topic, before, after))

        def _generate(self, items):
            prompts = [self.tokenizer.apply_chat_template([{'role': 'user', 'content': self._message(text, code, words, *rest)}],
                                                          tokenize=False, add_generation_prompt=True)
                       for text, code, words, *rest in items]
            outcomes = []
            for item, found in zip(items, self.model.ask(prompts, language.QWEN3_MAX_NEW_TOKENS)):
                english = language.clean_translation(found.get('text') or '')
                reason = russian.problem(item[0], english) if english and item[1] == 'ru' else None
                if found.get('error'):
                    outcomes.append(language.backend_fault('translation', RuntimeError(found['error']), 'cpu'))
                elif not found.get('complete'):
                    outcomes.append(language.MovieContentFallback('translation_truncated', 'The translation did not finish'))
                elif not english:
                    outcomes.append(language.MovieContentFallback('translation_empty', 'Translation returned no English text'))
                elif reason:
                    outcomes.append(language.MovieContentFallback('translation_unfaithful', reason))
                else:
                    outcomes.append((english, BASIS))
            return outcomes

        def park_for_recognition(self, park):
            pass                                     # nothing of it is on the card

        @staticmethod
        def _release_cache():
            pass

        def close(self):
            if self.model is not None:
                self.model.close()
                self.model = None

    return ProcessorTranslator()


if __name__ == '__main__':
    sys.exit(helper(*sys.argv[1:3]))
