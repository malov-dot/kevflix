"""Dub preparation on the processor while Sem is running.

Sem keeps her part of the card reserved for as long as she runs, so a reservation for separation, recognition, speakers and
translation is never free. Those four then run on the processor: this object stands in for the card reservation (same
interface, own Job and cancel event), asks nothing of her and touches no card memory. Voices are not prepared here; they go
through the shared E1 service. When she is closed the lease ends itself and the workers start again on the card.

Settings (both files must exist, otherwise the dub waits for the card as before):
  translation_cpu_server   llama-server executable
  translation_cpu_model    the translator as a GGUF file (Hy-MT3)
"""
import ctypes
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
import uuid

from . import winjob

log = logging.getLogger('kevflix.movie_lease')
SEM_MODE = 'processor'
HOLDERS = frozenset(('kevflix movie analysis', 'kevflix movie Demucs'))
GRACE_S = 1.0
PRESENCE_S = 3.0
GONE_CHECKS = 2


def ready(data):
    """The two files the processor route needs are configured and present."""
    values = [str(data.get(key) or '').strip() for key in ('translation_cpu_server', 'translation_cpu_model')]
    return all(values) and all(Path(value).is_file() for value in values)


class Preempted(RuntimeError):
    pass


Preempted.__name__ = 'LeasePreempted'               # the name every caller already treats as "the lease ended"


class ProcessorLease:
    device, sem_mode, budget_mib = 'cpu', SEM_MODE, None

    def __init__(self, lc, presence, *, holder, presence_s=PRESENCE_S):
        self.lc, self.presence, self.holder, self.presence_s = lc, presence, holder, float(presence_s)
        self.lease_id = 'cpu-' + uuid.uuid4().hex
        prefix = lc.OBJECT_PREFIX
        self.job_name, self.cancel_event_name = prefix + 'Job-' + self.lease_id, prefix + 'Cancel-' + self.lease_id
        self.kill_event_name = prefix + 'Kill-' + self.lease_id
        self.vram = SimpleNamespace(free_mib=None, total_mib=None)
        self.telemetry, self.children = {'adopted': 0}, []
        self.cancel_token = threading.Event()
        self._mutex, self._callbacks, self._event = threading.Lock(), [], None
        self._closed = threading.Event()
        self._cancel = lc._CreateEventW(None, True, False, self.cancel_event_name)
        if not lc._ok_handle(self._cancel):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            self._job = winjob.KillOnCloseJob(self.job_name)
        except BaseException:
            lc._CloseHandle(self._cancel)
            raise
        threading.Thread(target=self._watch, name='kevflix-processor-lease', daemon=True).start()

    preempted = property(lambda self: self._event is not None and self._event.reason != 'released')
    event = property(lambda self: self._event)

    def _watch(self):
        gone = 0
        while not self._closed.wait(self.presence_s):
            try:
                gone = 0 if self.presence() else gone + 1
            except Exception:  # noqa: BLE001 -- unreadable: she counts as running
                gone = 0
            if gone >= GONE_CHECKS:
                self._end('card_free_again', 'Sem was closed; the dub goes back to the card')
                return

    def _end(self, reason, detail):
        with self._mutex:
            if self._event is not None:
                return
            self._event = SimpleNamespace(reason=reason, detail=detail, lease_id=self.lease_id,
                                          detected_at=time.perf_counter(), received_at=time.perf_counter())
            callbacks = [] if reason == 'released' else list(self._callbacks)
        self.cancel_token.set()
        self.lc._SetEvent(self._cancel)              # the workers' own guards see this and stop
        for callback in callbacks:
            try:
                callback(self._event)
            except Exception as error:  # noqa: BLE001
                log.warning('processor lease callback failed: %s', error)

    def on_preempt(self, callback):
        with self._mutex:
            if self._event is None:
                self._callbacks.append(callback)
                return
        if self.preempted:
            callback(self._event)

    def check(self):
        if self._event is not None:
            raise Preempted('%s: %s' % (self._event.reason, self._event.detail))

    def renew(self):
        self.check()
        return 60.0

    def spawn(self, args, **options):
        self.check()
        child = self.lc.spawn_in_job(self.job_name, args, **options)
        self.telemetry['adopted'] += 1
        self.children.append(child)
        return child

    def adopt(self, child):
        raise ValueError('Cannot adopt unrelated processes into a preparation lease')

    def request_kill(self):
        return self._job.terminate()

    def release(self, reason='done'):
        self._end('released', str(reason))
        if self._closed.is_set():
            return
        self._closed.set()
        end = time.monotonic() + GRACE_S
        while self._job.active_processes() and time.monotonic() < end:
            time.sleep(.05)
        if self._job.active_processes():
            self._job.terminate()
            end = time.monotonic() + 5
            while self._job.active_processes() and time.monotonic() < end:
                time.sleep(.05)
        self._job.close()
        self.lc._CloseHandle(self._cancel)
