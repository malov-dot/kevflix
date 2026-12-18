"""Client for the already-resident E1 worker. Has no engine constructor or process control."""
import hashlib
import struct
from pathlib import Path
import socket
import threading
import time

from . import approved, cadence_wire as wire
from .jobs import DeadlineExpired
from .vox_engine_host import EngineError, HostHold, LeaseActivity


class CadenceClient:
    def __init__(self, options, *, service_check=None):
        if options['expected_model_sha256'] != wire.E1 or wire.E1 != approved.E1_SHA256:
            raise ValueError('incorrect shared model')
        self.manifest = options['manifest']
        self.capacity_seconds = float(options['capacity_seconds'])
        self.timeout = float(options['request_timeout'])
        self.activity = LeaseActivity()
        self.service_check = service_check
        self.lock = threading.Lock()
        self.active = {}
        self._closed = False

    def bind_lease(self, lease):
        def interrupted(_):
            if self.activity.lease is lease:
                self.cancel()
        return self.activity.bind(lease, interrupted)

    def cancel(self, token=None, job_id=None, reason=None, wait=False):
        with self.lock:
            for flag, (owner, ident) in self.active.items():
                if (token is None or owner is token) and (job_id is None or job_id == ident):
                    flag.set()

    def close(self):
        self._closed = True
        self.cancel()

    def _call(self, meta, payload, check):
        check()
        try:
            from relay.app_runtime.resident import endpoint
            port, pid, secret = wire.discover(endpoint(wire, check))
            with socket.create_connection(('127.0.0.1', port), timeout=.6) as sock:
                key = wire.authenticate(sock, secret, False, check)
                check()
                wire.send(sock, key, b'in', meta, payload)
                result, data = wire.receive(sock, key, b'out', time.monotonic() + self.timeout, check)
        except (OSError, ValueError, struct.error) as error:
            check()
            raise HostHold('cadence_offline', 'Shared voice worker unavailable') from error
        check()
        if result.get('pid') != pid or result.get('model') != wire.E1 or not result.get('generation'):
            raise EngineError('model_unverified', 'Shared worker identity changed')
        status = result.get('status')
        if status in ('cold', 'busy'):
            raise HostHold('cadence_' + status, 'Waiting for the resident voice worker')
        if status in ('reference_too_long', 'invalid'):
            raise EngineError('child_error', 'Actor reference declined by resident session: ' + status,
                              child_kind='ValueError', fault_kind='recoverable')
        if status != ('ready' if 'health' in meta else 'ok'):
            raise EngineError('child_error', 'Shared voice worker refused the take', fault_kind='recoverable')
        return result, data

    def _check(self):
        if self._closed:
            raise HostHold('host_closed')
        if self.service_check is not None:
            self.service_check()
            return
        reason = self.activity()
        if reason:
            raise HostHold('sem_active', reason)

    def health(self):
        report, _ = self._call({'health': True}, b'', self._check)
        return dict(engine=approved.ENGINE, expected_model_sha256=wire.E1, model_sha256=report['model'],
                    manifest=self.manifest, capacity_seconds=self.capacity_seconds, shared_sem_worker_used=True,
                    pid=report['pid'], generation=report['generation'])

    def synthesize(self, request, *, cancelled, token, job_id=None, deadline=None, priority=0):
        flag = threading.Event()
        lease = self.activity.lease
        def check():
            self._check()
            if lease is not self.activity.lease:
                raise HostHold('sem_active', 'lease changed')
            if cancelled() or flag.is_set():
                raise InterruptedError('movie request cancelled')
            if deadline is not None and time.time() >= deadline:
                raise DeadlineExpired(job_id, deadline, time.time())
        with self.lock:
            self.active[flag] = token, job_id
        try:
            check()
            wav = request['reference_bytes']
            if len(wav) > wire.MAX_WAV or hashlib.sha256(wav).hexdigest() != request['reference_sha256']:
                raise EngineError('child_error', 'Changed movie clip', child_kind='ReferenceUnverified')
            meta = {k: request[k] for k in ('text', 'reference_text', 'reference_sha256', 'seed')}
            result, pcm = self._call(dict(meta, model=wire.E1), wav, check)
            receipt = result.get('receipt') or {}
            if (not pcm or len(pcm) % 4 or receipt.get('model_sha256') != wire.E1
                    or receipt.get('reference_sha256') != meta['reference_sha256']):
                raise EngineError('protocol', 'Invalid shared voice receipt')
            import numpy as np
            import soundfile as sf
            audio = np.frombuffer(pcm, dtype='<f4')
            if not np.isfinite(audio).all():
                raise EngineError('protocol', 'Invalid movie audio')
            check()
            sf.write(Path(request['output']), audio, 48000, format='WAV', subtype='FLOAT')
            check()
            return dict(pid=result['pid'], generation=result['generation'], shared_sem_worker_used=True,
                        receipt=dict(receipt, quantization=approved.QUANTIZATION))
        finally:
            with self.lock:
                self.active.pop(flag, None)
