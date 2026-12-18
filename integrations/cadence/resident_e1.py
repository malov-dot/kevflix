"""Staged E1 owner. Independent lifetime, separate authenticated client channels.
No CLI or automatic activation. The caller supplies verified renderers and a model
factory. The factory is invoked once inside the singleton and never by a client.
"""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import os
import secrets
import select
import socket
import threading
import time


@contextlib.contextmanager
def exclusive(name):
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    k.CreateMutexW.restype = wintypes.HANDLE
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = k.CreateMutexW(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if ctypes.get_last_error() == 183:
            raise FileExistsError("A voice owner already exists")
        yield
    finally:
        k.CloseHandle(handle)


class Owner:
    def __init__(self, wire, endpoints, load, renderers, *, grace=15.0):
        self.wire = wire
        self.endpoints = endpoints
        self.renderers = renderers
        self.load = load
        self.grace = grace
        self.cv = threading.Condition()
        self.generation = secrets.token_hex(16)
        self.engine = None
        self.speaking = False
        self.priority = 0
        self.epoch = 0
        self.connections = 0
        self.retiring = False
        self.seen_client = False
        self.slots = threading.BoundedSemaphore(12)

    def run(self, mutex):
        listeners = {}
        published = {}
        with exclusive(mutex), contextlib.ExitStack() as stack:
            self.native = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='cadence'))
            try:
                for role, path in self.endpoints.items():
                    key = secrets.token_bytes(32)
                    sock = stack.enter_context(socket.socket())
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    sock.bind(('127.0.0.1', 0))
                    sock.listen(8)
                    listeners[sock] = role, key
                    published[path] = self.wire.publish(path, sock.getsockname()[1], key)
                started = self.idle_at = time.monotonic()
                while True:
                    sockets, _, _ = select.select(list(listeners), [], [], .05)
                    for listener in sockets:
                        sock, _ = listener.accept()
                        if not self.slots.acquire(False):
                            sock.close()
                            continue
                        with self.cv:
                            self.connections += 1
                        threading.Thread(target=self.handle, args=(sock,*listeners[listener]),daemon=True).start()
                    with self.cv:
                        empty = self.connections == 0
                        expired = time.monotonic() - (self.idle_at if self.seen_client else started)
                        if empty and expired >= (self.grace if self.seen_client else 30):
                            break
            finally:
                for path, sealed in published.items():
                    with contextlib.suppress(OSError):
                        if path.read_bytes() == sealed:
                            path.unlink()
                with self.cv:
                    self.retiring = True
                    self.cv.notify_all()
                    self.cv.wait_for(lambda: self.connections == 0)
                if self.engine is not None:
                    self.native.submit(self.engine.close).result()

    def synthesize(self, render, request, cancelled, emit):
        # CUDA context, native prompt cache and all native destructors stay on one thread.
        if self.engine is None and not cancelled():
            engine = self.load()
            if engine.model_sha256 != self.wire.E1:
                engine.close()
                raise ValueError('incorrect checkpoint')
            self.engine = engine
        if cancelled():
            return {'status': 'busy'}, b''
        return render(self.engine, request, cancelled, emit)

    def handle(self, sock, role, secret):
        wire = self.wire
        base = dict(model=wire.E1, pid=os.getpid(), generation=self.generation)
        def check():
            if self.retiring:
                raise InterruptedError()
        try:
            with sock:
                key = wire.authenticate(sock, secret, True, check)
                meta, wav = wire.receive(sock, key, b'in', time.monotonic()+3, check)
                with self.cv:
                    self.seen_client = True
                if meta == {'retain':True} and not wav:
                    wire.send(sock, key, b'out', dict(base, status='attached'))
                    # An open handle, not activity or a timer, keeps the engine alive.
                    while not self.retiring and not select.select([sock],[],[],.1)[0]:
                        pass
                    return
                if meta == {'health':True} and not wav:
                    wire.send(sock, key, b'out', dict(base, status='busy' if self.priority else 'ready', loaded=self.engine is not None))
                    return
                if meta == {'watch':True} and not wav:
                    n = 0
                    epoch = self.epoch
                    while not self.retiring and not self.priority and epoch == self.epoch:
                        wire.send(sock, key, b'out', dict(base, status='available',seq=n))
                        n += 1
                        if select.select([sock],[],[],.04)[0]:
                            break
                    return
                if meta.get('model') != wire.E1 or 'role' in meta:
                    return
                # Endpoint determines role. Validate input before admission or allocation.
                prepare, render = self.renderers[role]
                try:
                    request = prepare(meta, wav)
                except (ValueError, TypeError, KeyError, RuntimeError):
                    wire.send(sock, key, b'out', dict(base, status='invalid'))
                    return
                urgent = role == 'interactive'
                def cancelled():
                    return self.retiring or (not urgent and self.priority > 0) or bool(select.select([sock],[],[],0)[0])
                def emit(values):
                    if cancelled():
                        raise InterruptedError()
                    wire.send(sock, key, b'out', dict(base, status='pcm'), values.astype('<f4').tobytes())
                acquired = False
                with self.cv:
                    if urgent:
                        self.priority += 1
                        self.epoch += 1
                try:
                    with self.cv:
                        while self.speaking and not cancelled():
                            self.cv.wait(.025)
                        if cancelled():
                            wire.send(sock, key, b'out', dict(base, status='busy'))
                            return
                        acquired = self.speaking = True
                    reply, pcm = self.native.submit(self.synthesize, render, request, cancelled, emit).result()
                    if cancelled():
                        reply, pcm = {'status':'busy'}, b''
                finally:
                    with self.cv:
                        if acquired:
                            self.speaking = False
                        if urgent:
                            self.priority -= 1
                        self.cv.notify_all()
                wire.send(sock, key, b'out', {**reply, **base}, pcm)
        except (ValueError, OSError, RuntimeError, TypeError, KeyError):
            pass
        finally:
            with self.cv:
                self.connections -= 1
                self.idle_at = time.monotonic()
                self.cv.notify_all()
            self.slots.release()
