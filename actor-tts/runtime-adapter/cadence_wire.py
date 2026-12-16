"""Local binary protocol shared with the staged Cadence worker. Never deserialize objects or exchange paths."""
import ctypes as C
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import time

VERSION = b'kevflix-cadence-v1'
E1 = 'ca975e2b75e2e93ab0c880c12854eeb0d294fb5ae17f7ef522d8703950e3b0c7'
MAX_WAV = 8 * 1024 * 1024
MAX_PCM = 60 * 48000 * 4
HEADER = struct.Struct('!II')


def endpoint():
    return Path(os.environ['LOCALAPPDATA']) / 'KevFLIX' / 'cadence' / 'worker-v1.bin'


def protect(data, *, decrypt=False):
    """Windows current-user DPAPI. No key appears on a command line or in a log."""
    class Blob(C.Structure):
        _fields_ = [('size', C.c_uint32), ('ptr', C.c_void_p)]
    buf = C.create_string_buffer(data)
    src, dst = Blob(len(data), C.addressof(buf)), Blob()
    crypto = C.WinDLL('crypt32', use_last_error=True)
    call = crypto.CryptUnprotectData if decrypt else crypto.CryptProtectData
    if not call(C.byref(src), None, None, None, None, 1, C.byref(dst)):
        raise C.WinError(C.get_last_error())
    try:
        return C.string_at(dst.ptr, dst.size)
    finally:
        C.windll.kernel32.LocalFree(C.c_void_p(dst.ptr))


def publish(path, port, secret):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.' + secrets.token_hex(10))
    sealed = protect(struct.pack('!HI32s', port, os.getpid(), secret))
    try:
        with temp.open('xb') as f:
            f.write(sealed)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return sealed


def discover(path):
    with path.open('rb') as f:
        record = f.read(4097)
    if len(record) > 4096:
        raise ValueError('invalid local endpoint')
    return struct.unpack('!HI32s', protect(record, decrypt=True))


def read(sock, size, deadline, check):
    out = bytearray()
    while len(out) < size:
        check()
        if time.monotonic() >= deadline:
            raise TimeoutError('Cadence response expired')
        try:
            block = sock.recv(min(65536, size - len(out)))
        except socket.timeout:
            continue
        if not block:
            raise ConnectionError('Cadence disconnected')
        out.extend(block)
    return bytes(out)


def authenticate(sock, key, server, check=lambda: None):
    """Prove both ends know the per-worker secret before sending any movie data."""
    deadline = time.monotonic() + 2
    sock.settimeout(.08)
    def mac(label):
        return hmac.digest(key, VERSION + label + a + b, 'sha256')
    if server:
        a = read(sock, 32, deadline, check)
        b = secrets.token_bytes(32)
        sock.sendall(b + mac(b'worker'))
        if not hmac.compare_digest(mac(b'client'), read(sock, 32, deadline, check)):
            raise ValueError('client identity mismatch')
    else:
        a = secrets.token_bytes(32)
        sock.sendall(a)
        b = read(sock, 32, deadline, check)
        if not hmac.compare_digest(mac(b'worker'), read(sock, 32, deadline, check)):
            raise ValueError('worker identity mismatch')
        sock.sendall(mac(b'client'))
    return mac(b'frame')


def send(sock, key, tag, meta, data=b''):
    raw = json.dumps(meta, ensure_ascii=False, allow_nan=False).encode()
    if len(raw) > 16384 or len(data) > (MAX_WAV if tag == b'in' else MAX_PCM):
        raise ValueError('oversize Cadence frame')
    header = HEADER.pack(len(raw), len(data))
    sig = hmac.new(key, tag + header + raw, hashlib.sha256)
    sig.update(data)
    sock.settimeout(2)
    sock.sendall(header + raw + sig.digest())
    if data:
        sock.sendall(data)
    sock.settimeout(.05)


def receive(sock, key, tag, deadline, check=lambda: None):
    def take(size):
        return read(sock, size, deadline, check)
    header = take(HEADER.size)
    n, size = HEADER.unpack(header)
    if n > 16384 or size > (MAX_WAV if tag == b'in' else MAX_PCM):
        raise ValueError('oversize Cadence frame')
    raw, proof, data = take(n), take(32), take(size)
    sig = hmac.new(key, tag + header + raw, hashlib.sha256)
    sig.update(data)
    if not hmac.compare_digest(sig.digest(), proof):
        raise ValueError('invalid Cadence frame')
    meta = json.loads(raw)
    if not isinstance(meta, dict):
        raise ValueError('invalid metadata')
    return meta, data
