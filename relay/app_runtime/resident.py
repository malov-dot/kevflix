"""Attach to the on-demand E1 service. No synthesis in either client process."""
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import threading
import time

TASK = 'KevFLIX Cadence E1 v2'
_lock = threading.Lock()
_hold = None


def selected(wire):
    marker = wire.endpoint().with_name('resident-v2.json')
    if not marker.is_file():
        return False
    config = json.loads(marker.read_bytes().decode('utf-8-sig'))
    manifest = Path(config['manifest'])
    host = json.loads(Path(config['config']).read_bytes().decode('utf-8-sig'))
    for entry in host['voiceModels']['approved']:
        if entry['id'] == 'voxcpm2' and Path(entry['manifest']) == manifest:
            if entry['sha256'] != config['sha256']:
                raise ValueError('E1 approval changed')
            return True
    return False


def release():
    global _hold
    with _lock:
        if _hold is not None:
            _hold[0].close()
            _hold = None


def endpoint(wire, check=lambda: None, *, interactive=False):
    """Hold one authenticated connection for the lifetime of this consumer."""
    global _hold
    legacy = wire.endpoint()
    path = legacy.with_name('voice-v2.bin' if interactive else 'resident-v2.bin')
    with _lock:
        check()
        if _hold is not None:
            sock, current = _hold
            if path == current and not select.select([sock], [], [], 0)[0]:
                return path
            sock.close()
            _hold = None
        if not selected(wire):
            if interactive:
                raise ValueError('E1 service not selected')
            return legacy
        until = time.monotonic() + 9
        launch_at = 0
        while True:
            check()
            sock = None
            try:
                port, pid, secret = wire.discover(path)
                sock = socket.create_connection(('127.0.0.1', port), timeout=.35)
                key = wire.authenticate(sock, secret, False, check)
                wire.send(sock, key, b'in', {'retain': True})
                result, body = wire.receive(sock, key, b'out', time.monotonic()+2, check)
                if (body or result.get('status') != 'attached' or result.get('pid') != pid
                        or result.get('model') != wire.E1 or not result.get('generation')):
                    raise ValueError('E1 service identity mismatch')
                _hold = sock, path
                sock = None
                return path
            except OSError:
                now = time.monotonic()
                if now >= until:
                    raise TimeoutError('E1 service did not start')
                if now >= launch_at:
                    exe = Path(os.environ['SystemRoot']) / 'System32' / 'schtasks.exe'
                    try:
                        result = subprocess.run([str(exe), '/run', '/tn', TASK], timeout=3,
                                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                                stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
                    except subprocess.TimeoutExpired as exc:
                        raise TimeoutError('E1 service launch timed out') from exc
                    if result.returncode:
                        raise OSError('Cannot start the registered E1 service')
                    launch_at = now + 3
                time.sleep(.05)
            finally:
                if sock is not None:
                    sock.close()
