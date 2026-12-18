"""Sem owns voice selection, delivery, output, cleanup and cancellation."""
import socket
import time
import cadence_wire as wire
import owner_link


class RemoteEngine:
    def use(self, voice, sem):
        self.reference, self.rate, self.transcript = voice

    def speak(self, text, callback, cancelled, *, delivery, plan=None):
        import numpy as np
        def check():
            if cancelled():
                raise InterruptedError()
        path = owner_link.endpoint(wire, check, interactive=True)
        port, pid, secret = wire.discover(path)
        with socket.create_connection(('127.0.0.1', port), timeout=1) as sock:
            key = wire.authenticate(sock, secret, False, check)
            meta = dict(model=wire.E1, text=text, delivery=delivery, plan=plan,
                        rate=int(self.rate), channels=self.reference.shape[1], transcript=self.transcript)
            check()
            wire.send(sock, key, b'in', meta, self.reference.astype('<f4', copy=False).tobytes())
            deadline = time.monotonic() + 120
            while True:
                reply, data = wire.receive(sock, key, b'out', deadline, check)
                check()
                if reply.get('pid') != pid or reply.get('model') != wire.E1 or not reply.get('generation'):
                    raise ValueError('E1 identity mismatch')
                if reply['status'] == 'ok' and not data:
                    return reply.get('applied')
                if reply['status'] != 'pcm' or not data or len(data) > 48000*4:
                    raise ValueError('E1 voice request failed')
                values = np.frombuffer(data, dtype='<f4').copy()
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite audio')
                callback(values)

    def close(self):
        owner_link.release()
