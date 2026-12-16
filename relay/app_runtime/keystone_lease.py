"""Shared E1 preparation. Reuse the pinned Windows watchdog and its process ownership.

Only the activity proof and the memory request differ from the old status-file protocol.
Everything runs in a separate watchdog process including the expert lease heartbeat.
"""
import importlib.util
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time

from ..movie_faults import MovieResourceWait
from . import leasehold
from .keystone import Keystone, required_budget
from .paths import INSTALL_ROOT

lc = leasehold.load_client()
_spec = importlib.util.spec_from_file_location('kevflix_wire', INSTALL_ROOT / 'actor-tts/runtime-adapter/cadence_wire.py')
wire = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wire)


def refusal(exc):
    if isinstance(exc, MovieResourceWait):
        return exc.fault_code.removeprefix('lease_'), exc.detail
    return 'cadence_unavailable', 'Shared E1 worker is cold, busy or disconnected'


class WorkerProof:
    """Authenticated heartbeats. Any host input closes this stream, even a very short request."""
    def __init__(self):
        self.sock = None
        self.last = 0
        self.failed = threading.Event()

    def start(self):
        port, self.pid, secret = wire.discover(wire.endpoint())
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=.4)
        self.key = wire.authenticate(self.sock, secret, False)
        wire.send(self.sock, self.key, b'in', {'watch': True})
        self.read(0)
        threading.Thread(target=self.run, daemon=True, name='cadence-proof').start()

    def read(self, seq):
        m, body = wire.receive(self.sock, self.key, b'out', time.monotonic() + (.15 if seq else 1))
        if (body or m.get('model') != wire.E1 or m.get('pid') != self.pid or m.get('seq') != seq
                or m.get('status') != 'available' or not m.get('generation')
                or (seq and self.generation != m['generation'])):
            raise ValueError('invalid worker proof')
        self.generation = m['generation']
        self.last = time.perf_counter()

    def run(self):
        seq = 1
        try:
            while not self.failed.is_set():
                self.read(seq)
                seq += 1
        except Exception:
            self.failed.set()

    def close(self):
        self.failed.set()
        if self.sock:
            self.sock.close()


class Watcher(lc.Watcher):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.worker = WorkerProof()
        self.engine = Keystone(cfg['keystone_port'], cfg['target_mib'])
        self.engine_proof = 0
        self.failure = None
        self.done = threading.Event()

    def close_job(self, why):
        super().close_job(why)
        self.done.set()
        self.worker.close()

    def check_worker(self):
        if self.worker.failed.is_set() or self.clock() - self.worker.last > self.cfg['proof_deadline_s']:
            raise MovieResourceWait('lease_cadence_busy', 'Host voice has priority or its heartbeat stopped')

    def settle(self):
        try:
            try:
                self.worker.start()
            except Exception as exc:
                raise MovieResourceWait('lease_cadence_unavailable', 'Shared E1 worker unavailable') from exc
            end = self.clock() + self.cfg['settle_s']
            while True:
                self.engine.check_activity()
                self.check_worker()
                if self.cmd_eof():
                    raise MovieResourceWait('lease_holder_gone', 'Preparation owner exited')
                if self.clock() >= end:
                    break
                time.sleep(.1)
            s = self.engine.reserve()
            end = self.clock() + 8
            stable = None
            while True:
                self.check_worker()
                sample, error, age = self.governor.snapshot(self.cfg['gpu_baseline_s'])
                if error or self.cmd_eof():
                    raise MovieResourceWait('lease_gpu_probe_failed', error or 'Preparation owner exited')
                if (s.get('state') == 'held' and s['free_mib'] >= self.engine.target and sample
                        and age <= self.cfg['gpu_max_age_s'] and sample.free_mib >= self.engine.target):
                    stable = stable or self.clock()
                    if self.clock() - stable >= self.cfg['gpu_baseline_s']:
                        break
                else:
                    stable = None
                if self.clock() >= end:
                    raise MovieResourceWait('lease_insufficient_vram', 'Free VRAM did not settle at %d MiB' %
                                            self.engine.target)
                time.sleep(.1)
                s = self.engine.monitor(pending=True)
            self.telemetry.update(keystone_serial=s['serial'], target_mib=self.engine.target,
                                  free_after_mib=s['free_mib'], cadence_generation=self.worker.generation)
            self.engine_proof = self.clock()
            threading.Thread(target=self.monitor, name='keystone-proof', daemon=True).start()
            return self.worker.pid
        except MovieResourceWait as exc:
            raise lc.LeaseUnavailable(*refusal(exc)) from exc
        except Exception as exc:
            raise lc.LeaseUnavailable('watcher_failed', 'Preparation check failed: %s' % type(exc).__name__) from exc

    def monitor(self):
        try:
            while not self.done.wait(.075):
                started = self.clock()
                self.engine.monitor()
                self.engine_proof = started
        except Exception as exc:
            self.failure = refusal(exc)

    def time_rule(self):
        try:
            self.check_worker()
        except MovieResourceWait as exc:
            return refusal(exc)
        if self.failure:
            return self.failure
        if self.clock() - self.engine_proof > self.cfg['proof_deadline_s']:
            return 'keystone_stale', 'Keystone reservation or work activity could not be verified'
        self.last_proof = min(self.engine_proof, self.worker.last)
        return None

    def probe_once(self):
        return self.time_rule() or self.common_checks(self.clock())


class PreparationLease(lc.Lease):
    def _read(self):
        try:
            super()._read()
        finally:
            self._proc.stdout.close()

    def spawn(self, args, **kwargs):
        allowed = {INSTALL_ROOT / 'relay/movie_pipeline/analysis_child.py',
                   INSTALL_ROOT / 'relay/first_pass_resident.py'}
        if (len(args) != 4 or list(args[1:3]) != ['-I', '-B'] or Path(args[3]).resolve() not in allowed
                or kwargs.get('shell') or kwargs.get('executable')):
            raise ValueError('Only analysis and separation can use this reservation')
        return super().spawn(args, **kwargs)

    def adopt(self, child):
        raise ValueError('Cannot adopt unrelated processes into a preparation lease')


class Client(lc.LeaseClient):
    def __init__(self, data, *, margin, **kwargs):
        super().__init__(watch_mode='poll', **kwargs)
        manifest = json.loads(Path(data['actor_runtime_manifest']).read_text(encoding='utf-8-sig'))
        if manifest.get('transport') != 'cadence-local-v1' or manifest.get('modelSha256') != wire.E1:
            raise ValueError('Keystone preparation requires shared E1 provisioning')
        self.sem_mode = 'keystone'
        self.need = required_budget(data)
        self.engine = Keystone(data['gpu_lease'].get('keystone_port', 8094),
                               self.need + self.reserve_mib + margin)
        self.cfg.update(sem_mode=self.sem_mode, keystone_port=self.engine.port, target_mib=self.engine.target)

    def plan(self):
        try:
            wire.discover(wire.endpoint())
        except Exception as exc:
            raise MovieResourceWait('lease_cadence_unavailable', 'Waiting for the shared E1 worker') from exc
        self.engine.check_activity()
        s = self.engine.plan()
        return dict(budget_mib=self.need, free_mib=s['free_mib'], target_mib=self.engine.target,
                    pool_mib=s['pool_mib'], before_mib=s['free_mib'])

    def _acquire(self, lease_id, budget_mib, ttl_s, wait_s, holder):
        # LeaseClient.acquire handles process exclusion. This entry point selects our
        # watcher explicitly instead of the legacy client's fixed status-file bootstrap.
        if budget_mib != self.need:
            raise ValueError('Unexpected preparation budget')
        cfg = dict(self.cfg, lease_id=lease_id, budget_mib=budget_mib, ttl_s=ttl_s, wait_s=wait_s,
                   holder=holder, holder_pid=os.getpid(), job_name=lc.OBJECT_PREFIX + 'Job-' + lease_id,
                   cancel_name=lc.OBJECT_PREFIX + 'Cancel-' + lease_id, kill_name=lc.OBJECT_PREFIX + 'Kill-' + lease_id)
        start = ("import sys;sys.path.insert(0,sys.argv[1]);"
                 "from relay.app_runtime.keystone_lease import main;sys.exit(main())")
        proc = subprocess.Popen([self.python, '-I', '-B', '-u', '-c', start, str(INSTALL_ROOT)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, encoding='utf-8', creationflags=subprocess.CREATE_NO_WINDOW)
        pipe = lc._Pipe(proc, self, first_line=json.dumps(cfg))
        try:
            answer = queue.Queue()
            threading.Thread(target=lambda: answer.put(proc.stdout.readline()), daemon=True).start()
            try:
                line = answer.get(timeout=lc.WATCHER_TIMEOUT_S + cfg['settle_s'] + 15)
            except queue.Empty:
                raise lc.LeaseUnavailable('watcher_timeout', 'No preparation grant')
            msg = json.loads(line or '{}')
            if msg.get('type') != 'granted' or msg.get('sem_mode') != self.sem_mode:
                raise lc.LeaseUnavailable(msg.get('reason', 'watcher_failed'), msg.get('detail', 'No grant'))
            return PreparationLease(self, pipe, lease_id, budget_mib, ttl_s, holder, msg)
        except BaseException:
            pipe.done.set()
            with pipe.lock:
                proc.stdin.close()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()  # No lease returned and no children can have been assigned.
                proc.wait(5)
            proc.stdout.close()
            raise


def main():
    cfg = json.loads(sys.stdin.readline())
    if cfg['sem_mode'] != 'keystone':
        return 2
    return Watcher(cfg).run()
