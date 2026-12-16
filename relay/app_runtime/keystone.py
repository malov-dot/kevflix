"""Read-only planning and short, self-expiring Keystone expert-cache reservations."""
import http.client
import json
import re
import time

from ..movie_faults import MovieResourceWait

TTL = 12
RENEW = 4


def required_budget(data):
    cfg = data['gpu_lease']
    # Both preparation processes may share one lease. Actual resident peaks still
    # reduce the analysis allocator's cap and the monitor still enforces the floor.
    need = 6144
    if data.get('translation_engine') == 'qwen3' and data.get('speech_engine') != 'generic':
        from ..language import qwen3_model_report, translation_quantization_of, qwen3_batch_size
        report = qwen3_model_report(data.get('translation_llm_model', ''), translation_quantization_of(data),
                                    batch=qwen3_batch_size(data))
        if not report['ok']:
            raise ValueError('invalid Qwen3 assets: ' + '; '.join(report['problems']))
        extra = cfg.get('separation_mib', 1024)
        if type(extra) is not int or extra < 0:
            raise ValueError('separation_mib must be a non-negative integer')
        need = report['footprint_mib'] + extra
    requested = cfg.get('budget_mib')
    if isinstance(requested, int):
        if requested < need:
            raise ValueError('fixed GPU budget is below the preparation requirement of %d MiB' % need)
        need = requested
    if cfg.get('budget_cap_mib') and cfg['budget_cap_mib'] < need:
        raise ValueError('GPU budget cap is below the preparation requirement of %d MiB' % need)
    return need


class Keystone:
    def __init__(self, port, target):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError('invalid local Keystone port')
        self.port, self.target = port, target
        self.serial = None
        self.next_renew = 0

    def request(self, path, body=None):
        # Never follow redirects, use system proxies or send prompts/credentials.
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5 if body else .4)
        try:
            if body is None:
                conn.request('GET', path, headers={'Accept': 'text/plain; version=0.0.4' if path == '/metrics'
                                                   else 'application/json'})
            else:
                conn.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
            response = conn.getresponse()
            data = response.read(262145)
            if response.status != 200 or len(data) > 262144:
                raise ValueError('unexpected Keystone HTTP response')
            return data.decode('utf8')
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise MovieResourceWait('lease_keystone_unreachable', 'Keystone unavailable on loopback') from exc
        finally:
            conn.close()

    def check_activity(self):
        metrics = self.request('/metrics').replace('\r\n', '\n')
        for kind in ('running', 'waiting'):
            values = re.findall(r'^basalt_requests_' + kind + r'(?:\{[^\n]*\})? (\S+)$', metrics, re.M)
            if not values or any(v not in ('0', '0.0') for v in values):
                raise MovieResourceWait('lease_keystone_busy', 'Keystone has work or activity is unknown')

    def status(self, body=None):
        try:
            s = json.loads(self.request('/v1/sem/vram', body))
        except ValueError:
            s = None
        if (not isinstance(s, dict) or s.get('object') != 'sem.vram' or s.get('supported') is not True
                or any(type(s.get(k)) is not int or s[k] < 0 for k in
                       ('reserved_mib', 'free_mib', 'pool_mib', 'serial'))):
            raise MovieResourceWait('lease_keystone_unavailable', 'No compatible elastic expert cache')
        return s

    def plan(self):
        s = self.status()
        if s.get('state') != 'normal' or s['reserved_mib'] or s.get('lease_seconds_left') is not None:
            raise MovieResourceWait('lease_keystone_reserved', 'Keystone already has a reservation')
        if self.target > s['free_mib'] + s['pool_mib']:
            raise MovieResourceWait('lease_insufficient_vram',
                                    'need %d MiB, free %d MiB, entire expert pool %d MiB' %
                                    (self.target, s['free_mib'], s['pool_mib']))
        return s

    def reserve(self):
        # Only called after the machine mutex, authenticated worker and idle checks.
        before = self.plan()
        self.serial = before['serial'] + 1
        s = self.status(dict(headroom_mib=self.target, lease_seconds=TTL))
        self.next_renew = time.monotonic() + RENEW
        self.verify(s, pending=True)
        return s

    def verify(self, s, pending=False):
        left = s.get('lease_seconds_left')
        if (s['serial'] != self.serial or s['reserved_mib'] != self.target
                or type(left) not in (float, int) or not 2 < left <= TTL):
            raise MovieResourceWait('lease_keystone_changed', 'Expert reservation expired or changed')
        if pending and s.get('state') == 'releasing' and s.get('at_floor') is False:
            return
        if s.get('state') != 'held' or s.get('met') is not True:
            raise MovieResourceWait('lease_insufficient_vram', 'Keystone could not free the requested memory')

    def monitor(self, pending=False):
        self.check_activity()
        s = self.status()
        self.verify(s, pending)
        if time.monotonic() >= self.next_renew:
            s = self.status(dict(headroom_mib=self.target, lease_seconds=TTL, renew=True))
            self.verify(s, pending)
            self.next_renew = time.monotonic() + RENEW
        # No unconditional reset. Keystone has no owner-conditional release.
        # Stop renewing after drain and let the engine restore its own cache.
        return s
