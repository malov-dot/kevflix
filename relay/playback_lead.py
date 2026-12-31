"""Read-only playback budget for optional work before publishing a YouTube dub."""
from __future__ import annotations

import math
import sqlite3


MAX_HEARTBEAT_AGE = 6.0
STALL_LEAD = 3.0                # a playing TV with less than this left is about to wait for the window being prepared


def hold_reason(store, job_id, revision, now):
    """Why even the short basic speech check must wait: 'seek', 'resource_wait', 'stall', or None.

    seconds() answers 0 both before playback starts and during a seek. Only a
    fresh session of this dub can hold the check. No session, position 0, a
    paused TV and an ordinary low lead do not.
    """
    if not job_id or revision is None:
        return None
    try:
        live = getattr(store, 'playback_sessions', None)
        records = live() if live is not None else store.records('sessions')
        for row in records:
            session = row['payload']
            if (session.get('job_id') != job_id or session.get('job_revision') != revision
                    or session.get('dub') is not True):
                continue
            observed, position = session.get('observed'), session.get('position')
            if not all(type(n) in (int, float) and math.isfinite(n) for n in (now, observed, position)):
                continue
            age = now - observed
            if not 0 <= age <= MAX_HEARTBEAT_AGE:
                continue
            if session.get('seek_latch'):
                return 'seek'
            if session.get('resource_wait'):
                return 'resource_wait'
            if position <= 0 or session.get('paused_intent'):
                continue
            if session.get('state') != 'playing':
                return 'stall'
            through = session.get('ready_through')
            if type(through) in (int, float) and math.isfinite(through):
                duration = session.get('duration')
                # Everything up to the end of the film is ready: nothing is waiting.
                if type(duration) in (int, float) and 0 < duration <= through:
                    continue
                if through - position - age < STALL_LEAD:
                    return 'stall'
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error):
        return None
    return None


def seconds(store, job_id, revision, now):
    """Smallest fresh, playable lead for this dub, discounted by heartbeat age.

    The TV reports contiguous muxed media. Queued audio and partially prepared
    windows are not playable. Re-read before each optional attempt.
    """
    if not job_id or revision is None:
        return 0.0
    try:
        live = getattr(store, 'playback_sessions', None)
        records = live() if live is not None else store.records('sessions')
        lead = math.inf
        for row in records:
            session = row['payload']
            if (session.get('job_id') != job_id or session.get('job_revision') != revision
                    or session.get('dub') is not True):
                continue
            if (session.get('state') != 'playing' or session.get('resource_wait')
                    or session.get('paused_intent') or session.get('seek_latch')):
                return 0.0
            observed, position, through = session['observed'], session['position'], session['ready_through']
            duration = session.get('duration', through)
            if not all(type(n) in (int, float) and math.isfinite(n)
                       for n in (now, observed, position, through, duration)):
                return 0.0
            age = now - observed
            if position <= 0 or not 0 <= age <= MAX_HEARTBEAT_AGE:
                return 0.0
            lead = min(lead, min(through, duration) - position - age)
        return max(0.0, float(lead)) if math.isfinite(lead) else 0.0
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error):
        return 0.0
