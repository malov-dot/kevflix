"""Read-only playback budget for optional work before publishing a YouTube dub."""
from __future__ import annotations

import math
import sqlite3


MAX_HEARTBEAT_AGE = 6.0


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
