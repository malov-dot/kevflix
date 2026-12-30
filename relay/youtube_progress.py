"""Per-profile YouTube watch history and resume positions, newest change first."""
import json
import math
import threading
from pathlib import Path

from .media import atomic_json
from .youtube_source import VIDEO_ID


_FILE = "youtube-progress.json"
_LOCK = threading.Lock()
_RECENT = 40
_HISTORY = 100


def _valid_id(value):
    return isinstance(value, str) and VIDEO_ID.fullmatch(value) is not None


def _seconds(value):
    if isinstance(value, bool):
        return 0.
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.


def _title(value):
    return value.strip() if isinstance(value, str) else ""


def _read(path):
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    result, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = row.get("video_id")
        if not _valid_id(key) or key in seen:
            continue
        position, duration = _seconds(row.get("position")), _seconds(row.get("duration"))
        ended = row.get("ended") is True
        if (ended and duration) or 0 < position < duration:
            result.append(dict(video_id=key, title=_title(row.get("title")) or key,
                               position=0. if ended else position, duration=duration, ended=ended))
            seen.add(key)
    return result


def _rows(directory):
    with _LOCK:
        return _read(Path(directory) / _FILE)


def list_recent(directory, *, limit=_RECENT):
    # Preserve the original four-field response for older players.
    return [{key: value for key, value in row.items() if key != "ended"}
            for row in _rows(directory) if not row["ended"]][:limit]


def remove(directory, video_id):
    if not _valid_id(video_id):
        raise ValueError("Invalid video ID")
    path = Path(directory) / _FILE
    with _LOCK:
        rows = _read(path)
        updated = [r for r in rows if r["video_id"] != video_id]
        if len(rows) == len(updated):
            return False
        atomic_json(path, updated)
        return True


def list_history(directory):
    return _rows(directory)[:_HISTORY]


def _retained(rows):
    # One atomic file for both views. Completions must not evict old resume points.
    resumable = 0
    for index, row in enumerate(rows):
        if not row["ended"]:
            resumable += 1
        if index < _HISTORY or (not row["ended"] and resumable <= _RECENT):
            yield row


def save(directory, video_id, title, position, duration, *, ended=False):
    """Ignore startup placeholders. A positive seek backwards is valid progress."""
    if not _valid_id(video_id):
        return False
    position, duration = _seconds(position), _seconds(duration)
    if not ended and not (position and duration):
        return False
    path = Path(directory) / _FILE
    with _LOCK:
        rows = _read(path)
        previous = next((row for row in rows if row["video_id"] == video_id), {})
        duration = duration or previous.get("duration")
        if not duration:
            return False
        ended = ended or position >= duration
        updated = [row for row in rows if row["video_id"] != video_id]
        updated.insert(0, dict(video_id=video_id, title=_title(title) or previous.get("title") or video_id,
                               position=0. if ended else position, duration=duration, ended=ended))
        if updated == rows:
            return False
        atomic_json(path, list(_retained(updated)))
        return True
