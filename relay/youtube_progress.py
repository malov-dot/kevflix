"""Per-profile YouTube resume positions in seconds, newest change first."""
import json
import math
import threading
from pathlib import Path

from .media import atomic_json
from .youtube_source import VIDEO_ID


_FILE = "youtube-progress.json"
_LOCK = threading.Lock()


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
        if 0 < position < duration:
            result.append(dict(video_id=key, title=_title(row.get("title")) or key,
                               position=position, duration=duration))
            seen.add(key)
    return result


def list_recent(directory):
    with _LOCK:
        return _read(Path(directory) / _FILE)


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
        updated = [row for row in rows if row["video_id"] != video_id]
        if not ended and position < duration:
            previous = next((row["title"] for row in rows if row["video_id"] == video_id), video_id)
            updated.insert(0, dict(video_id=video_id, title=_title(title) or previous,
                                   position=position, duration=duration))
        if updated == rows:
            return False
        atomic_json(path, updated[:40])
        return True
