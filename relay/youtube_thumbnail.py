"""Public YouTube history art. Never forward account cookies or follow redirects."""
from collections import OrderedDict
from http.client import HTTPSConnection, HTTPException
from io import BytesIO
from threading import Lock
from time import monotonic

from .youtube_source import VIDEO_ID


_MAX_BYTES = 1024 * 1024
_MAX_ENTRIES = 32
_MAX_FETCHES = 6
_CACHE = OrderedDict()
_PENDING = set()
_LOCK = Lock()


def _usable(data):
    if not data.startswith(b"\xff\xd8\xff") or not data.endswith(b"\xff\xd9"):
        return False
    try:
        from PIL import Image
    except ImportError:
        return False
    try:
        with Image.open(BytesIO(data), formats=("JPEG",)) as image:
            # Some missing sizes return a 120x90 placeholder with HTTP 200.
            if not (320 <= image.width <= 4096 and 180 <= image.height <= 2160):
                return False
            image.draft("RGB", (160, 90))
            image.load()
        return True
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        return False


def _download(video_id):
    deadline = monotonic() + 3
    for size in ("maxresdefault", "sddefault", "hqdefault"):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        # HTTPConnection never follows Location, including on 3xx responses.
        conn = HTTPSConnection("i.ytimg.com", timeout=min(1.5, remaining))
        try:
            conn.request("GET", f"/vi/{video_id}/{size}.jpg", headers={"Accept": "image/jpeg"})
            with conn.getresponse() as response:
                if response.status != 200 or response.headers.get_content_type() != "image/jpeg":
                    continue
                if response.length is not None and response.length > _MAX_BYTES:
                    continue
                data = bytearray()
                while len(data) <= _MAX_BYTES:
                    if monotonic() >= deadline:
                        return None
                    chunk = response.read1(min(65536, _MAX_BYTES + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                if len(data) <= _MAX_BYTES and response.length in (None, 0) and _usable(data):
                    return bytes(data)
        except (OSError, HTTPException):
            continue
        finally:
            conn.close()
    return None


def get_thumbnail(video_id: str) -> bytes:
    """Return JPEG bytes or raise ValueError (ID), BlockingIOError (busy), or FileNotFoundError."""
    if not isinstance(video_id, str) or not VIDEO_ID.fullmatch(video_id):
        raise ValueError("Invalid YouTube video ID")
    with _LOCK:
        entry = _CACHE.get(video_id)
        if entry and entry[0] > monotonic():
            _CACHE.move_to_end(video_id)
            data = entry[1]
        else:
            if video_id in _PENDING or len(_PENDING) >= _MAX_FETCHES:
                raise BlockingIOError("Thumbnail fetch busy")
            _PENDING.add(video_id)
            data = None
            entry = None
    if entry is None:
        try:
            data = _download(video_id)
            with _LOCK:
                _CACHE[video_id] = (monotonic() + (3600 if data else 15), data)
                _CACHE.move_to_end(video_id)
                if len(_CACHE) > _MAX_ENTRIES:
                    _CACHE.popitem(last=False)
        finally:
            with _LOCK:
                _PENDING.remove(video_id)
    if data is None:
        raise FileNotFoundError("YouTube thumbnail unavailable")
    return data
