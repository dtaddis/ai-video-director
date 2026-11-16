"""Working out when something was captured, from filenames and embedded metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_WA_ANDROID = re.compile(r"^(?:IMG|VID|AUD|PTT|STK|DOC)-(\d{4})(\d{2})(\d{2})-WA(\d+)", re.I)
_WA_NAMED = re.compile(
    r"WhatsApp (?:Image|Video) (\d{4})-(\d{2})-(\d{2}) at (\d{1,2})\.(\d{2})\.(\d{2})(?: ?([AP]M))?", re.I
)
_DATETIME = re.compile(
    r"(?<!\d)(20\d{2})[-_.]?([01]\d)[-_.]?([0-3]\d)[-_ T.]?([0-2]\d)[-_.:h]?([0-5]\d)[-_.:m]?([0-5]\d)(?:\d{3})?(?!\d)"
)
_DATE = re.compile(r"(?<!\d)(20\d{2})[-_.]?([01]\d)[-_.]?([0-3]\d)(?!\d)")


@dataclass
class NameDate:
    when: datetime
    precise: bool  # includes a time of day
    whatsapp: bool = False
    seq: int = 0  # WhatsApp's per-day counter, used to keep same-day files in order


def _make(*parts: int) -> datetime | None:
    try:
        dt = datetime(*parts)
    except ValueError:
        return None
    return dt if 2000 <= dt.year <= datetime.now().year + 1 else None


def parse_filename(name: str) -> NameDate | None:
    """Pull a capture date out of common phone, camera and WhatsApp filenames."""
    if m := _WA_ANDROID.search(name):
        if dt := _make(int(m[1]), int(m[2]), int(m[3])):
            return NameDate(dt, precise=False, whatsapp=True, seq=int(m[4]))
    if m := _WA_NAMED.search(name):
        hour = int(m[4])
        if m[7]:
            hour = hour % 12 + (12 if m[7].upper() == "PM" else 0)
        if dt := _make(int(m[1]), int(m[2]), int(m[3]), hour, int(m[5]), int(m[6])):
            return NameDate(dt, precise=True, whatsapp=True)
    if m := _DATETIME.search(name):
        if dt := _make(*(int(m[i]) for i in range(1, 7))):
            return NameDate(dt, precise=True)
    if m := _DATE.search(name):
        if dt := _make(int(m[1]), int(m[2]), int(m[3])):
            return NameDate(dt, precise=False)
    return None


def parse_exif(value: str | None) -> datetime | None:
    """EXIF 'YYYY:MM:DD HH:MM:SS' -> naive local datetime."""
    if not value:
        return None
    try:
        dt = datetime.strptime(str(value).strip()[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    return dt if dt.year > 2000 else None


def parse_container(value: str | None, *, utc: bool) -> datetime | None:
    """Container timestamps. QuickTime 'creationdate' carries a local offset, so its
    wall-clock time is kept as is; plain 'creation_time' is UTC and is converted to
    this machine's timezone."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.year <= 2000:  # 1904/1970 mean "unset"
        return None
    if utc:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone()
    return dt.replace(tzinfo=None)


def resolve_date(filename: str, embedded: datetime | None, embedded_source: str | None, mtime: float) -> tuple[datetime, str]:
    """Pick the most trustworthy capture time and say where it came from."""
    nd = parse_filename(filename)
    if nd and nd.whatsapp:
        # WhatsApp strips or rewrites embedded dates; the filename is the day it was sent.
        if nd.precise:
            return nd.when, "filename"
        if embedded and embedded.date() == nd.when.date():
            return embedded, embedded_source or "container"
        return nd.when + timedelta(hours=12, seconds=nd.seq), "filename"
    if embedded:
        return embedded, embedded_source or "container"
    if nd:
        return (nd.when if nd.precise else nd.when + timedelta(hours=12)), "filename"
    return datetime.fromtimestamp(mtime), "mtime"
