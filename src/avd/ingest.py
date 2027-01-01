"""Ingest: find media in the source folders, read its metadata, flag duplicates."""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

from . import colour, db, drives
from .dates import parse_container, parse_exif, parse_filename, resolve_date
from .media import PHOTO_EXT, VIDEO_EXT, fingerprint, oriented_bgr

Track = Callable[[Iterable, int, str], Iterable]

_SKIP_DIRS = {".thumbnails", ".trashed", "$recycle.bin", "system volume information", "__macosx"}
MIN_PHOTO_SIDE = 600  # shorter side in pixels; anything smaller is not usable in a film
_ISO6709 = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")


def _plain(items: Iterable, total: int, description: str) -> Iterable:
    return items


def iter_media(folder: Path) -> Iterator[tuple[Path, str]]:
    """Yield (path, kind) for every photo and video under a folder."""
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d.lower() not in _SKIP_DIRS and not d.startswith(".")]
        for name in files:
            if name.startswith("._"):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in VIDEO_EXT:
                yield Path(root, name), "video"
            elif ext in PHOTO_EXT:
                yield Path(root, name), "photo"


def quick_hash(path: Path, chunk: int = 1 << 20) -> str:
    """Fast identity hash: file size plus the first and last megabyte."""
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > 2 * chunk:
            f.seek(-chunk, os.SEEK_END)
            h.update(f.read(chunk))
    return h.hexdigest()


def probe_video(path: Path) -> dict:
    import av
    import cv2

    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError("no video stream")
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        md = {k.lower(): val for k, val in {**v.metadata, **c.metadata}.items()}
        duration = c.duration / 1e6 if c.duration else None
        info = {
            "width": v.codec_context.width,
            "height": v.codec_context.height,
            "duration": duration,
            "fps": float(v.average_rate) if v.average_rate else None,
            "has_audio": int(bool(c.streams.audio)),
            "rotation": 0,
            "fingerprint": None,
            "log": 0,
        }
        # One frame a third of the way in gives the rotation and a fingerprint for
        # spotting re-encoded copies (WhatsApp forwards of your own clips).
        target = (duration or 0) / 3
        if target > 0.5:
            c.seek(int(target * 1e6))
        for i, frame in enumerate(c.decode(v)):
            if frame.time is None or frame.time >= target or i > 300:
                info["rotation"] = int(getattr(frame, "rotation", 0) or 0) % 360
                gray = cv2.cvtColor(oriented_bgr(frame, 256), cv2.COLOR_BGR2GRAY)
                info["fingerprint"] = fingerprint(gray)
                break
        if info["rotation"] in (90, 270):
            info["width"], info["height"] = info["height"], info["width"]

        embedded = parse_container(md.get("com.apple.quicktime.creationdate"), utc=False)
        embedded = embedded or parse_container(md.get("creation_time"), utc=True)
        info["embedded"], info["embedded_source"] = embedded, "container"
        if m := _ISO6709.match(md.get("com.apple.quicktime.location.iso6709") or md.get("location") or ""):
            info["lat"], info["lon"] = float(m[1]), float(m[2])
        if colour.might_be_log(path.name, v.codec_context):
            info["log"] = int(colour.examine(path))
        make = md.get("com.apple.quicktime.make") or md.get("com.android.manufacturer")
        model = md.get("com.apple.quicktime.model") or md.get("com.android.model")
        info["camera"] = " ".join(x for x in (make, model) if x) or None
    return info


def _gps_degrees(value, ref) -> float | None:
    try:
        d, m, s = (float(x) for x in value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    deg = d + m / 60 + s / 3600
    return -deg if str(ref).upper() in ("S", "W") else deg


def probe_photo(path: Path) -> dict:
    from PIL import Image

    _register_heif()
    warnings.simplefilter("ignore", UserWarning)  # Pillow's advice about palette PNGs is not actionable here
    with Image.open(path) as im:
        width, height = im.size
        exif = im.getexif()
        orientation = exif.get(0x0112, 1)
        sub = exif.get_ifd(0x8769)
        gps = exif.get_ifd(0x8825)
        embedded = parse_exif(sub.get(0x9003)) or parse_exif(sub.get(0x9004)) or parse_exif(exif.get(0x0132))
        make, model = exif.get(0x010F), exif.get(0x0110)
        im.draft("L", (128, 128))
        gray = np.asarray(im.convert("L").resize((64, 64)))
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    info = {
        "width": width,
        "height": height,
        "rotation": {3: 180, 6: 270, 8: 90}.get(orientation, 0),
        "fingerprint": fingerprint(gray),
        "embedded": embedded,
        "embedded_source": "exif",
        "camera": " ".join(str(x).strip("\x00 ") for x in (make, model) if x) or None,
    }
    if gps:
        lat, lon = _gps_degrees(gps.get(2), gps.get(1)), _gps_degrees(gps.get(4), gps.get(3))
        if lat is not None and lon is not None and (lat, lon) != (0.0, 0.0):
            info["lat"], info["lon"] = lat, lon
    return info


_heif_ready = False


def _register_heif() -> None:
    global _heif_ready
    if not _heif_ready:
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        _heif_ready = True


COLUMNS = (
    "path", "kind", "size", "mtime", "quick_hash", "fingerprint", "captured_at", "date_source", "origin", "camera",
    "width", "height", "rotation", "duration", "fps", "has_audio", "lat", "lon", "error", "log",
)


def probe(path: Path, kind: str) -> dict:
    """Everything ingest records about one file. Never raises: failures land in 'error'."""
    st = path.stat()
    rec = dict.fromkeys(COLUMNS)
    rec.update(path=str(path), kind=kind, size=st.st_size, mtime=st.st_mtime, rotation=0, has_audio=0)
    embedded = source = None
    try:
        rec["quick_hash"] = quick_hash(path)
        info = probe_video(path) if kind == "video" else probe_photo(path)
        embedded, source = info.pop("embedded"), info.pop("embedded_source")
        rec.update(info)
        if kind == "photo" and min(rec["width"], rec["height"]) < MIN_PHOTO_SIDE:
            rec["error"] = f"skipped: too small ({rec['width']}x{rec['height']})"  # stickers, icons, thumbnails
    except Exception as exc:  # unreadable or corrupt file: record it and move on
        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    when, rec["date_source"] = resolve_date(path.name, embedded, source, st.st_mtime)
    rec["captured_at"] = when.isoformat(timespec="seconds")
    nd = parse_filename(path.name)
    rec["origin"] = "whatsapp" if nd and nd.whatsapp else ("camera" if rec["camera"] else "unknown")
    return rec


OUTSIDE = "skipped: outside the project's dates"


def apply_date_range(con: sqlite3.Connection, date_from: str | None, date_to: str | None) -> int:
    """Set aside everything taken before `date_from` or after `date_to` (both YYYY-MM-DD,
    inclusive, either may be empty). Nothing is deleted: widening the dates brings it back."""
    con.execute("UPDATE media SET error = NULL WHERE error = ?", (OUTSIDE,))
    if date_from:
        con.execute("UPDATE media SET error = ? WHERE error IS NULL AND captured_at < ?", (OUTSIDE, date_from))
    if date_to:
        con.execute("UPDATE media SET error = ? WHERE error IS NULL AND captured_at > ?", (OUTSIDE, date_to + "T23:59:59"))
    return con.execute("SELECT COUNT(*) FROM media WHERE error = ? AND missing = 0", (OUTSIDE,)).fetchone()[0]


def ingest(con: sqlite3.Connection, sources: list[str], track: Track = _plain,
           date_from: str | None = None, date_to: str | None = None) -> dict:
    """Bring the library in line with what is on disk. Returns counts."""
    found: dict[str, str] = {}
    unreachable: dict[str, str] = {}  # source folder -> why its drive cannot be read
    for src in sources:
        why = drives.drive_problem(src)
        if why:
            unreachable[src] = why  # a locked or unplugged drive: leave what we know about it alone
            continue
        for path, kind in iter_media(Path(src)):
            found[str(path)] = kind
    known = {r["path"]: r for r in con.execute("SELECT id, path, size, mtime FROM media")}

    todo = []
    for p in found:
        row = known.get(p)
        if row is None:
            todo.append(p)
        else:
            st = os.stat(p)
            if st.st_size != row["size"] or abs(st.st_mtime - row["mtime"]) > 1:
                todo.append(p)

    placeholders = ", ".join(f":{c}" for c in COLUMNS)
    updates = ", ".join(f"{c} = excluded.{c}" for c in COLUMNS if c != "path")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = pool.map(lambda p: probe(Path(p), found[p]), todo)
        for rec in track(results, len(todo), "Reading metadata"):
            if rec["path"] in known:
                db.reset_media(con, known[rec["path"]]["id"])
            con.execute(
                f"INSERT INTO media ({', '.join(COLUMNS)}) VALUES ({placeholders}) "
                f"ON CONFLICT(path) DO UPDATE SET {updates}",
                rec,
            )
    def on_unreachable(p: str) -> bool:
        return any(Path(p).is_relative_to(src) for src in unreachable)

    gone = [p for p in known if p not in found and not on_unreachable(p)]
    con.execute("UPDATE media SET missing = 0")
    con.executemany("UPDATE media SET missing = 1 WHERE path = ?", [(p,) for p in gone])
    outside = apply_date_range(con, date_from, date_to)
    dupes = dedupe(con)
    con.commit()
    return {"found": len(found), "new_or_changed": len(todo), "missing": len(gone), "duplicates": dupes, "outside": outside,
            "unreachable": sorted(set(unreachable.values()))}


def dedupe(con: sqlite3.Connection, photo_match: float = 0.98, video_match: float = 0.95) -> int:
    """Mark exact and near-identical copies, keeping the best version of each.
    Near-identical means the same picture at a different size or compression
    (photo) or the same clip re-encoded (video, which must also match in length)."""
    con.execute("UPDATE media SET duplicate_of = NULL")
    rows = con.execute(
        "SELECT id, kind, quick_hash, fingerprint, width, height, size, duration, origin FROM media "
        "WHERE missing = 0 AND error IS NULL"
    ).fetchall()
    parent = {r["id"]: r["id"] for r in rows}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        parent[find(a)] = find(b)

    by_hash: dict[str, int] = {}
    for r in rows:
        if r["quick_hash"]:
            if r["quick_hash"] in by_hash:
                union(r["id"], by_hash[r["quick_hash"]])
            else:
                by_hash[r["quick_hash"]] = r["id"]

    for kind, match in (("photo", photo_match), ("video", video_match)):
        group = [r for r in rows if r["kind"] == kind and r["fingerprint"]]
        if len(group) < 2:
            continue
        prints = np.array([np.frombuffer(r["fingerprint"], dtype=np.float32) for r in group])
        for start in range(0, len(group), 2000):  # chunked to bound memory
            sims = prints[start:start + 2000] @ prints.T
            for i, j in zip(*np.nonzero(sims >= match)):
                i += start
                if j <= i:
                    continue
                a, b = group[i], group[j]
                if kind == "video" and abs((a["duration"] or 0) - (b["duration"] or 0)) > 1.0:
                    continue
                if (kind == "photo" and a["origin"] == b["origin"] == "camera"
                        and (a["width"], a["height"]) == (b["width"], b["height"])):
                    continue  # two shots taken moments apart, not copies: choosing between them comes later
                union(a["id"], b["id"])

    groups: dict[int, list] = {}
    for r in rows:
        groups.setdefault(find(r["id"]), []).append(r)
    count = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        # Prefer the original over a WhatsApp copy, then more pixels, then the bigger file.
        keeper = max(members, key=lambda r: (r["origin"] != "whatsapp", (r["width"] or 0) * (r["height"] or 0), r["size"]))
        for r in members:
            if r["id"] != keeper["id"]:
                con.execute("UPDATE media SET duplicate_of = ? WHERE id = ?", (keeper["id"], r["id"]))
                count += 1
    return count
