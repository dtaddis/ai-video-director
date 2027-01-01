"""Flat "Log" footage, as some drones record it, brought back to normal colour.

A Log picture keeps detail in the sky and the shadows by recording everything grey and low in
contrast, for someone to grade later. Cut among ordinary clips it just looks washed out. One fixed
look puts it right: black set back to black, contrast lifted through the middle, the brightest parts
eased off rather than clipped, and a little more colour. It is a stand-in for the maker's own
conversion, not a copy of it, and the same one is used in the film and in the app's preview."""
from __future__ import annotations

import functools
import hashlib
import os
import re
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

SATURATION = 1.3
# The look: brightness in, brightness out (0 to 1), smoothed between.
_IN = (0.0, 0.085, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92, 1.0)
_OUT = (0.0, 0.01, 0.11, 0.30, 0.52, 0.72, 0.87, 0.96, 1.0)
LUMA = np.array([0.2126, 0.7152, 0.0722])
LOOKS = ("log", "plain")  # your choice for a clip; None leaves it to what the file says

_DJI = re.compile(r"^dji[_ -]", re.I)
DARKEST = 95  # of 1023: Log has nothing darker to speak of, where ordinary footage has real blacks (64)


@functools.lru_cache(maxsize=1)
def curve(points: int = 33) -> tuple[float, ...]:
    """The look's brightness curve at evenly spaced points."""
    grid = np.linspace(0, 1, 4096)
    k = np.hanning(401)
    smooth = np.convolve(np.pad(np.interp(grid, _IN, _OUT), 200, mode="edge"), k / k.sum(), "valid")
    return tuple(round(float(v), 4) for v in np.interp(np.linspace(0, 1, points), grid, smooth))


def graded(rgb: np.ndarray) -> np.ndarray:
    """The look, applied to colours from 0 to 1 (red, green, blue last)."""
    table = curve()
    bent = np.interp(rgb, np.linspace(0, 1, len(table)), table)
    grey = (bent @ LUMA)[..., None]
    return np.clip(grey + (bent - grey) * SATURATION, 0.0, 1.0)


@functools.lru_cache(maxsize=1)
def cube() -> str:
    """The look as a .cube file, for the video library's own colour filter. Written once to the temporary folder."""
    n = 33
    axis = np.linspace(0, 1, n)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")  # red changes fastest, as the format asks
    rows = graded(np.stack([r, g, b], axis=-1)).reshape(-1, 3)
    text = f"LUT_3D_SIZE {n}\n" + "\n".join("%.5f %.5f %.5f" % tuple(row) for row in rows) + "\n"
    path = Path(tempfile.gettempdir()) / f"avd-log-{hashlib.sha1(text.encode()).hexdigest()[:12]}.cube"
    if not path.exists():
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        part.write_text(text, encoding="ascii")
        part.replace(path)
    return str(path)


class Grader:
    """Turns Log frames into normal BGR pictures, working from all the bits the camera recorded."""

    def __init__(self):
        self.graph = self.key = None

    def __call__(self, frame, width: int, height: int) -> np.ndarray:
        from av.filter import Graph

        deep = frame.reformat(width=width, height=height, format="gbrp16le")
        if self.key != (width, height):
            g = Graph()
            chain = [g.add_buffer(width=width, height=height, format=deep.format, time_base=frame.time_base),
                     g.add("lut3d", file=cube()), g.add("format", pix_fmts="bgr24"), g.add("buffersink")]
            for a, b in zip(chain, chain[1:]):
                a.link_to(b)
            g.configure()
            self.graph, self.key = g, (width, height)
        self.graph.push(deep)
        return self.graph.pull().to_ndarray()


def might_be_log(name: str, codec_context) -> bool:
    """What the file says of itself. Drones do not write that footage is Log, but they give it away:
    ten bits a colour, and no colour standard named (ordinary and HDR footage names one). Most drone
    footage is ordinary, and stops here."""
    cc = codec_context
    return bool(_DJI.match(name)) and "10" in (cc.pix_fmt or "") and int(cc.color_trc) == 2 and int(cc.color_primaries) == 2


def examine(path: str | Path) -> bool:
    """Whether a video is Log: the file must allow it, and then the picture must bear it out. Log
    has no true blacks, ever, so moments all through the clip are looked at and one is enough to
    rule it out; a single hazy view of the sky would prove nothing."""
    import av

    with av.open(str(path)) as c:
        v = c.streams.video[0]
        if not might_be_log(Path(path).name, v.codec_context):
            return False
        v.thread_type = "AUTO"
        seen = 0
        for part in (0.1, 0.3, 0.5, 0.7, 0.9):
            c.seek(int((c.duration or 0) * part))
            frame = next(c.decode(v), None)
            if frame is None:
                continue
            luma = frame.reformat(format="yuv420p10le").to_ndarray()[:frame.height]
            if float(np.percentile(luma[::8, ::8], 0.1)) < DARKEST:
                return False
            seen += 1
    return seen > 0


def note_log(con: sqlite3.Connection) -> int:
    """Libraries from before this was looked for: examine the videos not yet checked. Returns how
    many turned out to be Log. Those on a drive that is not there wait for it."""
    from . import drives

    there: dict[str, bool] = {}
    found = []
    for r in con.execute("SELECT id, path FROM media WHERE kind = 'video' AND log IS NULL AND error IS NULL AND missing = 0").fetchall():
        name = Path(r["path"]).name
        if not _DJI.match(name):  # no need to open it
            found.append((0, r["id"]))
            continue
        anchor = Path(r["path"]).anchor
        if anchor not in there:
            there[anchor] = drives.drive_problem(r["path"]) is None
        if not there[anchor]:
            continue
        try:
            found.append((int(examine(r["path"])), r["id"]))
        except Exception:  # noqa: BLE001  (unreadable: leave its colour alone)
            found.append((0, r["id"]))
    if found:
        con.executemany("UPDATE media SET log = ? WHERE id = ?", found)
        con.commit()
    return sum(on for on, _ in found)


def is_log(row, settings: dict) -> bool:
    """Whether this clip's colour is corrected: your choice for it, or else what was found, if the project allows it."""
    if row["kind"] != "video":
        return False
    if row["look"] in LOOKS:
        return row["look"] == "log"
    return bool(settings.get("fix_log", True)) and bool(row["log"])
