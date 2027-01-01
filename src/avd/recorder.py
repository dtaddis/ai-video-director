"""Sound recorded separately (a pocket recorder, a clip-on microphone), used where it is better than the camera's.

Recordings in the source folders are matched to the clips by ear, not by clock: the same words and
noises have to be there. For every clip a recording covers, how clearly each of them hears is kept
ten times a second, so any shot, wherever it is cut, can be given whichever is better just there.
The camera's own sound is kept unless the recording is clearly better. Before a recording is used
in the film its timing is checked again, against the very stretch of the clip it stands in for."""
from __future__ import annotations

import os
import sqlite3
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, db, drives
from .ingest import Track, _plain
from .media import AUDIO_EXT

SR = 16000
HOP, WINDOW = 160, 512  # a look at the sound every hundredth of a second
EDGES = (200, 400, 700, 1100, 1700, 2600, 4000)  # the pitches compared, in Hz
CHUNK = 1500  # frames of a clip looked for at once: 15 seconds
SHORTEST = 300  # a clip shorter than this is too little to recognise
BLOCK = 1 << 15
ALIKE = 0.35  # how alike two stretches must be to be worth a closer look (unrelated sound reaches about 0.25)
SURE = 8.0  # how sharply the two waveforms must lock together (unrelated sound reaches about 5)
SLACK = 0.25  # seconds either side in which the exact timing is looked for
BANDS = ((300, 1000), (1000, 2500), (2500, 6000))  # where speech is understood, in Hz
CLEARER = 4.0  # dB: how much clearer a recording must be before it takes over from the camera
STAGE = "recordings"
CHOICES = ("camera", "recorder")  # your choice for a shot; None leaves it to whichever is clearer


# ---------------------------------------------------------------- finding a clip in a recording

def features(x: np.ndarray) -> np.ndarray:
    """What a sound is like, a hundred times a second: how loud each range of pitch is, against
    its own average over the second around it, so that distance and volume do not matter."""
    n = max(0, (len(x) - WINDOW) // HOP + 1)
    out = np.zeros((n, len(EDGES) - 1), np.float32)
    if not n:
        return out
    hz = np.fft.rfftfreq(WINDOW, 1 / SR)
    bands = [np.flatnonzero((hz >= a) & (hz < b)) for a, b in zip(EDGES, EDGES[1:])]
    shape = np.hanning(WINDOW).astype(np.float32)
    for s in range(0, n, 20000):
        e = min(n, s + 20000)
        view = np.lib.stride_tricks.sliding_window_view(x[s * HOP:(e - 1) * HOP + WINDOW], WINDOW)[::HOP]
        power = np.abs(np.fft.rfft(view * shape, axis=1)) ** 2
        for j, idx in enumerate(bands):
            out[s:e, j] = np.log(power[:, idx].sum(axis=1) + 1e-7)
    k = 100
    total = np.cumsum(np.pad(out.astype(np.float64), ((k // 2 + 1, k // 2), (0, 0)), mode="edge"), axis=0)
    return (out - (total[k:] - total[:-k])[:n] / k).astype(np.float32)


def prepare(parts: list[np.ndarray], folder: Path) -> list[tuple[int, int]]:
    """Lay every recording's features end to end, with silence between, ready to be searched in
    one go, and leave them in files that the workers share. Returns where each one starts and ends."""
    spans, at = [], 0
    for p in parts:
        spans.append((at, at + len(p)))
        at += len(p) + CHUNK
    hay = np.zeros((at + BLOCK, len(EDGES) - 1), np.float32)
    for (a, b), p in zip(spans, parts):
        hay[a:b] = p
    step = BLOCK - CHUNK
    count = at // step + 1
    hay = np.pad(hay, ((0, max(0, (count - 1) * step + BLOCK - len(hay))), (0, 0)))
    blocks = np.lib.format.open_memmap(folder / "blocks.npy", "w+", np.complex64, (count, hay.shape[1], BLOCK // 2 + 1))
    for i in range(count):
        blocks[i] = np.fft.rfft(hay[i * step:i * step + BLOCK], axis=0).T
    blocks.flush()
    del blocks
    np.save(folder / "energy.npy", np.concatenate([[0.0], np.cumsum((hay.astype(np.float64) ** 2).sum(axis=1))]))
    return spans


def alike(chunk: np.ndarray, blocks: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """How alike the chunk is to the recordings at every position, from -1 to 1."""
    step = BLOCK - CHUNK
    want = np.conj(np.fft.rfft(chunk, BLOCK, axis=0)).T.astype(np.complex64)
    out = np.concatenate([np.fft.irfft((b * want).sum(axis=0), BLOCK)[:step] for b in blocks])
    n = min(len(out), len(energy) - 1 - len(chunk))
    power = energy[len(chunk):len(chunk) + n] - energy[:n]
    mine = float((chunk.astype(np.float64) ** 2).sum())
    return out[:n] / np.sqrt(np.maximum(power, 0.05 * mine) * mine + 1e-9)


def lock(long: np.ndarray, short: np.ndarray, rate: int) -> tuple[float, float]:
    """Where `short` sits inside `long`, in seconds, from the waveforms themselves, and how
    sharply they lock together there. `long` starts up to twice SLACK before `short` should."""
    n = 1 << int(np.ceil(np.log2(len(long) + len(short))))
    cross = np.fft.rfft(long, n) * np.conj(np.fft.rfft(short, n))
    hz = np.fft.rfftfreq(n, 1 / rate)
    cross = cross / (np.abs(cross) + 1e-9) * ((hz > 150) & (hz < 5000))
    found = np.fft.irfft(cross, n)[: int(2 * SLACK * rate) + 1]
    i = int(found.argmax())
    return i / rate, float(found[i] / (found.std() + 1e-12))


def levels(x: np.ndarray) -> np.ndarray:
    """Ten times a second: how loud each speech band is (dB above -110), and how much is clipped."""
    hop = SR // 10
    n = len(x) // hop
    f = x[: n * hop].reshape(n, hop)
    power = np.abs(np.fft.rfft(f * np.hanning(hop).astype(np.float32), axis=1)) ** 2 / hop ** 2
    hz = np.fft.rfftfreq(hop, 1 / SR)
    out = [np.clip(10 * np.log10(power[:, (hz >= a) & (hz < b)].sum(axis=1) + 1e-12) + 110, 1, 255) for a, b in BANDS]
    out.append(np.clip(1000 * (np.abs(f) > 0.985).mean(axis=1), 0, 255))
    return np.stack(out, axis=1).astype(np.uint8)


def clarity(lv: np.ndarray) -> float:
    """How far the voices (or whatever is loudest) stand out from what is always there (wind, hum,
    hiss), in dB, averaged over the ranges speech is understood in: a muffled recording scores
    low however quiet it is. Clipping counts against it."""
    b = lv[:, :3].astype(np.float32)
    hi, lo = np.percentile(b, [85, 10], axis=0)
    return float(np.clip(hi - lo, 0, 35).mean() - min(12.0, 0.4 * lv[:, 3].mean()))


_shared: dict = {}


def _start(folder: str, recs: list[dict], spans: list[tuple[int, int]]) -> None:
    _shared.update(recs=recs, spans=spans, blocks=np.load(Path(folder) / "blocks.npy", mmap_mode="r"),
                   energy=np.load(Path(folder) / "energy.npy", mmap_mode="r"))


def _hear(path: str) -> tuple[np.ndarray, float]:
    x = audio.read_audio(path, rate=SR).mean(axis=1)
    return features(x), len(x) / SR


def match(media_id: int, path: str) -> dict:
    """Every recording that has the same sound as this clip: where the clip starts in it, and what each hears."""
    x = audio.read_audio(path, rate=SR).mean(axis=1)
    f = features(x)
    if len(f) < SHORTEST:
        return {"media_id": media_id, "found": []}
    size = min(CHUNK, len(f))
    # The busiest quarter of a minute in each part of the clip: a recording may cover only some of it.
    busy = np.concatenate([[0.0], np.cumsum((f.astype(np.float64) ** 2).sum(axis=1))])
    score = busy[size:] - busy[:-size]
    parts = np.array_split(np.arange(len(score)), max(1, min(5, len(f) // (2 * size))))
    best: dict[int, tuple[float, float, float]] = {}
    for part in parts:
        a = int(part[score[part].argmax()])
        where = alike(f[a:a + size], _shared["blocks"], _shared["energy"])
        for k, (s, e) in enumerate(_shared["spans"]):
            here = where[s:max(s + 1, e - size // 2)]
            at = int(here.argmax()) if len(here) else 0
            if not len(here) or here[at] < ALIKE:
                continue
            t, seconds = at * HOP / SR, size * HOP / SR
            rec = audio.read_audio(_shared["recs"][k]["path"], t - SLACK, t + seconds + SLACK, rate=SR).mean(axis=1)
            shift, sure = lock(rec, x[a * HOP:a * HOP + int(seconds * SR)], SR)
            if sure >= SURE and sure > best.get(k, (0, 0, 0))[0]:
                best[k] = (sure, t - SLACK + shift - a * HOP / SR, float(here[at]))
    found = []
    for k, (sure, offset, score_) in best.items():
        r = _shared["recs"][k]
        t0, t1 = max(0.0, -offset), min(len(x) / SR, r["duration"] - offset)
        t0 = np.ceil(t0 * 10) / 10  # on the tenths the levels are kept at
        if t1 - t0 < 1.0:
            continue
        rec = audio.read_audio(r["path"], t0 + offset, t1 + offset, rate=SR).mean(axis=1)
        cam = x[int(round(t0 * SR)):int(round(t1 * SR))]
        a, b = levels(cam), levels(rec)
        n = min(len(a), len(b))
        found.append({"path": r["path"], "offset": offset, "sure": sure, "alike": score_, "t0": float(t0),
                      "levels": np.concatenate([a[:n], b[:n]], axis=1).tobytes()})
    return {"media_id": media_id, "found": found}


# ---------------------------------------------------------------- the scan step

def recordings(sources: list[str], music: list[str]) -> list[Path]:
    """Sound files in the source folders that are not the film's music."""
    tunes = {os.path.normcase(os.path.abspath(m)) for m in music}
    out = []
    for src in sources:
        for root, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            out += [Path(root, n) for n in files if os.path.splitext(n)[1].lower() in AUDIO_EXT and not n.startswith("._")
                    and os.path.normcase(os.path.abspath(os.path.join(root, n))) not in tunes]
    return sorted(set(out))


def _about(path: Path) -> dict | None:
    """A recording's length and format; None for a song (it names its album) or a file that cannot be read."""
    import av

    try:
        with av.open(str(path)) as c:
            if not c.streams.audio or not c.duration:
                return None
            a = c.streams.audio[0]
            if "album" in {k.lower() for k in c.metadata}:
                return None
            return {"path": str(path), "duration": c.duration / 1e6, "rate": a.rate, "channels": a.channels}
    except (av.error.FFmpegError, OSError):
        return None


def refresh(con: sqlite3.Connection, sources: list[str], music: list[str]) -> bool:
    """Bring the list of recordings in line with the folders. If it changed, every clip is matched
    again. False when a folder cannot be read now: what is known is then left alone."""
    if any(drives.drive_problem(s) for s in sources):
        return False
    now = {str(p): (p.stat().st_size, p.stat().st_mtime) for p in recordings(sources, music)}
    known = {r["path"]: (r["size"], r["mtime"]) for r in con.execute("SELECT path, size, mtime FROM recordings")}
    if now.keys() == known.keys() and all(a[0] == known[p][0] and abs(a[1] - known[p][1]) < 1 for p, a in now.items()):
        return True
    with ThreadPoolExecutor(8) as pool:
        about = list(pool.map(lambda p: _about(Path(p)), now))
    con.execute("DELETE FROM recordings")
    con.execute("DELETE FROM recorded")
    con.execute("DELETE FROM done WHERE stage = ?", (STAGE,))
    con.execute("DELETE FROM failed WHERE stage = ?", (STAGE,))
    for (p, (size, mtime)), a in zip(now.items(), about):  # one that cannot be used is kept, without a length, so it is not tried every time
        a = a or {"duration": None, "rate": None, "channels": None}
        con.execute("INSERT INTO recordings (path, size, mtime, duration, rate, channels) VALUES (?, ?, ?, ?, ?, ?)",
                    (p, size, mtime, a["duration"], a["rate"], a["channels"]))
    con.commit()
    return True


def run(con: sqlite3.Connection, sources: list[str], music: list[str], track: Track = _plain,
        workers: int = 4, limit: int | None = None) -> dict:
    """Match every clip with sound to the separate recordings."""
    nothing = {"recordings": 0, "processed": 0, "failed": 0, "matched": 0, "clearer": 0}
    if not refresh(con, sources, music):
        return nothing
    recs = [dict(r) for r in con.execute("SELECT * FROM recordings WHERE duration >= 3 ORDER BY duration DESC")]
    todo = db.pending(con, STAGE, "kind = 'video' AND has_audio = 1", readable=True)[:limit] if recs else []
    failed = 0
    if todo:
        with tempfile.TemporaryDirectory(prefix="avd-", ignore_cleanup_errors=True) as tmp:
            with ProcessPoolExecutor(max(1, workers)) as pool:
                parts = []
                for r, (f, seconds) in zip(recs, track(pool.map(_hear, [r["path"] for r in recs]), len(recs), "Listening to the recordings")):
                    parts.append(f)
                    r["duration"] = seconds  # as decoded: what a compressed file says of itself is only a guess
                spans = prepare(parts, Path(tmp))
            with ProcessPoolExecutor(max(1, workers), initializer=_start, initargs=(tmp, recs, spans)) as pool:
                jobs = {pool.submit(match, r["id"], r["path"]): r["id"] for r in todo}
                for job in track(as_completed(jobs), len(jobs), "Matching recordings to clips"):
                    mid = jobs[job]
                    try:
                        found = job.result()["found"]
                    except Exception as exc:  # noqa: BLE001  (one bad file must not stop the rest)
                        failed += 1
                        db.mark_failed(con, mid, STAGE, f"{type(exc).__name__}: {exc}")
                        con.commit()
                        continue
                    con.execute("DELETE FROM recorded WHERE media_id = ?", (mid,))
                    con.executemany("INSERT INTO recorded (media_id, path, start, sure, t0, levels) VALUES (?, ?, ?, ?, ?, ?)",
                                    [(mid, m["path"], m["offset"], m["sure"], m["t0"], m["levels"]) for m in found])
                    db.mark_done(con, mid, STAGE)
                    con.commit()
    matched, clearer = set(), set()
    for r in con.execute("SELECT r.media_id, r.levels FROM recorded r JOIN media m ON m.id = r.media_id WHERE m.missing = 0 AND m.error IS NULL"):
        matched.add(r["media_id"])
        lv = np.frombuffer(r["levels"], np.uint8).reshape(-1, 8)
        if clarity(lv[:, 4:]) - clarity(lv[:, :4]) >= CLEARER:
            clearer.add(r["media_id"])
    return {"recordings": len(recs), "processed": len(todo) - failed, "failed": failed, "matched": len(matched), "clearer": len(clearer)}


# ---------------------------------------------------------------- choosing for a shot

def choose(con: sqlite3.Connection, rows, settings: dict) -> dict[int, dict]:
    """For each shot that a recording covers from end to end, by the shot's id: the best recording,
    where the shot starts in it, how much clearer it is than the camera there (dB), and whether
    the film uses it. Your choice for a shot comes first."""
    ids = tuple({r["media_id"] for r in rows if r["kind"] == "video" and r["has_audio"]})
    known: dict[int, list] = {}
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        for m in con.execute(f"SELECT * FROM recorded WHERE media_id IN ({','.join('?' * len(part))})", part):
            known.setdefault(m["media_id"], []).append(m)
    out: dict[int, dict] = {}
    for r in rows:
        best = None
        for m in known.get(r["media_id"], []):
            lv = np.frombuffer(m["levels"], np.uint8).reshape(-1, 8)
            a, b = r["src_in"] - m["t0"], r["src_out"] - m["t0"]  # the shot, in the stretch both heard
            if a < -0.05 or b > len(lv) / 10 + 0.15:
                continue
            spare = max(0.0, (6.0 - (b - a)) / 2)  # a very short shot is judged with a little of what is around it
            part = lv[max(0, int((a - spare) * 10)):int(np.ceil((b + spare) * 10))]
            if len(part) < 5:
                continue
            gain = clarity(part[:, 4:]) - clarity(part[:, :4])
            if best is None or gain > best["gain"]:
                best = {"path": m["path"], "at": r["src_in"] + m["start"], "gain": gain}
        if best:
            choice = r["mic"] if r["mic"] in CHOICES else None
            best["used"] = choice == "recorder" or (choice is None and bool(settings.get("better_sound", True)) and best["gain"] >= CLEARER)
            out[r["id"]] = best
    return out


def line_up(camera: np.ndarray, path: str, at: float) -> float | None:
    """Exactly where the camera's sound (stereo, 48 kHz) sits in a recording that should have it at
    `at` seconds, checked at the start, middle and end; None if they do not agree, or nothing there
    is distinct enough to be sure of."""
    rate = audio.SR
    mono = camera.mean(axis=1)
    piece = min(len(mono), 6 * rate)
    if piece < rate // 2:
        return None
    starts = sorted({0, (len(mono) - piece) // 2, len(mono) - piece})
    shifts = []
    for s in starts:
        t = at + s / rate
        rec = audio.read_audio(path, t - SLACK, t + piece / rate + SLACK).mean(axis=1)
        shift, sure = lock(rec, mono[s:s + piece], rate)
        if sure >= SURE:
            shifts.append(shift - SLACK)
    if not shifts or max(shifts) - min(shifts) > 0.06:
        return None
    return at + float(np.median(shifts))


def settle(shots, fps: int, say: Callable[[str], None] = lambda s: None) -> None:
    """Check every recording the film is about to use against the clip it stands in for. One that
    cannot be read or does not line up is dropped, and the camera's own sound is heard instead."""
    todo = [s for s in shots if s.recording and not s.settled]

    def check(s) -> float | None:
        try:
            return line_up(audio.read_audio(s.path, s.src_in, s.src_in + s.frames / fps), s.recording, s.rec_in)
        except Exception:  # noqa: BLE001  (the recording is a refinement: never lose a render over one)
            return None

    with ThreadPoolExecutor(4) as pool:
        for s, at in zip(todo, pool.map(check, todo)):
            s.settled = True
            if at is None:
                say(f"{Path(s.recording).name} did not line up with {Path(s.path).name}: using the camera's sound")
                s.recording = None
            else:
                s.rec_in = at
