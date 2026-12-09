"""Moments: what happens in a clip, and exactly when, so the film can cut on it.

The first description of a clip sees a frame every few seconds. That is enough to know a
present is being opened, not to catch the first rip of the paper or the shriek after it.
So the app looks again, closely, where it matters:

1. Instants worth a look are found cheaply: sounds (laughter, a shriek, cheering, paper
   tearing, a sudden noise), bursts of movement in the picture while the camera is still,
   and the moment the first description thought best.
2. Around each instant the vision model on this computer is shown frames 0.4 seconds apart,
   stamped with their times, and logs the beats: setup, action, reaction, payoff, each with
   its time to within half a second. No picture leaves the computer.
3. Beats become shots the way an editor cuts them: in on the setup, or a beat before the
   action; out once the reaction has played and its laughter has died down; never in the
   middle of someone's sentence when it can be helped."""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import llm, sounds

KINDS = ["setup", "action", "reaction", "payoff", "other"]
LOOK_BEFORE, LOOK_AFTER = 2.0, 3.0  # seconds looked at around an instant
MAX_LOOK = 8.0  # instants close together share one look, up to this long
FRAME_STEP = 0.4  # seconds between the frames of a close look
MAX_FRAMES = 16  # four pictures of four
MAX_BEATS = 8  # kept from one look, the strongest
LOOK_STAGE = "look2"  # bumped when looking changes, so clips are looked at again
FRAME_SIDE = 512  # pixels on the long side of each frame (four to a picture)
LEAD = 1.2  # a shot starts this long before an action that has no setup
HOLD = 1.5  # and runs this long after the last reaction
SHORTEST, LONGEST = 2.5, 12.0  # seconds a moment shot may last
GAP = 3.0  # beats further apart than this are separate moments

LOOK_SYSTEM = """You are an assistant film editor logging a family's home video moment by moment, so the editor can cut on the exact instant something happens. The frames are from one continuous shot, in time order, each stamped with its time in seconds from the start of the recording. They are laid out four to a picture, read left to right then top to bottom.

List the beats: each moment where something new happens or changes. Usually two to six in a stretch; never a beat for a frame where nothing has changed since the last one. For each beat give:
- t: the stamp of the first frame where it can be seen, in seconds (for example 7.6).
- kind: setup (what is about to happen: a present held, a child lining up a kick, candles lit, a face waiting), action (the thing itself: paper ripped, candles blown out, the jump, the kick, the first step), reaction (people responding: a squeal, a laugh, a hug, hands to the face, tears, a look of surprise or fear), payoff (the result shown: the present held up, the ball in the net), or other (nothing in particular: someone walks past, the camera moves on).
- what: at most 14 words, concrete and visual: who does exactly what, and how. Not "opens a present" but "rips the red paper off in one pull".
- who: the person, by name only if the description below names them and you can tell it is them; otherwise briefly ("the girl in the red dress").
- strength: 1 to 5, how much an editor would want this instant in the film. 5 is the key instant of a big occasion or a strong, real reaction; most beats are 2 or 3.
Beats are what is seen. The sounds and words listed only help you place them in time. Describe only what the frames show. Never invent what happens between frames. A black square with no time stamp is empty space in the layout, not part of the video. If nothing happens, give one 'other' beat describing the shot.
Also give framing (wide, medium or close-up) and camera (steady, moving or shaky)."""

LOOK_SCHEMA = llm.obj(
    framing={"type": "string", "enum": ["wide", "medium", "close-up"]},
    camera={"type": "string", "enum": ["steady", "moving", "shaky"]},
    beats={"type": "array", "items": llm.obj(
        t={"type": "number"}, kind={"type": "string", "enum": KINDS}, what={"type": "string"},
        who={"type": "string"}, strength={"type": "integer", "minimum": 1, "maximum": 5})},
)


@dataclass
class Instant:
    t: float
    score: float
    why: list[str] = field(default_factory=list)


@dataclass
class Shot:
    """A stretch of a clip cut around one moment."""
    media_id: int
    src_in: float
    src_out: float
    strength: int
    label: str  # the beats, in order: what happens
    heard: bool  # its own sound carries it (a reaction you hear, or words said whole)
    kinds: list[str] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return self.src_out - self.src_in


# ---------------------------------------------------------------- instants

def motion_spikes(sig) -> list[tuple[float, float]]:
    """Moments the picture changes suddenly while the camera holds still: someone moves."""
    t = np.asarray(sig["t"])
    if len(t) < 12:
        return []
    rate = float(sig["rate"]) if "rate" in sig else 1.0 / max(1e-3, float(np.median(np.diff(t))))
    shift = np.asarray(sig["shift"])
    speed = np.hypot(shift[:, 0], shift[:, 1]) * rate
    diff = np.asarray(sig["diff"])
    calm = speed < 0.25
    if calm.sum() < 8:
        return []
    med = float(np.median(diff[calm]))
    mad = float(np.median(np.abs(diff[calm] - med))) * 1.4826 + 1e-3
    z = (diff - med) / mad
    out: list[tuple[float, float]] = []
    for i in np.argsort(-z):
        if z[i] < 4.0 or len(out) >= 12:
            break
        if calm[i] and all(abs(t[i] - u) >= 2.0 for u, _ in out):
            out.append((float(t[i]), float(z[i])))
    return out


def instants(media: sqlite3.Row, root: Path, heard: list, described: list[dict], signals: str | None) -> list[Instant]:
    """Instants in one clip worth a close look, best first."""
    duration = media["duration"] or 0.0
    found: list[Instant] = []
    for r in heard:
        if r["label"] in sounds.REACTION_WORDS:
            found.append(Instant(r["t0"], 1.0 + r["score"], [r["label"]]))
        elif r["label"] == sounds.SUDDEN:
            found.append(Instant(r["t0"], 0.5 + min(0.3, (r["score"] - 12) / 40), [r["label"]]))
        else:
            found.append(Instant(r["t0"], 0.8 + r["score"], [r["label"]]))
    if signals and (root / signals).exists():
        try:
            for t, z in motion_spikes(np.load(root / signals)):
                found.append(Instant(t, 0.4 + min(0.3, z / 20), ["movement"]))
        except (OSError, ValueError, KeyError):
            pass
    for d in described:
        best = d.get("best_moment")
        if isinstance(best, (int, float)) and d.get("interest", 0) >= 3 and 0 <= best <= duration:
            found.append(Instant(float(best), 0.4 + 0.1 * d["interest"], ["the best moment in its description"]))
    # Instants close together are one: keep the strongest's time, and every reason.
    found.sort(key=lambda i: -i.score)
    merged: list[Instant] = []
    for i in found:
        i.t = min(max(0.0, i.t), max(0.0, duration - 0.2))
        near = next((m for m in merged if abs(m.t - i.t) <= 2.5), None)
        if near:
            near.why += [w for w in i.why if w not in near.why]
        else:
            merged.append(i)
    return merged


def windows(found: list[Instant], duration: float, cap: int) -> list[tuple[float, float]]:
    """The stretches to look at: around the strongest instants, neighbours sharing one look."""
    chosen = sorted(found[:cap], key=lambda i: i.t)
    out: list[list[float]] = []
    for i in chosen:
        a, b = max(0.0, i.t - LOOK_BEFORE), min(duration, i.t + LOOK_AFTER)
        if out and a <= out[-1][1] and b - out[-1][0] <= MAX_LOOK:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(a, 2), round(b, 2)) for a, b in out if b - a >= 1.0]


def looks_per_clip(duration: float) -> int:
    return max(1, min(6, math.ceil(duration / 15)))


# ---------------------------------------------------------------- the close look

def frames_at(path: str, times: list[float], side: int = FRAME_SIDE) -> list[tuple[float, bytes]]:
    """The frames nearest the given times (seconds from the start), as stamped JPEG bytes."""
    import av
    import cv2

    from .media import oriented_bgr

    out: list[tuple[float, bytes]] = []
    want = sorted(times)
    if not want:
        return out
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        start = float(v.start_time * v.time_base) if v.start_time is not None else 0.0
        try:
            c.seek(int(max(0.0, want[0] - 1.0 + start) / v.time_base), stream=v, backward=True)
        except av.error.FFmpegError:
            pass
        k = 0
        for frame in c.decode(v):
            if frame.time is None:
                continue
            t = frame.time - start
            while k < len(want) and t >= want[k] - 0.02:
                ok, buf = cv2.imencode(".jpg", oriented_bgr(frame, side), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    out.append((round(t, 2), buf.tobytes()))
                k += 1
            if k >= len(want):
                break
    return out


def job(con: sqlite3.Connection, media: sqlite3.Row, a: float, b: float, about: str) -> dict:
    """One close look: the frames from a to b, and what is known about them as text."""
    n = int(min(MAX_FRAMES, max(8, math.ceil((round((b - a) / FRAME_STEP) + 1) / 4) * 4)))  # whole pictures of four
    times = list(np.linspace(a, b, n))
    heard = sounds.heard(sounds.for_media(con, media["id"]), a, b, sudden_too=True)
    said = con.execute("SELECT t0, t1, text FROM speech WHERE media_id = ? AND t1 > ? AND t0 < ? ORDER BY t0", (media["id"], a, b)).fetchall()
    lines = "\n".join(f"  {s['t0']:.1f}s to {s['t1']:.1f}s: \"{s['text'].strip()}\"" for s in said)[:800]
    text = (f"A family's own video, {media['duration'] or 0:.0f} seconds long. This is the stretch from {a:.1f}s to {b:.1f}s.\n"
            + (f"The whole clip was described earlier as: {about}\n" if about else "")
            + ("Sounds heard: " + ", ".join(heard) + ".\n" if heard else "")
            + (f"Words said:\n{lines}\n" if lines else "")
            + "Log the beats.")
    return {"media_id": media["id"], "path": media["path"], "t0": a, "t1": b, "times": times, "text": text}


def look(ep: llm.Endpoint, j: dict) -> dict:
    """Run one close look. Never raises: a failure comes back as {'error': ...}."""
    from .understand import grids

    try:
        frames = frames_at(j["path"], j["times"])
        if not frames:
            raise ValueError("no frames could be read")
        images = grids([f for _, f in frames], [f"{t:.1f}s" for t, _ in frames])
        text = j["text"].replace("Log the beats.", f"{len(frames)} frames follow, at: {', '.join(f'{t:.1f}s' for t, _ in frames)}.\nLog the beats.")
        data = llm.chat(ep, LOOK_SYSTEM, text, images=images, schema=LOOK_SCHEMA, max_tokens=900, num_ctx=8192)
        return {"media_id": j["media_id"], "t0": j["t0"], "t1": j["t1"], "data": clean(data, j["t0"], j["t1"])}
    except Exception as exc:  # noqa: BLE001
        return {"media_id": j["media_id"], "t0": j["t0"], "t1": j["t1"], "error": f"{type(exc).__name__}: {exc}"[:300]}


def clean(data: dict, a: float, b: float) -> dict:
    """The model's log, held to what can be trusted: times inside the stretch, known kinds."""
    beats = []
    for x in data.get("beats") or []:
        try:
            t = float(x.get("t"))
        except (TypeError, ValueError):
            continue
        what = " ".join(str(x.get("what") or "").split())[:120]
        if not what:
            continue
        beats.append({"t": round(min(b, max(a, t)), 2), "kind": x.get("kind") if x.get("kind") in KINDS else "other",
                      "what": what, "who": " ".join(str(x.get("who") or "").split())[:60],
                      "strength": int(min(5, max(1, x.get("strength") or 2)))})
    beats.sort(key=lambda x: x["t"])
    # The same thing said again for the next frames is not a new beat.
    kept: list[dict] = []
    for x in beats:
        if kept and _same(kept[-1]["what"], x["what"]):
            kept[-1]["strength"] = max(kept[-1]["strength"], x["strength"])
            continue
        kept.append(x)
    if len(kept) > MAX_BEATS:
        best = sorted(kept, key=lambda x: (-x["strength"], x["kind"] == "other", x["t"]))[:MAX_BEATS]
        kept = [x for x in kept if x in best]
    beats = kept
    return {"framing": data.get("framing") or "", "camera": data.get("camera") or "", "beats": beats}


def _same(a: str, b: str) -> bool:
    """Two beats that say much the same words."""
    wa, wb = set(a.lower().strip(".").split()), set(b.lower().strip(".").split())
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= 0.7


def label_for(beats: list[dict]) -> str:
    """What happens in a shot, in a line: how it starts, the action, and the reaction."""
    if not beats:
        return ""
    def strongest(kinds):
        found = [x for x in beats if x["kind"] in kinds]
        return max(found, key=lambda x: (x["strength"], -x["t"])) if found else None
    setup = next((x for x in beats if x["kind"] == "setup"), None)
    picks = [setup, strongest(("action",)), strongest(("reaction", "payoff"))]
    picks = [x for x in picks if x] or [max(beats, key=lambda x: x["strength"])]
    seen = []
    for x in sorted(picks, key=lambda x: x["t"]):
        if x not in seen:
            seen.append(x)
    return " → ".join(x["what"].rstrip(".") for x in seen)[:240]


def look_at(con: sqlite3.Connection, root: Path, settings: dict, media_ids: list[int],
            progress: Callable[[float, str], None] | None = None, note: Callable[[str], None] | None = None) -> dict:
    """Look closely at these clips (those not looked at already), on this computer."""
    from concurrent.futures import ThreadPoolExecutor

    from . import db, understand

    deep = full_looks(settings)
    stage = LOOK_STAGE if deep else LOOK_STAGE + "q"  # a quick look covers one instant; a fuller scan looks again
    done = {r[0] for r in con.execute("SELECT media_id FROM done WHERE stage IN (?, ?)", (LOOK_STAGE, stage))}
    wanted = [m for m in dict.fromkeys(media_ids) if m not in done]
    if not wanted:
        return {"clips": 0, "looks": 0, "failed": 0}
    marks = ",".join("?" * len(wanted))
    con.execute(f"DELETE FROM looks WHERE media_id IN ({marks})", wanted)  # an older look is replaced whole
    con.commit()
    rows = {r["id"]: r for r in con.execute(
        f"SELECT m.*, v.signals FROM media m LEFT JOIN visual v ON v.media_id = m.id WHERE m.id IN ({marks}) AND m.kind = 'video'", wanted)}
    described = understand.for_media(con)
    jobs: list[dict] = []
    for mid in wanted:
        m = rows.get(mid)
        if m is None or not Path(m["path"]).exists():
            continue
        info = described.get(mid) or {}
        found = instants(m, root, sounds.for_media(con, mid), info.get("parts", []), m["signals"])
        if not found:
            found = [Instant((m["duration"] or 0) / 2, 0.1, ["the middle"])]
        cap = looks_per_clip(m["duration"] or 0.0) if deep else 1  # quick: the strongest instant only
        for a, b in windows(found, m["duration"] or 0.0, cap):
            jobs.append(job(con, m, a, b, (info.get("summary") or "")[:400]))
    if not jobs:
        return {"clips": 0, "looks": 0, "failed": 0}
    ep = llm.endpoint(settings, "vision")
    failed = 0
    per_clip: dict[int, list[dict]] = {}
    for j in jobs:
        per_clip.setdefault(j["media_id"], []).append(j)
    finished = 0
    with ThreadPoolExecutor(max_workers=int(settings.get("describe_parallel", 2))) as pool:
        for k, res in enumerate(pool.map(lambda j: look(ep, j), jobs), start=1):
            if "error" in res:
                failed += 1
            else:
                con.execute("INSERT OR REPLACE INTO looks (media_id, t0, t1, data, model) VALUES (?, ?, ?, ?, ?)",
                            (res["media_id"], res["t0"], res["t1"], json.dumps(res["data"]), ep.model))
            left = per_clip[res["media_id"]]
            left.pop(0)
            if not left:
                db.mark_done(con, res["media_id"], stage)
                finished += 1
            con.commit()
            if progress:
                progress(k / len(jobs), f"Looking closely: {k} of {len(jobs)} moments, in {finished} of {len(per_clip)} clips")
    if note:
        note(f"Looked closely at {len(jobs) - failed} moments in {len(per_clip)} clips" + (f" ({failed} could not be read)" if failed else ""))
    return {"clips": len(per_clip), "looks": len(jobs), "failed": failed}


# ---------------------------------------------------------------- beats to shots

def beats(con: sqlite3.Connection, media_ids: list[int] | None = None) -> dict[int, list[dict]]:
    """Every beat logged, per clip, in time order (with the framing of the look it came from)."""
    out: dict[int, list[dict]] = {}
    for r in con.execute("SELECT media_id, data FROM looks ORDER BY media_id, t0"):
        if media_ids is not None and r["media_id"] not in media_ids:
            continue
        data = json.loads(r["data"])
        for b in data.get("beats", []):
            out.setdefault(r["media_id"], []).append({**b, "framing": data.get("framing", ""), "camera": data.get("camera", "")})
    for mid, bs in out.items():
        bs.sort(key=lambda b: b["t"])
        kept: list[dict] = []
        for b in bs:  # neighbouring looks can log the same beat twice
            if kept and abs(kept[-1]["t"] - b["t"]) < 0.4 and kept[-1]["kind"] == b["kind"]:
                if b["strength"] > kept[-1]["strength"]:
                    kept[-1] = b
                continue
            kept.append(b)
        out[mid] = kept
    return out


def _sentence_edges(words, a: float, b: float) -> tuple[float, float]:
    """Move a and b out to the edges of the sentences they would cut into, when that is near."""
    from .script import _ends

    if not words:
        return a, b
    inside = [k for k, w in enumerate(words) if w[1] > a + 0.05 and w[0] < b - 0.05]
    if inside:
        k = inside[0]
        while k > 0 and not _ends(words, k - 1) and a - words[k - 1][0] <= 3.0:
            k -= 1
        if words[k][0] < a:  # a little room before the first word, never reaching into the one before
            a = max(words[k][0] - 0.15, words[k - 1][1] + 0.05) if k > 0 else words[k][0] - 0.15
        k = inside[-1]
        while k + 1 < len(words) and not _ends(words, k) and words[k + 1][1] - b <= 4.0:
            k += 1
        if words[k][1] > b:
            b = min(words[k][1] + 0.25, words[k + 1][0] - 0.05) if k + 1 < len(words) else words[k][1] + 0.25
    return a, b


def shots(bs: list[dict], media_id: int, duration: float, words=None, heard_rows=None) -> list[Shot]:
    """Beats grouped into moments, each cut as an editor would cut it."""
    from .edit import cut_off

    words = words or []
    heard_rows = heard_rows or []
    groups: list[list[dict]] = []
    for b in bs:
        if groups and b["t"] - groups[-1][-1]["t"] <= GAP:
            groups[-1].append(b)
        else:
            groups.append([b])
    out: list[Shot] = []
    for g in groups:
        strength = max(b["strength"] for b in g)
        live = [b for b in g if b["kind"] in ("action", "reaction", "payoff")]
        if not live and strength < 3:
            continue
        first = live[0] if live else g[0]
        setup = [b for b in g if b["kind"] == "setup" and b["t"] <= first["t"] and first["t"] - b["t"] <= 4.0]
        a = setup[0]["t"] - 0.3 if setup else first["t"] - LEAD
        last = (live or g)[-1]
        b = last["t"] + HOLD
        # Let a reaction you can hear play out: out after the laughter, not in the middle of it.
        for r in heard_rows:
            if r["label"] in sounds.REACTION_WORDS and r["t0"] <= b and r["t1"] >= a:
                b = max(b, min(r["t1"] + 0.3, last["t"] + 5.0))
        if b - a < SHORTEST:
            b = a + SHORTEST
        if b - a > LONGEST:
            b = a + LONGEST
        a, b = max(0.0, a), min(duration, b)
        a2, b2 = _sentence_edges(words, a, b)
        if b2 - a2 <= LONGEST + 4.0:
            a, b = max(0.0, a2), min(duration, b2)
        if b - a < 1.5:
            continue
        reaction_heard = any(r["label"] in sounds.REACTION_WORDS and r["t1"] > a and r["t0"] < b for r in heard_rows)
        talk_inside = any(w[1] > a and w[0] < b for w in words)
        heard = (reaction_heard or talk_inside) and not cut_off(words, a, b)
        kinds = [x["kind"] for x in g if a - 0.1 <= x["t"] <= b + 0.1]
        label = label_for([x for x in g if a - 0.1 <= x["t"] <= b + 0.1])
        out.append(Shot(media_id, round(a, 2), round(b, 2), strength, label, heard, kinds))
    return out


def shots_for(con: sqlite3.Connection, media_ids: list[int] | None = None) -> dict[int, list[Shot]]:
    """The moment shots of every clip looked at closely."""
    from .script import clip_words

    logged = beats(con, media_ids)
    if not logged:
        return {}
    marks = ",".join("?" * len(logged))
    durations = {r["id"]: r["duration"] or 0.0 for r in con.execute(f"SELECT id, duration FROM media WHERE id IN ({marks})", tuple(logged))}
    lines: dict[int, list] = {}
    for s in con.execute(f"SELECT * FROM speech WHERE media_id IN ({marks}) ORDER BY media_id, t0", tuple(logged)):
        if (s["no_speech_prob"] or 0) > 0.6 or (s["avg_logprob"] or 0) < -1.0:
            continue
        lines.setdefault(s["media_id"], []).append(s)
    return {mid: shots(bs, mid, durations.get(mid, 0.0), clip_words(lines.get(mid, [])), sounds.for_media(con, mid))
            for mid, bs in logged.items()}


# ---------------------------------------------------------------- where to look

def reacting(con: sqlite3.Connection) -> dict[int, float]:
    """How much reacting can be heard in each clip (seconds of laughter, shrieks, cheering...)."""
    out: dict[int, float] = {}
    for r in con.execute("SELECT media_id, t0, t1, label FROM sounds"):
        if r["label"] in sounds.REACTION_WORDS or r["label"] in sounds.ACTIONS.values():
            out[r["media_id"]] = out.get(r["media_id"], 0.0) + (r["t1"] - r["t0"])
    return out


SECONDS_PER_CLIP = 20  # a close look at one whole clip, on a typical GPU


def caps(settings: dict) -> tuple[int, int]:
    """How many clips get a close look: (in each event, in all). A deep scan looks at every
    clip worth showing, a standard one at the most promising few of each event, a quick one
    at the best clip of the best days."""
    from . import pipeline

    per, most = {"quick": (1, pipeline.QUICK_LOOKS), "standard": (pipeline.STANDARD_LOOKS_PER_EVENT, pipeline.STANDARD_LOOKS),
                 "deep": (10_000, 10_000)}[pipeline.level(settings)]
    return int(settings.get("look_per_event") or per), int(settings.get("look_clips") or most)


def full_looks(settings: dict) -> bool:
    """Whether each clip looked at gets every moment worth it looked at, not only the strongest."""
    from . import pipeline

    return pipeline.level(settings) != "quick"


def picks_for_highlights(con: sqlite3.Connection, cands: list, per_event: int = 5, most: int = 80) -> list[int]:
    """The clips worth a close look before the highlights are chosen: in each event, those
    whose best moment scored highest, with a lift for clips where people can be heard reacting."""
    from . import understand

    heard = reacting(con)
    described = understand.for_media(con)
    best: dict[int, tuple[float, int | None]] = {}
    for c in cands:
        if c.role == "photo":
            continue
        info = described.get(c.media_id, {})
        if info.get("junk"):
            continue
        value = c.score + 0.3 * min(1.0, heard.get(c.media_id, 0.0) / 3) + 0.05 * info.get("interest", 3)
        if value > best.get(c.media_id, (-1.0, None))[0]:
            best[c.media_id] = (value, c.event_id)
    by_event: dict[int | None, list[tuple[float, int]]] = {}
    for mid, (value, event) in best.items():
        by_event.setdefault(event, []).append((value, mid))
    chosen = [(v, m) for group in by_event.values() for v, m in sorted(group, reverse=True)[:per_event]]
    return [m for _, m in sorted(chosen, reverse=True)[:most]]


def picks_for_story(con: sqlite3.Connection, passages: list, most: int = 60) -> list[int]:
    """The clips worth a close look once the passages are known: the pictures the script will
    cut to, clips where people can be heard reacting, and the liveliest clips without speech."""
    from . import understand

    chosen: list[int] = []
    for p in sorted(passages, key=lambda p: -p.rating):
        chosen += [m for m in p.show if m not in chosen]
    heard = reacting(con)
    chosen += [m for m, _ in sorted(heard.items(), key=lambda kv: -kv[1]) if m not in chosen][:most // 3]
    described = understand.for_media(con)
    spoken = {r[0] for r in con.execute("SELECT DISTINCT media_id FROM speech")}
    lively = sorted(((info.get("interest", 0), mid) for mid, info in described.items()
                     if mid not in spoken and not info.get("junk") and info.get("interest", 0) >= 4), reverse=True)
    chosen += [m for _, m in lively if m not in chosen]
    videos = {r[0] for r in con.execute("SELECT id FROM media WHERE kind = 'video'")}
    return [m for m in chosen if m in videos][:most]
