"""The planner's eyes. The model that plans the film never sees a picture, wherever it runs: the
vision model on this computer watches the footage from end to end, once, and writes down what
happens second by second. The film is cut from that log.

It looks at a few seconds at a time with the frames close together, and is told what an editor
needs: the instant things start, land and end. Asked only for a description, the same model
says "a man falls over" and leaves the editor to guess when."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Callable

import numpy as np

from . import llm

STEP = 0.35  # seconds between frames
FEWEST, MOST = 4, 16  # frames in one look (four to a picture)
SPAN = 5.6  # seconds in one look: as many as MOST frames cover at STEP

SYSTEM = """You look at frames from one continuous shot of a video, in time order, each stamped with its time in seconds. They are laid out four to a picture, read left to right then top to bottom.
Log what happens, in time order, one short entry on a line for each change, each starting with its time, like "3.4s: the boy lets go of the kite". An editor who cannot see the pictures will cut the film from your log, so give:
- the instant anything starts, reaches someone, lands or ends: a movement, a fall, a light or effect (its colour, where it comes from and which way it goes)
- who is in the picture, which way they look, and the instant a face changes: a smile, a shout, a hand over the face
- what is held, and what it touches
- anyone only standing and waiting, or looking into the camera.
At most 110 words. No entry for a moment when nothing changes, and never the same words twice: say what is new, such as what the hands do, or leave it out. Say plainly what is there, from what the frames show. Lights, glows and effects may have been added to the film on purpose: describe how they look and move, and never call them a lens flare, an artifact or a trick. Never guess, and never describe what might have happened between frames."""
ASKED = hashlib.sha1(f"{SYSTEM}|{STEP}|{SPAN}|{MOST}".encode()).hexdigest()[:12]  # a log written to other instructions is written again

ENTRY = re.compile(r"^\W*(\d+(?:\.\d+)?)\s*s?(?:\s*(?:-|–|to)\s*\d+(?:\.\d+)?\s*s?)?\s*[:\-–]\s*(.+)$")


def entries(text: str, a: float, b: float) -> list[dict]:
    """The log as {"t", "what"}, each held inside the stretch that was looked at."""
    from .moments import _same

    out: list[dict] = []
    for line in str(text).splitlines():
        line = line.strip().replace("*", "")
        m = ENTRY.match(line)
        if m:
            out.append({"t": round(min(b, max(a, float(m[1]))), 2), "what": m[2].strip()[:240]})
        elif line and out:  # the rest of the entry before it
            out[-1]["what"] = f"{out[-1]['what']} {line}"[:240]
    fresh: list[dict] = []
    for x in sorted(out, key=lambda x: x["t"]):  # a small model can get stuck saying one thing over and over
        if not any(_same(x["what"], y["what"]) for y in fresh[-2:]):
            fresh.append(x)
    return fresh


def _look(ep: llm.Endpoint, path: str, a: float, b: float) -> list[dict]:
    """What happens from a to b of a video. Empty when it could not be looked at."""
    from .moments import frames_at
    from .understand import grids

    try:
        n = min(MOST, max(FEWEST, 4 * math.ceil((b - a) / STEP / 4)))
        frames = frames_at(path, [float(t) for t in np.linspace(a, max(a, b - 0.05), n)])
        if not frames:
            return []
        text = f"The frames are at: {', '.join(f'{t:.1f}s' for t, _ in frames)}.\nWrite the log."
        return entries(llm.chat(ep, SYSTEM, text, images=grids([f for _, f in frames], [f"{t:.1f}s" for t, _ in frames]), max_tokens=450, num_ctx=8192), a, b)
    except Exception:  # noqa: BLE001  (a damaged file or a model that is busy: the film can do without this stretch)
        return []


def watch(con: sqlite3.Connection, settings: dict, media: list, progress: Callable[[int, int], None] | None = None) -> dict:
    """Log every second of these clips. Each stretch is looked at once and kept."""
    from concurrent.futures import ThreadPoolExecutor

    ep = llm.endpoint(settings, "vision")
    todo = []
    for m in media:
        length = m["duration"] or 0.0
        if length <= 0 or not Path(m["path"]).exists():
            continue
        done = {(r["t0"], r["t1"]) for r in con.execute("SELECT t0, t1 FROM watched WHERE media_id = ? AND model = ? AND asked = ?", (m["id"], ep.model, ASKED))}
        n = math.ceil(length / SPAN)
        spans = [(round(k * length / n, 2), round((k + 1) * length / n, 2)) for k in range(n)]
        todo += [(m["id"], m["path"], a, b) for a, b in spans if (a, b) not in done]
    failed = 0
    with ThreadPoolExecutor(max_workers=int(settings.get("describe_parallel", 2))) as pool:
        for k, (x, found) in enumerate(zip(todo, pool.map(lambda x: _look(ep, *x[1:]), todo)), start=1):
            mid, _, a, b = x
            if found:
                con.execute("DELETE FROM watched WHERE media_id = ? AND t1 > ? AND t0 < ?", (mid, a + 0.05, b - 0.05))  # from an earlier model, or in other steps
                con.execute("INSERT INTO watched (media_id, t0, t1, data, model, asked) VALUES (?, ?, ?, ?, ?, ?)", (mid, a, b, json.dumps(found), ep.model, ASKED))
                con.commit()
            else:
                failed += 1
            if progress:
                progress(k, len(todo))
    return {"looks": len(todo), "failed": failed}


def seen(con: sqlite3.Connection) -> dict[int, list[dict]]:
    """What is seen in each clip, in time order: from watching all of it where that was done,
    otherwise the beats from looking closely at parts of it."""
    from . import moments

    out = dict(moments.beats(con))
    told: dict[int, list[dict]] = {}
    for r in con.execute("SELECT media_id, data FROM watched ORDER BY media_id, t0"):
        told.setdefault(r["media_id"], []).extend(json.loads(r["data"]))
    return {**out, **told}


def watched(con: sqlite3.Connection) -> set[int]:
    return {r["media_id"] for r in con.execute("SELECT DISTINCT media_id FROM watched")}
