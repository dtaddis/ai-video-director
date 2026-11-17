"""The script: for a film told through what people say (a tour, a documentary, a vlog).

A planning model reads every line that was said, with its exact time, alongside what each
clip shows. It works in two passes so that a model with a modest context window can do it.

1. The footage is read in parts, in the order it was filmed. For each part the model picks
   the passages worth keeping: runs of consecutive lines from one clip that make sense on
   their own (an explanation from its start to its end, a story, a reaction), and names the
   clips whose pictures show what is being talked about.
2. Every passage is then laid out on one line each, and the model writes the script: which
   passages, in what order, so that each leads into the next and the whole tells a story.

Passages are cut on word boundaries from the transcript's timings, so nobody is cut off
mid-word; the edit then covers parts of long passages with the pictures the model chose."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import llm, understand

RULES_VERSION = "2"  # bump when the instructions below change, so stored answers are not reused
PART_CHARS = 14000  # how much transcript and description the model reads at once
PAD_IN, PAD_OUT = 0.3, 0.5  # breathing room around a passage, seconds
MAX_PASSAGE = 150.0  # seconds: longer than this is a lecture, not a passage

PART_SCHEMA = llm.obj(
    scene={"type": "string"},
    passages={"type": "array", "items": llm.obj(
        start={"type": "string"}, end={"type": "string"}, topic={"type": "string"}, summary={"type": "string"},
        rating={"type": "integer", "minimum": 1, "maximum": 5}, show={"type": "array", "items": {"type": "string"}})},
)
FILM_SCHEMA = llm.obj(
    outline={"type": "string"},
    script={"type": "array", "items": {"type": "string"}},
    chapters={"type": "array", "items": llm.obj(at={"type": "string"}, title={"type": "string"})},
)

PART_SYSTEM = """You are the script editor of a film that is told mainly through what people say on camera.
{brief}
Below is part {part} of {parts} of the footage, in the order it was filmed. Each CLIP (c1, c2...) says when it was filmed, how long it is and what its pictures show, then lists every line spoken in it: a line id (L1, L2...), its time within the clip, and the words. A name in brackets is who is speaking, where known. Lines come from automatic transcription, so a few words may be wrong.

Choose the passages worth putting in the film. A passage is a run of consecutive lines from ONE clip, given by its first line (start) and last line (end). It must make sense on its own: it begins where a thought, story or explanation begins and ends where it ends. Never stop in the middle of an explanation and never begin halfway through one. Most passages are 10 to 60 seconds; an explanation that holds together can run to two minutes.
Choose: explanations and stories (what happened here, the history, striking facts and figures), first reactions on arriving somewhere, funny or moving moments, the person making the film speaking to the camera, and whatever the film's description above asks for.
Leave out: arrangements and logistics, small talk, anything that repeats what was already explained, lines that make no sense (transcription errors), and talk that only makes sense with pictures nobody filmed.

For each passage give:
- start and end: line ids from the same clip.
- topic: at most 6 words.
- summary: one sentence on what the viewer learns or feels, saying who is speaking if the clip's description makes it clear (for example "the guide explains..." or "the filmmaker introduces...").
- rating: 1 to 5, where 5 means a highlight of the whole film. Be strict: most passages are a 3.
- show: up to 3 clip ids from this part whose pictures show what is being talked about (the building, the place, the object), to cut to while the words continue. Use clips without speech where possible; never the passage's own clip; leave it empty if nothing fits.
Also give scene: one sentence on where this part of the footage takes place and what happens."""

FILM_SYSTEM = """You are writing the script of a film about {minutes:.0f} minutes long.
{brief}
The film is told through passages: things people said on camera, each played whole. Between them, short sequences of pictures over music move the story from place to place. There is room for about {speech:.0f} minutes of passages, so choose passages adding up to roughly that.

Below are the scenes of the day in the order they were filmed, then every candidate passage: id | when filmed | length | rating | topic | what it says.

Reply with:
- outline: two or three sentences on the story the film tells: how it begins, what it builds to, how it ends. Use only what the passages contain.
- script: the passage ids to use, in the order the film plays them. Keep to the order things happened unless moving a passage makes the story clearer (for example, a general explanation before the places it explains). Make each passage lead into the next. Never use two passages that say the same thing. Open with a passage that sets the scene or draws the viewer in, and finish on one that feels like an ending.
  Where the person making the film talks to the camera (introducing the trip, reacting to a place, summing up), those passages hold the film together: use them, above all to open and to close. The film's description above says what matters most: follow it.
- chapters: where each new part of the story begins (usually a new place): the id of its first passage and a title of at most 5 words."""


@dataclass
class Passage:
    id: str
    media_id: int
    src_in: float
    src_out: float
    when: str
    event_id: int | None
    topic: str
    summary: str
    rating: int
    text: str
    show: list[int] = field(default_factory=list)  # media ids whose pictures fit the words

    @property
    def seconds(self) -> float:
        return self.src_out - self.src_in


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _length(t: float) -> str:
    return f"{int(t // 60)}m{int(t % 60):02d}s"


def material(con: sqlite3.Connection) -> tuple[list[str], dict]:
    """The footage as text, in the order it was filmed, cut into parts the model can read at once.
    Returns the parts and a lookup from the ids used in them (L12, c3) to the speech and media."""
    described = understand.for_media(con)
    confirmed = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM voices WHERE name IS NOT NULL AND NOT suggested")}
    lines_of: dict[int, list] = {}
    for s in con.execute("SELECT * FROM speech ORDER BY media_id, t0"):
        if (s["no_speech_prob"] or 0) > 0.6 or (s["avg_logprob"] or 0) < -1.0 or not (s["text"] or "").strip():
            continue  # probably not speech
        lines_of.setdefault(s["media_id"], []).append(s)
    media = con.execute(
        f"""SELECT m.* FROM media m WHERE m.kind = 'video' AND m.missing = 0 AND m.error IS NULL AND m.duplicate_of IS NULL
            AND (m.choice IS NULL OR m.choice != 'exclude') ORDER BY m.captured_at, m.id""").fetchall()

    ref: dict = {"lines": {}, "clips": {}}
    parts: list[str] = []
    current: list[str] = []
    size = 0
    n_line = 0

    def flush() -> None:
        nonlocal current, size
        if current:
            parts.append("\n".join(current))
        current, size = [], 0

    for n_clip, m in enumerate(media, start=1):
        info = described.get(m["id"])
        if info and info["junk"]:
            continue
        cid = f"c{n_clip}"
        ref["clips"][cid] = m["id"]
        when = datetime.fromisoformat(m["captured_at"])
        about = (info["summary"] if info else "not described")[:260]
        said = lines_of.get(m["id"], [])
        if not said:
            block = [f"CLIP {cid} · {when:%H:%M} · {_length(m['duration'] or 0)} · no speech · {about[:160]}"]
        else:
            block = [f"CLIP {cid} · {when:%H:%M} · {_length(m['duration'] or 0)} · {about}"]
            pictures = [p for p in (info or {}).get("parts", []) if p.get("activity")]
            if len(pictures) > 1:
                block.append("  pictures: " + "; ".join(f"{_clock(p['t0'])} {p['activity']}" for p in pictures[:8]))
        bsize = sum(len(b) + 1 for b in block)
        for s in said:
            n_line += 1
            lid = f"L{n_line}"
            ref["lines"][lid] = s
            who = f"[{confirmed[s['voice_id']]}] " if s["voice_id"] in confirmed else ""
            line = f"  {lid} {_clock(s['t0'])}-{_clock(s['t1'])} {who}{s['text'].strip()}"
            if size + bsize + len(line) > PART_CHARS and size + bsize > PART_CHARS // 3:
                # A long clip carries on into the next part.
                current.extend(block)
                flush()
                block = [block[0].split(" · ")[0] + " (continued)"]
                bsize = len(block[0]) + 1
            block.append(line)
            bsize += len(line) + 1
        current.extend(block)
        size += bsize
        if size > PART_CHARS:
            flush()
    flush()
    return parts, ref


def _bounds(lines: list[sqlite3.Row], duration: float) -> tuple[float, float]:
    """Start and end of a run of lines on word boundaries, with a little room either side."""
    first, last = json.loads(lines[0]["words"] or "[]"), json.loads(lines[-1]["words"] or "[]")
    t0 = first[0][0] if first else lines[0]["t0"]
    t1 = last[-1][1] if last else lines[-1]["t1"]
    return max(0.0, t0 - PAD_IN), min(duration or t1 + PAD_OUT, t1 + PAD_OUT)


def passages_from(reply: dict, ref: dict, con: sqlite3.Connection, prefix: str) -> list[Passage]:
    """Turn the model's choices into passages, checking every id it used and repairing what it can:
    lines in the wrong order are swapped, and a passage that strays into another clip ends with its own."""
    order = {lid: i for i, lid in enumerate(ref["lines"])}
    out = []
    for k, p in enumerate(reply.get("passages") or []):
        a, b = str(p.get("start", "")).strip(), str(p.get("end", "")).strip() or str(p.get("start", "")).strip()
        if a not in order or b not in order:
            continue
        if order[a] > order[b]:
            a, b = b, a
        ids = list(ref["lines"])[order[a]:order[b] + 1]
        media_id = ref["lines"][a]["media_id"]
        lines = [ref["lines"][i] for i in ids if ref["lines"][i]["media_id"] == media_id]
        m = con.execute("SELECT captured_at, duration, event_id FROM media WHERE id = ?", (media_id,)).fetchone()
        t0, t1 = _bounds(lines, m["duration"])
        if t1 - t0 > MAX_PASSAGE:  # keep the beginning of an over-long run, ending on a line
            while len(lines) > 1 and _bounds(lines, m["duration"])[1] - t0 > MAX_PASSAGE:
                lines.pop()
            t0, t1 = _bounds(lines, m["duration"])
        show = [ref["clips"][c] for c in dict.fromkeys(str(x).strip() for x in p.get("show") or []) if c in ref["clips"]]
        out.append(Passage(
            f"{prefix}{k + 1}", media_id, round(t0, 3), round(t1, 3), m["captured_at"], m["event_id"],
            (p.get("topic") or "").strip()[:60], (p.get("summary") or "").strip()[:300], int(min(5, max(1, p.get("rating") or 3))),
            " ".join(l["text"].strip() for l in lines), [s for s in show if s != media_id][:3]))
    # Passages that follow straight on from each other in one clip are one passage: models like to
    # slice a single explanation into pieces, and played apart the pieces repeat each other.
    out.sort(key=lambda p: (p.media_id, p.src_in))
    joined: list[Passage] = []
    for p in out:
        q = joined[-1] if joined else None
        if q and q.media_id == p.media_id and p.src_in - q.src_out <= 2.5 and p.src_out - q.src_in <= MAX_PASSAGE:
            q.src_out = max(q.src_out, p.src_out)
            q.text = f"{q.text} {p.text}" if p.text not in q.text else q.text
            q.rating = max(q.rating, p.rating)
            q.show = list(dict.fromkeys(q.show + p.show))[:4]
            if p.summary and p.summary not in q.summary:
                q.summary = f"{q.summary} {p.summary}"[:400]
        else:
            joined.append(p)
    out = [p for p in joined if p.seconds >= 2.0]  # a word or two on its own is not a passage
    # Two passages over the same stretch of one clip: keep the better.
    out.sort(key=lambda p: -p.rating)
    kept: list[Passage] = []
    for p in out:
        if not any(q.media_id == p.media_id and min(q.src_out, p.src_out) - max(q.src_in, p.src_in) > 0.3 * min(q.seconds, p.seconds) for q in kept):
            kept.append(p)
    return sorted(kept, key=lambda p: (p.when, p.media_id, p.src_in))


def _ask(ep: llm.Endpoint, system: str, text: str, schema: dict, **kw) -> dict:
    try:
        return llm.chat(ep, system, text, schema=schema, **kw)
    except llm.LLMError:
        return llm.chat(ep, system, text, schema=schema, **kw)


def _stored(con: sqlite3.Connection, key: str, digest: str) -> dict | None:
    row = con.execute("SELECT digest, data FROM script_ai WHERE key = ?", (key,)).fetchone()
    return json.loads(row["data"]) if row and row["digest"] == digest else None


def _store(con: sqlite3.Connection, key: str, digest: str, data: dict) -> None:
    con.execute("INSERT OR REPLACE INTO script_ai (key, digest, data) VALUES (?, ?, ?)", (key, digest, json.dumps(data)))
    con.commit()


def speech_minutes(settings: dict) -> float:
    return float(settings["target_minutes"]) * float(settings.get("story_share") or 0.6)


def write(con: sqlite3.Connection, settings: dict, brief: str, progress: Callable[[float, str], None] | None = None,
          note: Callable[[str], None] | None = None) -> dict:
    """Both passes. Parts already read with the same content are not asked about again."""
    ep = llm.endpoint(settings, "planner")
    think = settings.get("planner_think")
    parts, ref = material(con)
    if not parts:
        raise ValueError("Nothing was said in the footage, so there is no script to write. Choose 'Highlights' instead.")
    salt = RULES_VERSION + ep.model + brief
    candidates: list[Passage] = []
    scenes: list[str] = []
    failed = 0
    for i, text in enumerate(parts, start=1):
        if progress:
            progress((i - 1) / len(parts), f"Reading part {i} of {len(parts)} of what was said")
        digest = hashlib.sha1((salt + text).encode()).hexdigest()
        reply = _stored(con, f"part:{i}", digest)
        if reply is None:
            try:
                reply = _ask(ep, PART_SYSTEM.format(brief=brief, part=i, parts=len(parts)), text, PART_SCHEMA,
                             max_tokens=2500, num_ctx=min(32768, 4096 + len(text) // 2), think=think)
            except Exception as exc:  # one bad answer must not stop the rest
                failed += 1
                if note:
                    note(f"Part {i}: could not be read ({type(exc).__name__})")
                continue
            _store(con, f"part:{i}", digest, reply)
        found = passages_from(reply, ref, con, f"p{i}.")
        candidates.extend(found)
        scene = (reply.get("scene") or "").strip()
        if scene:
            scenes.append(f"Part {i}: {scene}")
        if note:
            best = max(found, key=lambda p: p.rating, default=None)
            note(f"Part {i} of {len(parts)}: {len(found)} passages" + (f", best: “{best.topic}”" if best else ""))
    if progress:
        progress(1.0, "Writing the script")
    if not candidates:
        raise ValueError("The model found no passages worth using. Try a larger planning model.")

    by_id = {p.id: p for p in candidates}
    budget = speech_minutes(settings) * 60
    listing = "\n".join(scenes) + "\n\nPASSAGES\n" + "\n".join(
        f"{p.id} | {datetime.fromisoformat(p.when):%H:%M} | {p.seconds:.0f}s | rating {p.rating} | {p.topic} | {p.summary}" for p in candidates)
    digest = hashlib.sha1((salt + listing + f"{settings['target_minutes']}|{budget:.0f}").encode()).hexdigest()
    film = _stored(con, "film", digest)
    problem = ""
    if film is None:
        try:
            film = _ask(ep, FILM_SYSTEM.format(brief=brief, minutes=float(settings["target_minutes"]), speech=budget / 60), listing, FILM_SCHEMA,
                        max_tokens=1500 + 8 * len(candidates), num_ctx=min(65536, 6144 + len(listing) // 2), think=think)
            _store(con, "film", digest, film)
        except Exception as exc:
            failed += 1
            problem = f"The script could not be written ({type(exc).__name__}: {exc}); the best passages were used in the order they were filmed."
            film = {"outline": "", "script": [], "chapters": []}
    chosen = settle([by_id[i] for i in dict.fromkeys(str(x).strip() for x in film.get("script") or []) if i in by_id], candidates, budget)
    chapters = [{"at": c["at"], "title": c["title"]} for c in film.get("chapters") or [] if c.get("at") in {p.id for p in chosen}]
    result = {"outline": film.get("outline") or "", "chapters": chapters, "passages": [asdict(p) for p in chosen],
              "problem": problem, "failed": failed, "parts": len(parts), "candidates": len(candidates), "model": ep.model}
    con.execute("INSERT OR REPLACE INTO script_ai (key, digest, data) VALUES ('script', '', ?)", (json.dumps(result),))
    con.commit()
    if note:
        note(f"Script: {len(chosen)} of {len(candidates)} passages, {sum(p.seconds for p in chosen) / 60:.1f} minutes of speech")
        for c in chapters:
            note(f"Chapter: {c['title']}")
    return result


def settle(script: list[Passage], candidates: list[Passage], budget: float) -> list[Passage]:
    """Hold the script to its time. Models do not count well: past the budget, the weakest passages
    go; well short of it, the best unused passages are added where they happened."""
    script = list(script)
    while sum(p.seconds for p in script) > budget * 1.15 and len(script) > 1:
        script.remove(min(script, key=lambda p: (p.rating, -p.seconds)))
    if sum(p.seconds for p in script) < budget * 0.6:
        for p in sorted((c for c in candidates if c not in script), key=lambda c: (-c.rating, c.seconds)):
            if p.rating < 3 or sum(q.seconds for q in script) + p.seconds > budget:
                continue
            at = next((k for k, q in enumerate(script) if q.when > p.when), len(script))
            script.insert(at, p)
    return script


def load(con: sqlite3.Connection) -> dict | None:
    """The last script written, or None."""
    row = con.execute("SELECT data FROM script_ai WHERE key = 'script'").fetchone()
    if row is None:
        return None
    data = json.loads(row["data"])
    data["passages"] = [Passage(**p) for p in data["passages"]]
    return data
