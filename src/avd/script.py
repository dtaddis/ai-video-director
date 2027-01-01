"""The script: for a film told through what people say (a tour, a documentary, a vlog, a short film).

A planning model reads every line that was said, with its exact time, alongside what each
clip shows. It works in two passes so that a model with a modest context window can do it.

1. The footage is read in parts, in the order it was filmed. For each part the model picks
   the passages worth keeping: runs of consecutive lines from one clip that make sense on
   their own (an explanation from its start to its end, a story, a reaction), and names the
   clips whose pictures show what is being talked about.
2. Every passage is then laid out on one line each, and the model writes the script: which
   passages, in what order, so that each leads into the next and the whole tells a story.

Passages are cut on word boundaries from the transcript's timings, so nobody is cut off
mid-word; the edit then covers parts of long passages with the pictures the model chose.

When there is little enough footage for the model to take in at once, none of this is needed:
it writes the cut itself, piece by piece (see cutting)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import llm, understand

RULES_VERSION = "4"  # bump when the instructions below change, so stored answers are not reused
PART_CHARS = 14000  # how much transcript and description the model reads at once
CLOUD_PART_CHARS = 320000  # Claude or OpenAI read the whole of a long trip at once (about 80,000 tokens)
PAD_IN, PAD_OUT = 0.3, 0.5  # breathing room around a passage, seconds
MAX_PASSAGE = 150.0  # seconds: longer than this is a lecture, not a passage

PART_SCHEMA = llm.obj(
    scene={"type": "string"},
    passages={"type": "array", "items": llm.obj(
        start={"type": "string"}, end={"type": "string"}, topic={"type": "string"}, summary={"type": "string"},
        rating={"type": "integer", "minimum": 1, "maximum": 5}, show={"type": "array", "items": {"type": "string"}})},
)
FILM_SCHEMA = llm.obj(
    approach={"type": "string"},
    outline={"type": "string"},
    script={"type": "array", "items": {"type": "string"}},
    reasons={"type": "array", "items": llm.obj(id={"type": "string"}, why={"type": "string"})},
    chapters={"type": "array", "items": llm.obj(at={"type": "string"}, title={"type": "string"})},
)
FILM_VERSION = "4"  # bump when the film instructions change; the parts already read are kept

PART_SYSTEM = """You are the script editor of a film that is told mainly through what people say on camera.
{brief}
Below is part {part} of {parts} of the footage, in the order it was filmed. Each CLIP (c1, c2...) says when it was filmed, how long it is and what its pictures show, then lists every line spoken in it: a line id (L1, L2...), its time within the clip, and the words. A name in brackets is who is speaking, where known. A speaker marked 'behind the camera' is the person filming: heard, never seen in that clip, and often describing what the camera shows. Lines come from automatic transcription, so a few words may be wrong. A clip's 'sounds' are sounds other than speech and when they were heard (laughter, shrieks, cheering, paper tearing): signs that something happened there, worth showing.

Choose the passages worth putting in the film. A passage is a run of consecutive lines from ONE clip, given by its first line (start) and last line (end). It must make sense on its own: it begins where a thought, story or explanation begins and ends where it ends. Never stop in the middle of an explanation and never begin halfway through one. Most passages are 10 to 60 seconds; an explanation that holds together can run to two minutes.
Choose: explanations and stories (what happened here, the history, striking facts and figures), first reactions on arriving somewhere, funny or moving moments, the person making the film speaking to the camera, and whatever the film's description above asks for.
Leave out: arrangements and logistics, small talk, anything that repeats what was already explained, lines that make no sense (transcription errors), and talk that only makes sense with pictures nobody filmed.
When the description above says the film tells a made-up story, these are takes of its scenes: choose the lines spoken in character that tell the story, the best take of each, and leave out "Action!", "Cut!", directions to the actors and talk about the filming, unless the description asks for bloopers.

For each passage give:
- start and end: line ids from the same clip.
- topic: at most 6 words.
- summary: one sentence on what the viewer learns or feels, saying who is speaking if the clip's description makes it clear (for example "the guide explains..." or "the filmmaker introduces...").
- rating: 1 to 5, where 5 means a highlight of the whole film. Be strict: most passages are a 3.
- show: up to 3 clip ids from this part whose pictures show what is being talked about (the building, the place, the object), to cut to while the words continue. Use clips without speech where possible; never the passage's own clip; leave it empty if nothing fits.
Also give scene: one sentence on where this part of the footage takes place and what happens."""

FILM_SYSTEM = """You are writing the script of a film about {length} long.
{brief}
The film is told through passages: things people said on camera, each played whole. Between them, short sequences of pictures over music move the story from place to place. There is room for about {speech} of passages, so choose passages adding up to roughly that.

Below are the scenes in the order they were filmed, then every candidate passage: id | when filmed | length | rating | topic | what it says.

Reply with:
- approach: how you went about it, in three to six sentences: what you took the description above to ask for, the shape you chose for the film, and what you left out and why. Write it for the filmmaker, who wants to follow your thinking.
- outline: two or three sentences on the story the film tells: how it begins, what it builds to, how it ends. Use only what the passages contain.
- script: the passage ids to use, in the order the film plays them. Keep to the order things happened unless moving a passage makes the story clearer (for example, a general explanation before the places it explains). When the description above tells a made-up story, follow the order of that story instead, whatever order it was filmed in, and give nothing away early. Make each passage lead into the next. Never use two passages that say the same thing. Open with a passage that sets the scene or draws the viewer in, and finish on one that feels like an ending.
  Where the person making the film talks to the camera (introducing the trip, reacting to a place, summing up), those passages hold the film together: use them, above all to open and to close. The film's description above says what matters most: follow it.
- reasons: for every passage in the script, its id and one sentence on why it is in the film at that point and how it leads on from the one before.
- chapters: where each new part of the story begins (usually a new place): the id of its first passage and a title of at most 5 words.

After the passages come the MOMENTS, if any: a few seconds where something happens (the first rip of the wrapping paper and the shriek that follows, candles blown out, a jump into the pool), logged frame by frame and already cut so the action and the reaction play whole, with their own sound where there is a reaction to hear. Each line gives: id | when filmed | length | strength | what happens, beat by beat.
Moments are how the film shows instead of tells. Use the strongest where the story reaches that occasion: to open a chapter, to answer a passage that leads up to it, to end the film. They are short and do not count towards the time for passages. Put their ids in the script among the passages, in the order the film plays, and give each a reason. Never use two moments that show the same thing, and do not use a moment that only repeats what a passage next to it shows."""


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
    kind: str = "talk"  # 'talk': things said | 'moment': something happening, cut around the action and the reaction
    heard: bool = True  # a moment whose own sound carries it (a reaction you hear)
    covers: list[dict] = field(default_factory=list)  # where the model wrote the cut itself (see cutting): its cutaways, exactly
    sound: str | None = None  # and how it sounds: None (its own sound), 'mixed' or 'muted'

    @property
    def seconds(self) -> float:
        return self.src_out - self.src_in


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _length(t: float) -> str:
    return f"{int(t // 60)}m{int(t % 60):02d}s"


def spell(minutes: float) -> str:
    """A length in words: "90 seconds", "18 minutes". Rounded to minutes, a short film's would be lost."""
    return f"{minutes * 60:.0f} seconds" if minutes < 3 else f"{minutes:.0f} minutes"


def material(con: sqlite3.Connection, part_chars: int = PART_CHARS) -> tuple[list[str], dict]:
    """The footage as text, in the order it was filmed, cut into parts the model can read at once.
    Returns the parts and a lookup from the ids used in them (L12, c3) to the speech and media."""
    described = understand.for_media(con)
    confirmed = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM voices WHERE name IS NOT NULL AND NOT suggested")}
    from .voices import Speakers

    speakers = Speakers(con)
    lines_of: dict[int, list] = {}
    for s in con.execute("SELECT * FROM speech ORDER BY media_id, t0"):
        if (s["no_speech_prob"] or 0) > 0.6 or (s["avg_logprob"] or 0) < -1.0 or not (s["text"] or "").strip():
            continue  # probably not speech
        lines_of.setdefault(s["media_id"], []).append(s)
    from . import sounds

    heard_of: dict[int, list] = {}
    for r in con.execute("SELECT media_id, t0, label FROM sounds ORDER BY media_id, t0"):
        if r["label"] != sounds.SUDDEN:
            heard_of.setdefault(r["media_id"], []).append(r)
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
        if heard_of.get(m["id"]):
            block.append("  sounds: " + ", ".join(f"{_clock(r['t0'])} {r['label']}" for r in heard_of[m["id"]][:10]))
        bsize = sum(len(b) + 1 for b in block)
        for s in said:
            n_line += 1
            lid = f"L{n_line}"
            ref["lines"][lid] = s
            label = speakers.label(m["id"], s["voice_id"], confirmed.get(s["voice_id"]))
            who = f"[{label}] " if label else ""
            line = f"  {lid} {_clock(s['t0'])}-{_clock(s['t1'])} {who}{s['text'].strip()}"
            if size + bsize + len(line) > part_chars and size + bsize > part_chars // 3:
                # A long clip carries on into the next part.
                current.extend(block)
                flush()
                block = [block[0].split(" · ")[0] + " (continued)"]
                bsize = len(block[0]) + 1
            block.append(line)
            bsize += len(line) + 1
        current.extend(block)
        size += bsize
        if size > part_chars:
            flush()
    flush()
    return parts, ref


SENTENCE_END = (".", "?", "!", "…")
PAUSE = 0.8  # seconds of silence that end a thought where the transcript has no full stops
REACH_BACK, REACH_ON, REACH_FAR = 15.0, 12.0, 30.0  # how far a passage may grow to finish a sentence (far: rather than cut it)
LONG_PAUSE = 2.0  # a pause this long ends a thought for certain
# Words a thought does not end on, however long the pause after them.
CARRY_ON = {"um", "uh", "er", "erm", "ah", "and", "but", "or", "so", "because", "of", "the", "a", "an", "to", "that", "with",
            "for", "in", "on", "at", "like", "is", "are", "was", "were", "it's", "we", "i", "you", "they", "this", "my", "our", "your",
            "when", "if", "where", "which", "who", "as", "about", "from", "by", "into", "just", "really", "very", "not", "than", "then"}


def clip_words(lines: list[sqlite3.Row]) -> list[tuple[float, float, str]]:
    """Every word of a clip's lines, in order: (start, end, text)."""
    out = []
    for s in lines:
        ws = json.loads(s["words"] or "[]")
        out.extend((float(w[0]), float(w[1]), str(w[2]).strip()) for w in ws if str(w[2]).strip())
        if not ws and (s["text"] or "").strip():
            out.append((float(s["t0"]), float(s["t1"]), s["text"].strip()))
    return out


def _ends(words, k: int, strong: bool = False) -> bool:
    """Does a thought end after word k? A full stop always; a pause (a long one, if `strong`)
    where the transcript has none, unless the word is one a sentence does not end on."""
    if k < 0 or k + 1 >= len(words) or words[k][2].endswith(SENTENCE_END):
        return True
    bare = words[k][2].strip(",;:-\"' ").lower()
    return words[k + 1][0] - words[k][1] >= (LONG_PAUSE if strong else PAUSE) and bare not in CARRY_ON


def snap(words, s: int, e: int) -> tuple[int, int]:
    """Move a passage's first and last words (indices) onto sentence boundaries. The transcriber
    breaks lines wherever it likes, so a run of whole lines can still start or stop mid-sentence:
    take in the rest of the sentence when it is close, otherwise end on the last full stop inside.
    A full stop or a long pause is preferred to a short pause, which may only be a breath."""
    if not words:
        return s, e
    # Start: back to where this sentence began, if that is near.
    if not _ends(words, s - 1, strong=True):
        back = [k for k in range(s, 0, -1) if words[s][0] - words[k - 1][0] <= REACH_BACK]
        strong = next((k for k in back if _ends(words, k - 1, strong=True)), None)
        weak = next((k for k in back if _ends(words, k - 1)), None)
        if strong is not None:
            s = strong
        elif _ends(words, s - 1):
            pass  # already after a pause
        elif weak is not None:
            s = weak
        elif not back or back[-1] == 1 and words[s][0] - words[0][0] <= REACH_BACK:
            s = 0
        else:  # no beginning within reach: start at the next sentence inside, if there is one
            nxt = next((j + 1 for j in range(s, e) if _ends(words, j)), None)
            if nxt is not None and words[e][1] - words[nxt][0] >= 2.0:
                s = nxt
    # End: on to the end of the sentence, or back to the last one finished.
    if not _ends(words, e, strong=True):
        ahead = [j for j in range(e + 1, len(words)) if words[j][1] - words[e][1] <= REACH_FAR]
        strong = next((j for j in ahead if _ends(words, j, strong=True)), None)
        weak = next((j for j in ahead if _ends(words, j)), None)
        inside = [j for j in range(e - 1, s - 1, -1) if words[j][1] - words[s][0] >= 2.0]
        back = next((j for j in inside if _ends(words, j)), None)
        span = words[e][1] - words[s][0]
        if strong is not None and words[strong][1] - words[e][1] <= REACH_ON:
            e = strong
        elif _ends(words, e):
            pass  # already at a pause
        elif weak is not None and words[weak][1] - words[e][1] <= REACH_ON:
            e = weak
        elif back is not None and words[back][1] - words[s][0] >= 0.6 * span:
            e = back
        elif strong is not None or weak is not None:
            e = strong if strong is not None else weak  # a long breathless run: let it finish
        elif back is not None:
            e = back
    return s, e


def word_bounds(words, s: int, e: int, duration: float | None) -> tuple[float, float]:
    """A passage's times: a little room either side, never reaching into the next word."""
    t0, t1 = words[s][0] - PAD_IN, words[e][1] + PAD_OUT
    if s > 0:
        t0 = max(t0, min(words[s][0], words[s - 1][1] + 0.05))
    if e + 1 < len(words):
        t1 = min(t1, max(words[e][1], words[e + 1][0] - 0.05))
    return max(0.0, t0), min(duration or t1, t1)


def passages_from(reply: dict, ref: dict, con: sqlite3.Connection, prefix: str) -> list[Passage]:
    """Turn the model's choices into passages, checking every id it used and repairing what it can:
    lines in the wrong order are swapped, and a passage that strays into another clip ends with its own."""
    order = {lid: i for i, lid in enumerate(ref["lines"])}
    words_of: dict[int, list] = {}
    for row in ref["lines"].values():
        words_of.setdefault(row["media_id"], []).append(row)
    words_of = {mid: clip_words(rows) for mid, rows in words_of.items()}

    def text_between(mid: int, t0: float, t1: float) -> str:
        return " ".join(w[2] for w in words_of[mid] if w[0] >= t0 - 0.01 and w[1] <= t1 + 0.01)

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
        words = words_of[media_id]
        first, last = clip_words(lines[:1]), clip_words(lines[-1:])
        if not words or not first or not last:
            continue
        s_ = next(i for i, w in enumerate(words) if w[0] >= first[0][0] - 1e-6)
        e_ = max(i for i, w in enumerate(words) if w[1] <= last[-1][1] + 1e-6)
        if e_ < s_:
            continue
        s_, e_ = snap(words, s_, e_)
        if words[e_][1] - words[s_][0] > MAX_PASSAGE:  # keep the beginning of an over-long run, ending on a sentence
            limit = words[s_][0] + MAX_PASSAGE
            fits = [j for j in range(s_, e_) if words[j][1] <= limit]
            e_ = next((j for j in reversed(fits) if _ends(words, j)), fits[-1] if fits else s_)
        t0, t1 = word_bounds(words, s_, e_, m["duration"])
        show = [ref["clips"][c] for c in dict.fromkeys(str(x).strip() for x in p.get("show") or []) if c in ref["clips"]]
        out.append(Passage(
            f"{prefix}{k + 1}", media_id, round(t0, 3), round(t1, 3), m["captured_at"], m["event_id"],
            (p.get("topic") or "").strip()[:60], (p.get("summary") or "").strip()[:300], int(min(5, max(1, p.get("rating") or 3))),
            text_between(media_id, t0, t1), [x for x in show if x != media_id][:3]))
    # Passages that follow straight on from each other in one clip are one passage: models like to
    # slice a single explanation into pieces, and played apart the pieces repeat each other.
    out.sort(key=lambda p: (p.media_id, p.src_in))
    joined: list[Passage] = []
    for p in out:
        q = joined[-1] if joined else None
        if q and q.media_id == p.media_id and p.src_in - q.src_out <= 2.5 and p.src_out - q.src_in <= MAX_PASSAGE:
            q.src_out = max(q.src_out, p.src_out)
            q.text = text_between(q.media_id, q.src_in, q.src_out)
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


def moment_passages(con: sqlite3.Connection, passages: list[Passage]) -> list[Passage]:
    """The moments logged frame by frame, as candidates for the script (those a passage
    already covers are left out: the passage plays them)."""
    from . import moments

    out: list[Passage] = []
    cut = moments.shots_for(con)
    if not cut:
        return out
    marks = ",".join("?" * len(cut))
    info = {r["id"]: r for r in con.execute(f"SELECT id, captured_at, event_id FROM media WHERE id IN ({marks})", tuple(cut))}
    n = 0
    for mid, shots in sorted(cut.items(), key=lambda kv: info[kv[0]]["captured_at"] if kv[0] in info else ""):
        for s in shots:
            if s.strength < 3 or mid not in info:
                continue
            if any(p.media_id == mid and min(p.src_out, s.src_out) - max(p.src_in, s.src_in) > 0.5 * s.seconds for p in passages):
                continue
            n += 1
            said = " ".join(r["text"].strip() for r in con.execute(
                "SELECT text FROM speech WHERE media_id = ? AND t1 > ? AND t0 < ? ORDER BY t0", (mid, s.src_in, s.src_out))) if s.heard else ""
            out.append(Passage(f"k{n}", mid, s.src_in, s.src_out, info[mid]["captured_at"], info[mid]["event_id"],
                               s.label.split(" → ")[0][:60], s.label, s.strength, said, [], kind="moment", heard=s.heard))
    return out


def write(con: sqlite3.Connection, settings: dict, brief: str, progress: Callable[[float, str], None] | None = None,
          note: Callable[[str], None] | None = None, look: Callable[[list[int]], None] | None = None,
          enter: Callable[[str], None] | None = None, music: bool = True) -> dict:
    """Both passes. Parts already read with the same content are not asked about again.
    Between them, `look` (if given) looks closely at the clips the passages want to show and
    those where people can be heard reacting, so the script can also be built from moments."""
    ep = llm.endpoint(settings, "planner")
    from . import cutting

    fell_back = ""
    if settings.get("exact_cuts", True) and cutting.fits(con, settings, ep):
        try:
            result = cutting.write(con, settings, brief, ep, progress, note, enter, music)
            con.execute("INSERT OR REPLACE INTO script_ai (key, digest, data) VALUES ('script', '', ?)", (json.dumps(result),))
            con.commit()
            return result
        except (ValueError, llm.LLMError) as exc:
            fell_back = f"The film could not be cut shot by shot ({exc}), so it was built from whole passages instead."
            if note:
                note(fell_back)
            if enter:
                enter("script")
    think = settings.get("planner_think")
    parts, ref = material(con, CLOUD_PART_CHARS if ep.provider in llm.PROVIDERS else PART_CHARS)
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
    if not candidates:
        raise ValueError("The model found no passages worth using. Try a larger planning model.")
    if look:
        from . import moments

        if enter:
            enter("look")
        look(moments.picks_for_story(con, candidates, moments.caps(settings)[1]))
        if enter:
            enter("film")
    if progress:
        progress(1.0, "Writing the script")
    found_moments = moment_passages(con, candidates)
    if note and found_moments:
        note(f"{len(found_moments)} moments logged frame by frame, offered to the script")

    by_id = {p.id: p for p in candidates + found_moments}
    budget = speech_minutes(settings) * 60
    listing = "\n".join(scenes) + "\n\nPASSAGES\n" + "\n".join(
        f"{p.id} | {datetime.fromisoformat(p.when):%H:%M} | {p.seconds:.0f}s | rating {p.rating} | {p.topic} | {p.summary}" for p in candidates)
    if found_moments:
        listing += "\n\nMOMENTS\n" + "\n".join(
            f"{p.id} | {datetime.fromisoformat(p.when):%H:%M} | {p.seconds:.0f}s | strength {p.rating} | {p.summary}"
            + (f' (heard: "{p.text[:120]}")' if p.text else "") for p in found_moments)
    digest = hashlib.sha1((salt + FILM_VERSION + listing + f"{settings['target_minutes']}|{budget:.0f}").encode()).hexdigest()
    film = _stored(con, "film", digest)
    problem = ""
    if film is None:
        try:
            film = _ask(ep, FILM_SYSTEM.format(brief=brief, length=spell(float(settings["target_minutes"])), speech=spell(budget / 60)), listing, FILM_SCHEMA,
                        max_tokens=2500 + 10 * len(candidates), num_ctx=min(65536, 6144 + len(listing) // 2), think=think)
            _store(con, "film", digest, film)
        except Exception as exc:
            failed += 1
            problem = f"The script could not be written ({type(exc).__name__}: {exc}); the best passages were used in the order they were filmed."
            film = {"outline": "", "script": [], "chapters": [], "approach": "", "reasons": []}
    # Models often write a script well short of the time. Show it its draft and ask it to build
    # the story out, so what fills the film is still its choice, with its reasons.
    draft = [by_id[i] for i in dict.fromkeys(str(x).strip() for x in film.get("script") or []) if i in by_id]
    have = sum(p.seconds for p in draft if p.kind == "talk")
    if draft and have < 0.8 * budget:
        more_digest = hashlib.sha1((digest + "|more").encode()).hexdigest()
        longer = _stored(con, "film:more", more_digest)
        if longer is None:
            ask_more = (f"{listing}\n\nYOUR DRAFT SCRIPT: {', '.join(p.id for p in draft)}\nIt has {spell(have / 60)} of passages; "
                        f"the film needs about {spell(budget / 60)}. Build the story out: add passages that take the viewer to more of "
                        "the places, or let an explanation or reaction land, keeping the shape of your draft (replace a passage only for a "
                        "clearly better one). Reply in full again: approach, outline, the whole script in order, a reason for every passage, chapters.")
            if note:
                note(f"The draft has {spell(have / 60)} of speech, and there is room for {spell(budget / 60)}: asking for more")
            try:
                longer = _ask(ep, FILM_SYSTEM.format(brief=brief, length=spell(float(settings["target_minutes"])), speech=spell(budget / 60)), ask_more, FILM_SCHEMA,
                              max_tokens=2500 + 10 * len(candidates), num_ctx=min(65536, 6144 + len(ask_more) // 2), think=think)
                _store(con, "film:more", more_digest, longer)
            except Exception:
                failed += 1
                longer = None
        if longer and sum(by_id[i].seconds for i in dict.fromkeys(str(x).strip() for x in longer.get("script") or [])
                          if i in by_id and by_id[i].kind == "talk") > have:
            film = longer
    chosen = settle([by_id[i] for i in dict.fromkeys(str(x).strip() for x in film.get("script") or []) if i in by_id], candidates, budget)
    chapters = [{"at": c["at"], "title": c["title"]} for c in film.get("chapters") or [] if c.get("at") in {p.id for p in chosen}]
    chosen_ids = {p.id for p in chosen}
    picked = [str(x).strip() for x in film.get("script") or []]
    reasons = {str(r.get("id", "")).strip(): (r.get("why") or "").strip() for r in film.get("reasons") or [] if r.get("why")}
    for p in chosen:  # passages added to fill the time were not the model's choice
        if p.id not in picked:
            reasons[p.id] = "Added to fill the film's time: one of the best-rated passages left over, placed where it happened."
    problem = " ".join(p for p in (fell_back, problem) if p)
    result = {"outline": film.get("outline") or "", "approach": film.get("approach") or "", "chapters": chapters,
              "passages": [asdict(p) for p in chosen], "reasons": {k: v for k, v in reasons.items() if k in chosen_ids},
              "scenes": scenes, "considered": [{"id": p.id, "topic": p.topic, "summary": p.summary, "rating": p.rating, "seconds": round(p.seconds, 1),
                                                "when": p.when, "chosen": p.id in chosen_ids, "kind": p.kind} for p in candidates + found_moments],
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

    def spoken() -> float:  # moments are pictures, not speech: they do not count
        return sum(p.seconds for p in script if p.kind == "talk")

    while spoken() > budget * 1.15 and sum(p.kind == "talk" for p in script) > 1:
        script.remove(min((p for p in script if p.kind == "talk"), key=lambda p: (p.rating, -p.seconds)))
    if spoken() < budget * 0.85:
        for p in sorted((c for c in candidates if c not in script and c.kind == "talk"), key=lambda c: (-c.rating, c.seconds)):
            if p.rating < 3 or spoken() + p.seconds > budget:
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
