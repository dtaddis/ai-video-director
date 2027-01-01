"""The cutting room: for a film told through what is said, the planning model writes the cut itself.

It is given a timed log of every clip (each sentence with who says it and when it starts and
ends, what is seen at each moment, the sounds). It never sees a picture: the vision model on this
computer watches everything first and writes down what happens and when (see eyes). It answers with
the film: each piece, from exactly where to exactly where, how it sounds, and what to cut away to. Nothing is added to fill time and nothing is
rounded out to whole sentences, so "Action!" goes and a one-second look can stay.

Then the cut is played back to it as a viewer would meet it, line by line, with anything that
looks wrong pointed out, and it hands in its final version.

This is for footage a model can take in whole. A long trip is still read in parts (see script)."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from . import db, llm, understand
from .script import SENTENCE_END, Passage, _ask, _store, _stored, clip_words, spell

RULES_VERSION = "3"  # bump when the instructions below change, so stored answers are not reused
MOST_FOOTAGE = 3600.0  # seconds of video in all: more than this is read in parts instead
WATCH_ALL = 600.0  # seconds: up to this much footage is watched from end to end
LOCAL_CHARS, CLOUD_CHARS = 40_000, 300_000  # of log
TOO_SHORT, TOO_LONG = 0.75, 1.25  # times the length asked for
PAUSE = 0.7  # seconds of silence that start a new line in the log, whatever the punctuation
REVIEWS = 2  # times the cut is played back at most; the second only when it is still far from the length asked for
SCRAP = 0.6  # seconds: what is left of a piece once a line is cut out of it, if shorter, goes too
SHORTEST = 0.3  # seconds: a piece shorter than this is a mistake

CUT_SCHEMA = llm.obj(
    approach={"type": "string"},
    outline={"type": "string"},
    cuts={"type": "array", "items": llm.obj(
        clip={"type": "string"},
        start={"type": "number"},
        end={"type": "number"},
        sound={"type": "string", "enum": ["own", "with_music", "music_only"]},
        cutaways={"type": "array", "items": llm.obj(
            clip={"type": "string"}, start={"type": "number"}, end={"type": "number"}, at={"type": "number"})},
        title={"type": "string"},
        why={"type": "string"},
        chapter={"type": "string"},
    )},
)

KINDS = ("film", "direction", "about_filming", "broken_off")  # what a line is; all but the first are never heard
SLATE = re.compile(r"^\W*(?:(?:and|ready|okay|ok|three|two|one|camera|lights)\W+)*(?:action|cut)\W*$", re.I)
LINES_SCHEMA = llm.obj(lines={"type": "array", "items": llm.obj(
    line={"type": "string"}, says={"type": "string"}, thinking={"type": "string"}, kind={"type": "string", "enum": list(KINDS)})})

LINES_SYSTEM = """You are the assistant editor of a film, going through the footage before it is cut.
{brief}
You are given every clip in the order it was filmed, with a log of what is said, seen and heard in it. Each line that is said has a number, like L12. Say what each line is:
- film: anything a viewer of the finished film could hear. In a made-up story, that is every line a character says as part of the story: speaking to another character, reacting to what happens, naming what is going on. The same line said again in another take is still film. So is anything silly, short, or badly transcribed that fits the scene.
- direction: someone telling people what to do for the camera: "Action!", "Ready?", "Cut!", "Go and check on him". A very short line in a voice nobody recognised at the very start of a clip is nearly always this. Someone marked "never seen in the picture" is usually the person filming. In a made-up story they are not a character, so all they say is direction, even when it sounds like the story ("Go and see if he's all right"). In a family film or a travel film their words may well be film.
- about_filming: talk about takes, shots, the camera, the acting, or how it looked: "Can we try that again?", "Was that weird?", "This is my close-up". An actor is named here by the character they play, and speaks as themselves between takes, so a character's name proves nothing: ask whether the character would say it inside the story, to the others in it. If only an actor would, it is about_filming, even when it is funny.
- broken_off: a line that stops in the middle because the take went wrong.
When a line could be part of the story, it is film. Reply with lines: every numbered line once, in order, with:
- line: its number. says: the line itself.
- thinking: at most 12 words. Would a character say this inside the story, or only an actor or the crew? Judge each line afresh, by its own words: the one after a direction is often the first line of the story, and the one after that a remark to the crew.
- kind."""

CUT_SYSTEM = """You are the editor of a film, about {length} long, made from someone's own footage. You decide every cut: which clip, exactly where each piece starts and exactly where it ends, in what order. Nothing is added, moved or lengthened after you. What you list is the film.
{brief}
You are given THE FOOTAGE: every clip in the order it was filmed, with its id (v1, v2...), its length and a log of what happens in it, by the second:
- said: a sentence, with the exact seconds its first word starts and its last word ends, and who says it. "voice not recognised" means nobody knows who: it is often a very short line, and "Action!" or "Cut!" is always someone directing. "behind the camera" is the person filming, heard but not seen; "never seen in the picture" may be too. Lines were transcribed automatically, so a word may be wrong.
- A line marked NOT FILM is a direction, a false start or talk about the filming. Any left inside a piece is cut out of it afterwards, so choose times that avoid them.
- seen: what the picture shows from that second on, logged by someone who looked at the frames but did not know the story, so they may call a thing by the wrong name. Trust their times, and set your cuts by them. heard: a sound other than speech.

How to work:
1. Settle the story first: what the viewer has to understand, in what order. Follow the notes above when they tell it. For a made-up story that is the order of the story, not the order of filming, and it must make sense to someone who has never heard it. Give nothing away early.
2. For each step of the story pick the piece that shows it best. Go through every clip: when several are takes of the same thing, use the best one, and check that no clip the story needs is forgotten. A clip can be used more than once, in separate pieces, with other clips between them.
3. Set start and end to a tenth of a second, from the log. Look for where the action begins and ends: a take opens and closes with people waiting, so a piece hardly ever starts at 0. Leave out everything that is not the film: "Action!", "Cut!", directions, false starts, someone stepping out of character, talk about the filming, waiting before and after the action. To drop a line at the start of a clip, start after its last word ends. Leave about 0.2 seconds before the first word you keep and 0.3 after the last, but never so much that a word you dropped is heard.
4. Cut like an editor. An action is followed by the reaction to it. A long shot is broken up with a closer or different view of the same moment, unless it holds by itself. A piece can last one second or a minute: as long as it is worth watching. When someone explains or tells something, keep the whole thought.
5. sound: "own" plays the piece's own sound, for speech, screams and laughter; "with_music" mixes it quietly with the music; "music_only" silences it. {music}
6. cutaways: other pictures shown while this piece's own sound carries on. clip, start and end = what is shown; at = how many seconds into this piece it appears. Usually an empty list.
7. Aim for {length}, but a shorter film that works beats a padded one.
{locked}
Reply with:
- approach: three to six sentences for the filmmaker on how you built it, and what you left out and why.
- outline: two or three sentences on the story the film tells.
- cuts: every piece in the order it plays. title: what it is, in at most 6 words. why: one sentence on what it does for the story at that point. chapter: a title of at most 5 words when a new part of the film begins with this piece, otherwise ""."""

REVIEW = """Here is your cut as it would play, piece by piece, with every word the viewer hears:

{played}

{checks}
Now watch it through as someone who knows nothing about it. Does each piece follow from the one before? Is any step of the story missing, unclear, repeated or out of order? Is there a word that belongs to the filming and not the film? Does a piece start too early, run on too long, or stop before its reaction? Put right whatever needs it, and leave alone what works. Reply in full again: approach, outline and every cut in order. This is the final film."""


# ---------------------------------------------------------------- the log

def sentences(lines) -> list[dict]:
    """What is said in a clip, a sentence at a time, each with its own times and speaker. The
    transcriber runs sentences together ("Action. You don't shoot me yet."), which would leave no
    time to cut at; a pause starts a new one too."""
    out: list[dict] = []
    for s in lines:
        run: list = []
        words = clip_words([s])
        for k, w in enumerate(words):
            run.append(w)
            last = k + 1 == len(words)
            if last or w[2].endswith(SENTENCE_END) or words[k + 1][0] - w[1] >= PAUSE:
                out.append({"t0": run[0][0], "t1": run[-1][1], "text": " ".join(x[2] for x in run), "speaker": s["speaker"],
                            "unclear": bool(s["unclear"]) if "unclear" in s.keys() else False})
                run = []
    return out


def unseen(con: sqlite3.Connection) -> set[str]:
    """The names of people who are heard but whose face was never recognised in anything, in a
    library where other named people's were: whoever holds the camera, as a rule."""
    seen = {r[0] for r in con.execute("SELECT DISTINCT p.name FROM faces f JOIN people p ON p.id = f.person_id WHERE p.name IS NOT NULL")}
    if not seen:
        return set()
    return {r[0] for r in con.execute("SELECT DISTINCT speaker FROM speech WHERE speaker IS NOT NULL")} \
        .union(r[0] for r in con.execute("SELECT DISTINCT name FROM voices WHERE name IS NOT NULL")) - seen


def spoken(con: sqlite3.Connection) -> dict[int, list[dict]]:
    """Every line of every clip, with who said it as the models are told it. Lines the transcriber
    was unsure of are kept and marked: the viewer will still hear something there."""
    from .voices import Speakers

    speakers, never = Speakers(con), unseen(con)

    def who(s) -> str | None:
        name = speakers.label(s["media_id"], s["voice_id"], s["speaker"])
        return f"{name}, never seen in the picture" if name in never else name

    out: dict[int, list[dict]] = {}
    for s in con.execute("SELECT * FROM speech ORDER BY media_id, t0"):
        if not (s["text"] or "").strip():
            continue
        out.setdefault(s["media_id"], []).append({
            "t0": s["t0"], "t1": s["t1"], "text": s["text"].strip(), "words": s["words"],
            "speaker": who(s),
            "unclear": (s["no_speech_prob"] or 0) > 0.6 or (s["avg_logprob"] or 0) < -1.0})
    return out


def footage(con: sqlite3.Connection) -> list[sqlite3.Row]:
    """The videos a film may use, in the order they were filmed."""
    junk = {mid for mid, info in understand.for_media(con).items() if info["junk"]}
    return [m for m in con.execute(f"SELECT * FROM media WHERE kind = 'video' AND {db.ACTIVE} AND (choice IS NULL OR choice != 'exclude') "
                                   "ORDER BY captured_at, id") if m["id"] not in junk]


def numbered(media: list, lines: dict[int, list[dict]]) -> dict[str, tuple[int, dict]]:
    """Every sentence in the footage, in order, by its number (L1, L2...)."""
    every = [(m["id"], s) for m in media for s in sentences(lines.get(m["id"], []))]
    return {f"L{k}": pair for k, pair in enumerate(every, start=1)}


def log(con: sqlite3.Connection, media: list, lines: dict[int, list[dict]] | None = None, numbers: bool = False,
        off: dict[int, list[dict]] | None = None) -> dict[int, str]:
    """Each clip as text: what is said, seen and heard in it, in time order. With `numbers`, each
    sentence has its own; those in `off` are marked as not part of the film."""
    from . import eyes, sounds

    lines = lines if lines is not None else spoken(con)
    names = {(mid, s["t0"]): f"{name} " for name, (mid, s) in numbered(media, lines).items()} if numbers else {}
    marked = {(mid, s["t0"]) for mid, group in (off or {}).items() for s in group}
    described = understand.for_media(con)
    seen, watched = eyes.seen(con), eyes.watched(con)
    people: dict[int, set] = {}
    for r in con.execute("SELECT DISTINCT f.media_id, p.name FROM faces f JOIN people p ON p.id = f.person_id WHERE p.name IS NOT NULL AND NOT p.hidden"):
        people.setdefault(r["media_id"], set()).add(r["name"])
    heard: dict[int, list] = {}
    for r in con.execute("SELECT media_id, t0, t1, label FROM sounds ORDER BY media_id, t0"):
        if r["label"] != sounds.SUDDEN:
            heard.setdefault(r["media_id"], []).append(r)
    out = {}
    for m in media:
        info = described.get(m["id"]) or {}
        when = datetime.fromisoformat(m["captured_at"])
        head = f"v{m['id']} | {m['duration'] or 0:.1f}s | filmed {when:%a %d %b %Y %H:%M:%S}"
        if people.get(m["id"]):
            head += f" | faces recognised: {', '.join(sorted(people[m['id']]))}"
        rows = [(s["t0"], f"  {names.get((m['id'], s['t0']), '')}{s['t0']:.2f}-{s['t1']:.2f} "
                          f"{'NOT FILM, ' if (m['id'], s['t0']) in marked else ''}said ({s['speaker'] or 'voice not recognised'}{', unclear' if s['unclear'] else ''}): {s['text']}")
                for s in sentences(lines.get(m["id"], []))]
        rows += [(b["t"], f"  {b['t']:.1f} seen: {b['what']}") for b in seen.get(m["id"], [])]
        rows += [(r["t0"], f"  {r['t0']:.1f}-{r['t1']:.1f} heard: {r['label']}") for r in heard.get(m["id"], [])]
        parts = info.get("parts") or []
        if m["id"] in watched:  # better than what was written before anyone looked at the whole of it
            pass
        elif len(parts) > 1:  # a long clip was described a stretch at a time
            rows += [(q["t0"], f"  {q['t0']:.0f}-{q['t1']:.0f} overall: {(q.get('summary') or '').strip()}") for q in parts]
        elif info.get("summary"):
            head += f"\n  overall: {info['summary']}"
        out[m["id"]] = "\n".join([head] + [text for _, text in sorted(rows, key=lambda x: x[0])])
    return out


# ---------------------------------------------------------------- the model's cut

def clean_edge(words: list[tuple[float, float, str]], t: float) -> float:
    """A cut that would slice through a word moves to that word's nearer edge. Otherwise it stays
    exactly where the model put it. (A 'word' over a second long is a mistimed one: left alone.)"""
    for a, b, _ in words:
        if a + 0.05 < t < b - 0.05 and b - a <= 1.2:
            return a if t - a < b - t else b
    return t


def span(words, start: float, end: float, duration: float) -> tuple[float, float] | None:
    """The piece the model asked for, inside the clip and not through a word; None if there is nothing of it."""
    a, b = sorted((float(start or 0), float(end or 0)))
    a, b = max(0.0, a), min(duration, b)
    if b - a < SHORTEST:
        return None
    x, y = clean_edge(words, a), clean_edge(words, b)
    if y - x >= SHORTEST:
        a, b = x, y
    return round(a, 3), round(b, 3)


def clip_id(text) -> int | None:
    found = re.search(r"\d+", str(text or ""))
    return int(found.group()) if found else None


def no_flashes(p: dict, words: list) -> dict:
    """A cutaway that starts just after its piece does, or stops just before, would show the piece's
    own picture for a frame or two. The cutaway moves to the start; the piece ends with the cutaway,
    unless a word would be lost."""
    for one, two in zip(p["covers"], p["covers"][1:]):
        gap = two["at"] - (one["at"] + one["src_out"] - one["src_in"])
        if 0 < gap < SHORTEST:
            two["at"] = round(two["at"] - gap, 3)
    if p["covers"]:
        first, last = p["covers"][0], p["covers"][-1]
        if first["at"] < SHORTEST:
            first["at"] = 0.0
        end = p["a"] + last["at"] + last["src_out"] - last["src_in"]
        if 0 < p["b"] - end < SHORTEST and not any(w[1] > end and w[0] < p["b"] for w in words):
            p["b"] = round(end, 3)
    return p


def pieces(reply: dict, media: dict, words: dict[int, list]) -> list[dict]:
    """The cut the model gave, checked: known clips, times inside them, no word sliced through,
    and not the same stretch twice."""
    out: list[dict] = []
    for c in reply.get("cuts") or []:
        mid = clip_id(c.get("clip"))
        if mid not in media:
            continue
        try:
            at = span(words.get(mid, []), c.get("start"), c.get("end"), media[mid]["duration"] or 0.0)
        except (TypeError, ValueError):
            continue
        if at is None or any(q["media_id"] == mid and min(q["b"], at[1]) - max(q["a"], at[0]) > 0.8 * min(q["b"] - q["a"], at[1] - at[0]) for q in out):
            continue
        covers = []
        for cv in c.get("cutaways") or []:
            other = clip_id(cv.get("clip"))
            if other not in media:
                continue
            try:
                shown, when = span([], cv.get("start"), cv.get("end"), media[other]["duration"] or 0.0), max(0.0, float(cv.get("at") or 0))
            except (TypeError, ValueError):
                continue
            room = at[1] - at[0] - when
            if shown is None or room < SHORTEST:
                continue
            covers.append({"media_id": other, "src_in": shown[0], "src_out": round(min(shown[1], shown[0] + room), 3), "at": round(when, 3)})
        covers.sort(key=lambda cv: cv["at"])
        for one, two in zip(covers, covers[1:]):  # one picture at a time
            one["src_out"] = round(min(one["src_out"], one["src_in"] + two["at"] - one["at"]), 3)
        covers = [cv for cv in covers if cv["src_out"] - cv["src_in"] >= SHORTEST]
        out.append({"media_id": mid, "a": at[0], "b": at[1], "sound": c.get("sound") if c.get("sound") in ("own", "with_music", "music_only") else "own",
                    "covers": covers, "title": " ".join(str(c.get("title") or "").split())[:60], "why": " ".join(str(c.get("why") or "").split())[:300],
                    "chapter": " ".join(str(c.get("chapter") or "").split())[:60]})
    return out


def without(cut: list[dict], off: dict[int, list[dict]], words: dict[int, list]) -> list[dict]:
    """The cut with the lines that are not part of the film taken out of every piece that is heard:
    off its start or end, or from its middle, leaving two pieces. What came before an opening
    direction goes with it: nothing had begun."""
    out: list[dict] = []
    for p in cut:
        parts, begun = [(p["a"], p["b"])], False
        if p["sound"] != "music_only":
            kept = [w for w in words.get(p["media_id"], []) if not any(s["t0"] - 0.01 <= w[0] < s["t1"] for s in off.get(p["media_id"], []))]
            for s in off.get(p["media_id"], []):
                a, b = parts[-1]
                if s["t1"] <= a + 0.05 or s["t0"] >= b - 0.05:
                    continue
                before = max([w[1] for w in kept if w[1] <= s["t0"] + 0.01], default=0.0)
                after = min([w[0] for w in kept if w[0] >= s["t1"] - 0.01], default=1e9)
                x, y = max(before, s["t0"] - 0.05), min(after, s["t1"] + 0.1)
                begun = begun or any(a - 0.05 <= w[0] < x for w in kept)
                left = [(a, x)] if x - a >= (SCRAP if begun else 3.0) else []
                rest = [(y, b)] if b - y >= SCRAP else []
                parts = parts[:-1] + left + rest
                if not rest:
                    break
        for k, (a, b) in enumerate(parts):
            piece = {**p, "a": round(a, 3), "b": round(b, 3), "covers": []}
            for cv in p["covers"]:  # they stay with the words they cover
                at = p["a"] + cv["at"]
                if a <= at < b - SHORTEST:
                    piece["covers"].append({**cv, "at": round(at - a, 3), "src_out": round(min(cv["src_out"], cv["src_in"] + b - at), 3)})
            if k:
                piece["chapter"] = ""
            out.append(piece)
    return [no_flashes(p, words.get(p["media_id"], [])) for p in out]


def _inside(lines: list[dict], a: float, b: float) -> list[dict]:
    return [s for s in sentences(lines) if s["t1"] > a + 0.05 and s["t0"] < b - 0.05]


def playback(cut: list[dict], lines: dict[int, list[dict]], seen: dict[int, list[dict]]) -> str:
    """The cut as a viewer meets it."""
    out, at = [], 0.0
    for k, p in enumerate(cut, start=1):
        out.append(f"{k}. at {int(at // 60)}:{at % 60:04.1f}, {p['b'] - p['a']:.1f}s | v{p['media_id']} {p['a']:.2f}-{p['b']:.2f} | sound: {p['sound']} | {p['title']}")
        if p["sound"] != "music_only":
            for s in _inside(lines.get(p["media_id"], []), p["a"], p["b"]):
                cut_off = " (CUT OFF: only part of this is heard)" if s["t0"] < p["a"] - 0.05 or s["t1"] > p["b"] + 0.05 else ""
                out.append(f"     hears {s['speaker'] or 'voice not recognised'}: {s['text']}{cut_off}")
        shown = [b["what"] for b in seen.get(p["media_id"], []) if p["a"] - 0.2 <= b["t"] <= p["b"]]
        if shown:
            out.append("     sees " + " ".join(shown)[:600])
        for cv in p["covers"]:
            out.append(f"     cuts away at {cv['at']:.1f}s to v{cv['media_id']} {cv['src_in']:.1f}-{cv['src_out']:.1f}")
        at += p["b"] - p["a"]
    return "\n".join(out)


def checks(cut: list[dict], media: dict, lines: dict[int, list[dict]], target: float) -> str:
    """What can be checked without watching: length, lines cut off, voices that may be the crew, clips not used."""
    found = []
    total = sum(p["b"] - p["a"] for p in cut)
    if total > target * TOO_LONG:
        found.append(f"It runs {total:.0f} seconds and about {target:.0f} were asked for: {total - target:.0f} seconds too long. Shorten the longest pieces "
                     "to the part that matters, and drop any that repeat what another already shows. The longest: "
                     + ", ".join(f"piece {k} ({p['b'] - p['a']:.0f}s)" for k, p in sorted(enumerate(cut, start=1), key=lambda kp: kp[1]["a"] - kp[1]["b"])[:4]) + ".")
    elif total < target * TOO_SHORT:
        found.append(f"It runs only {total:.0f} seconds and about {target:.0f} were asked for, so there is room for {target - total:.0f} seconds more. Let the key scenes play out "
                     "in full, and add any step of the story, or reaction, that is missing. Never add waiting, repeats or talk about the filming.")
    else:
        found.append(f"It runs {total:.0f} seconds; about {target:.0f} were asked for.")
    whole = [str(k) for k, p in enumerate(cut, start=1) if p["a"] < 0.05 and p["b"] - p["a"] > 2]
    if whole:
        found.append(f"Pieces that play from the very first frame of their clip: {', '.join(whole)}. A take nearly always opens with people waiting: "
                     "start each where something happens.")
    doubtful = []
    for k, p in enumerate(cut, start=1):
        if p["sound"] == "music_only":
            continue
        for s in _inside(lines.get(p["media_id"], []), p["a"], p["b"]):
            if not s["speaker"] or "behind the camera" in s["speaker"] or "never seen" in s["speaker"]:
                doubtful.append(f"piece {k}, {s['t0']:.2f}-{s['t1']:.2f}: \"{s['text']}\"")
    if doubtful:
        found.append("Heard from someone off camera or not recognised, so make sure each belongs in the film: " + "; ".join(doubtful[:20]) + ".")
    used = {p["media_id"] for p in cut} | {cv["media_id"] for p in cut for cv in p["covers"]}
    unused = [f"v{mid}" for mid in media if mid not in used]
    if unused:
        found.append("Clips not used at all: " + ", ".join(unused[:60]) + ". Check in the footage that the story does not need them.")
    return "Worth checking:\n- " + "\n- ".join(found) + "\n"


def slot(base: str, k: int) -> str:
    """Where the k-th piece sorts in the film: a second apart, so a shot can be slid between two."""
    return (datetime.fromisoformat(base) + timedelta(seconds=k)).isoformat(timespec="microseconds")


def fits(con: sqlite3.Connection, settings: dict, ep: llm.Endpoint) -> bool:
    """Can the model take in all the footage at once?"""
    media = footage(con)
    if not media or sum(m["duration"] or 0.0 for m in media) > MOST_FOOTAGE:
        return False
    return sum(len(t) for t in log(con, media).values()) <= (CLOUD_CHARS if ep.provider in llm.PROVIDERS else LOCAL_CHARS)


def sort_lines(con: sqlite3.Connection, settings: dict, brief: str, ep: llm.Endpoint, media: list, lines: dict[int, list[dict]],
               note: Callable[[str], None]) -> dict[int, list[dict]]:
    """Which lines are not part of the film: "Action!", directions, false starts. Asked by itself,
    as a small model cutting the film at the same time lets them through."""
    every = numbered(media, lines)
    if not every:
        return {}
    text = "\n\n".join(log(con, media, lines, numbers=True).values())
    system = LINES_SYSTEM.format(brief=brief)
    digest = hashlib.sha1("|".join([RULES_VERSION, ep.model, system, text]).encode()).hexdigest()
    reply = _stored(con, "lines", digest)
    if reply is None:
        try:
            reply = _ask(ep, system, text, LINES_SCHEMA, max_tokens=1000 + 70 * len(every),
                         num_ctx=min(65536, 6144 + len(text) // 2 + 70 * len(every)), think=settings.get("planner_think"))
        except llm.LLMError as exc:
            note(f"The lines could not be sorted into film and not film ({exc})")
            return {}
        _store(con, "lines", digest, reply)
    out: dict[int, list[dict]] = {}
    for r in reply.get("lines") or []:
        k = clip_id(r.get("line"))
        if r.get("kind") in KINDS[1:] and f"L{k}" in every:
            mid, s = every[f"L{k}"]
            if s not in out.setdefault(mid, []):
                out[mid].append(s)
    for mid, s in every.values():  # nobody in a story calls "Action!" by itself: this much needs no model
        if SLATE.match(s["text"]) and s not in out.setdefault(mid, []):
            out[mid].append(s)
    out = {mid: group for mid, group in out.items() if group}
    for group in out.values():
        group.sort(key=lambda s: s["t0"])
    if out:
        note("Not part of the film, so never heard in it: " + "; ".join(f"\"{s['text']}\" (v{mid})" for mid, group in out.items() for s in group))
    return out


def write(con: sqlite3.Connection, settings: dict, brief: str, ep: llm.Endpoint, progress: Callable[[float, str], None] | None = None,
          note: Callable[[str], None] | None = None, enter: Callable[[str], None] | None = None, music: bool = True) -> dict:
    """Have the model write the cut, look at how it plays, and hand in its final version. Raises
    ValueError or LLMError when it gives nothing that can be used."""
    from . import edit, eyes

    note = note or (lambda text: None)
    media_rows = footage(con)
    total = sum(m["duration"] or 0.0 for m in media_rows)
    if total <= WATCH_ALL:
        if enter:
            enter("look")
        did = eyes.watch(con, settings, media_rows, (lambda k, n: progress(k / n, f"Watching every second: {k} of {n} stretches")) if progress else None)
        if did["looks"]:
            note(f"{settings['vision_model']} watched all {total:.0f} seconds and logged what happens"
                 + (f" ({did['failed']} of {did['looks']} stretches could not be read)" if did["failed"] else ""))
    if enter:
        enter("film")
    media = {m["id"]: m for m in media_rows}
    lines = spoken(con)
    words = {mid: clip_words(ls) for mid, ls in lines.items()}
    seen = eyes.seen(con)
    off = sort_lines(con, settings, brief, ep, media_rows, lines, note)
    text = "THE FOOTAGE\n\n" + "\n\n".join(log(con, media_rows, lines, off=off).values())
    # What you placed or took out by hand comes first, and the film is built around it.
    kept = [r for r in edit.load(con) if r["manual"] and r["media_id"] in media]
    gone = [r for r in con.execute("SELECT media_id, src_in, src_out FROM edit_rejects") if r["media_id"] in media]
    locked = ""
    if kept:
        locked += ("8. These pieces were placed by hand. Each must be in the film with exactly these times: list it where it belongs: "
                   + "; ".join(f"v{r['media_id']} {r['src_in']:.2f}-{r['src_out']:.2f}" for r in kept) + ".\n")
    if gone:
        locked += "9. These were taken out by hand. Do not use them: " + "; ".join(f"v{r['media_id']} {r['src_in']:.2f}-{r['src_out']:.2f}" for r in gone) + ".\n"
    seconds = float(settings["target_minutes"]) * 60 - edit.cards_seconds(settings)
    silent = "" if music else "This film has no music, so a piece that is not \"own\" plays in silence: use that only for pictures that need no sound."
    system = CUT_SYSTEM.format(brief=brief, length=spell(max(seconds, 5.0) / 60), music=silent, locked=locked)
    kw = dict(max_tokens=8000, num_ctx=min(65536, 14336 + len(text) // 2), think=settings.get("planner_think"))
    digest = hashlib.sha1("|".join([RULES_VERSION, ep.model, system, text]).encode()).hexdigest()
    note(f"{ep.model} is cutting the film from a timed log of {len(media_rows)} clips")

    def ask(key: str, digest: str, user: str) -> dict:
        reply = _stored(con, key, digest)
        if reply is None:
            reply = _ask(ep, system, user, CUT_SCHEMA, **kw)
            _store(con, key, digest, reply)
        return reply

    if progress:
        progress(0.2, f"{ep.model} is cutting the film")
    reply = ask("cut", digest, text)
    cut = without(pieces(reply, media, words), off, words)
    if len(cut) < 2:
        raise ValueError(f"{ep.model} did not give a usable cut")
    note(f"First cut: {len(cut)} pieces, {sum(p['b'] - p['a'] for p in cut):.0f} seconds. Playing it back to {ep.model} to check")
    for k in range(1, REVIEWS + 1):
        if progress:
            progress(0.25 + 0.35 * k, "Playing the cut back and putting it right")
        played = REVIEW.format(played=playback(cut, lines, seen), checks=checks(cut, media, lines, seconds))
        try:
            again = ask(f"cut:{k}", hashlib.sha1((digest + text + played).encode()).hexdigest(), f"{text}\n\n{played}")
        except llm.LLMError as exc:
            note(f"Looking the cut over failed ({exc}), so it stands as it was")
            break
        better = without(pieces(again, media, words), off, words)
        if len(better) >= 2:
            reply, cut = again, better
        total = sum(p["b"] - p["a"] for p in cut)
        note(f"After looking it over: {len(cut)} pieces, {total:.0f} seconds")
        if seconds * TOO_SHORT <= total <= seconds * TOO_LONG:
            break

    total, long = sum(p["b"] - p["a"] for p in cut), ""
    if total > seconds * TOO_LONG:
        long = (f"{ep.model} could not get the film down to the length you asked for: its shots run {spell(total / 60)}, not {spell(seconds / 60)}. "
                "Ask for it to be shorter, trim it on the Timeline, or plan with a stronger model.")
    base = min(m["captured_at"] for m in media_rows)
    passages, reasons, chapters = [], {}, []
    for k, p in enumerate(cut):
        m = media[p["media_id"]]
        mine = next((r for r in kept if r["media_id"] == p["media_id"] and min(r["src_out"], p["b"]) - max(r["src_in"], p["a"])
                     > 0.5 * min(r["src_out"] - r["src_in"], p["b"] - p["a"])), None)
        if mine is not None:  # yours: the times stay as you set them, in the place the model found for it
            p["a"], p["b"] = mine["src_in"], mine["src_out"]
            con.execute("UPDATE edit_items SET order_at = ? WHERE id = ?", (slot(base, k), mine["id"]))
        said = " ".join(w[2] for w in words.get(m["id"], []) if w[1] > p["a"] + 0.05 and w[0] < p["b"] - 0.05)
        own = p["sound"] == "own"
        passages.append(Passage(f"c{k + 1}", m["id"], p["a"], p["b"], m["captured_at"], m["event_id"], p["title"], p["title"], 5,
                                said, [], kind="talk" if own and said else "moment", heard=own, covers=p["covers"],
                                sound={"own": None, "with_music": "mixed", "music_only": "muted"}[p["sound"]]))
        reasons[f"c{k + 1}"] = p["why"]
        if p["chapter"]:
            chapters.append({"at": f"c{k + 1}", "title": p["chapter"]})
    con.commit()
    described = understand.for_media(con)
    used = {p["media_id"] for p in cut} | {cv["media_id"] for p in cut for cv in p["covers"]}
    result = {"exact": True, "base": base, "outline": reply.get("outline") or "", "approach": reply.get("approach") or "", "chapters": chapters,
              "passages": [asdict(p) for p in passages], "reasons": {k: v for k, v in reasons.items() if v}, "scenes": [],
              "considered": [{"id": f"v{mid}", "topic": Path(m["path"]).name, "summary": (described.get(mid) or {}).get("summary", ""),
                              "rating": (described.get(mid) or {}).get("interest", 3), "seconds": round(m["duration"] or 0.0, 1), "when": m["captured_at"],
                              "chosen": mid in used, "kind": "clip"} for mid, m in media.items()],
              "problem": long, "failed": 0, "parts": 1, "candidates": len(media), "model": ep.model}
    for c in chapters:
        note(f"Chapter: {c['title']}")
    for k, p in enumerate(cut, start=1):
        note(f"{k}. v{p['media_id']} {p['a']:.1f}s to {p['b']:.1f}s: {p['title']}" + (f". {p['why']}" if p["why"] else ""))
    return result
