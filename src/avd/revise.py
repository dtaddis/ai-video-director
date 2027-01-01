"""Changes to the cut, asked for in words.

Once a film has been directed and is nearly right, re-directing it would plan it afresh and
lose what was good. Instead the planning model is shown the cut as it stands, shot by shot
with where each falls in the film, and the footage it could draw on, and is asked for the
few changes you want: a shot brought back, something shown at a particular moment, a shot
taken out (or part of one), started or ended at another instant, moved or silenced. Only those
are made; every other shot stays exactly where it is. Then it is shown the result and asked
whether anything it was asked for is still to do.

The model sees text (descriptions written on this computer, what was said, dates and
names), as when directing, and never a picture. Footage short enough is given second by second. A
long library is narrowed to the files that best match what you asked for, so a model with a
modest context window can still do it."""
from __future__ import annotations

import math
import re
import sqlite3
from datetime import datetime
from typing import Callable

from . import cutting, db, edit, llm, understand
from .director import _brief
from .script import SENTENCE_END, clip_words

SCHEMA = llm.obj(
    changes={"type": "array", "items": llm.obj(
        action={"type": "string", "enum": ["add", "remove", "retime", "replace", "move", "mute"]},
        shot={"type": "string"},  # s14: the shot changed; "" when adding
        clip={"type": "string"},  # v123 or p45: the file to show; only when adding or replacing
        start={"type": "number"},  # seconds into the clip; when removing, the part to take out (0 and 0: all of it); when retiming, where the shot now starts
        end={"type": "number"},
        place={"type": "string", "enum": ["before", "after", ""]},
        next_to={"type": "string"},  # the shot it goes before or after
        why={"type": "string"},
    )},
    unmet={"type": "array", "items": {"type": "string"}},
    summary={"type": "string"},
)

SYSTEM = """You are the editor of a film. The person making it has watched the current cut and now asks for a few specific changes.
{brief}
Make the changes they ask for and nothing else. Every shot you are not asked to change stays exactly as it is, so never tidy up, shorten or reorder anything on your own.

You are given:
- THE CUT: every shot in order. Each line: shot id | where it starts in the film (minutes:seconds) | how long | date filmed | the file and the part used | what is seen | what is said in it, each sentence with its times in seconds into the clip and who says it, where known. A shot marked 'own sound not heard' plays without its sound. A shot marked 'locked' was adjusted by hand: change it only when asked by name or by time.
- THE LIBRARY: the footage it can draw on. When it is long, the files whose descriptions best match their words come first. A video (id like v12) lists what is seen in each stretch, with times in seconds into the clip, and the words said with their times. A photo has an id like p40. A file already in the film says which shot uses it; one marked 'taken out earlier' was in the film once and removed.

Each change is one of:
- add: show part of a library file. clip = its id; start and end = seconds into the clip (for a photo, 0 and 0). place = "before" or "after" and next_to = the shot it goes next to.
- replace: show a library file in place of a shot. shot = the shot it replaces; clip, start and end as for add.
- remove: take out a shot, or part of one. shot = its id. To take out the whole shot, start and end are 0 and 0. To take out only part of it and keep the rest, start and end = the part that goes, in seconds into the clip: a shot 4.0s-12.0s that opens with [4.1-4.6s] "Action!" loses 4.0 to 4.7 and plays on from there.
- retime: set exactly where a shot starts and ends, to start it later, end it sooner, or let it run on. shot = its id; start and end = its new first and last second into the clip. The library gives the time of every sentence and of what happens in the clip, so you can choose to a tenth of a second.
- mute: keep a shot's picture and silence its own sound. shot = its id. start and end are 0 and 0 for the whole shot, or the seconds into the clip to silence, when only a line of it is unwanted. A line at the very start or end of a shot is better taken out with remove.
- move: put a shot somewhere else. shot = its id; place and next_to = where it goes.
Replace, remove or mute a shot only when what they ask for calls for it. To bring something back or show something, add it.
When they do not want to hear or see something, go through THE CUT and deal with every shot that has it, and only those: take out just that part when the rest of the shot is worth keeping, mute the shot when only the sound is unwanted, and take out the whole shot when nothing worth keeping is left. Someone marked "never seen in the picture" is heard but not in shot, usually the person filming. When they say what the film should start or end with, remove the shots before or after it.
Leave every field that does not apply as "" or 0.

Choosing the part of a clip: a picture with no one talking needs 3 to 6 seconds around the moment that matters; when someone speaks, include their whole sentence, from just before the first word to just after the last. Use the times the library gives. Start after "Action!" and any direction, and end before the next one.
When they name a time in the film ("at 2:30", "near the end"), place the change next to the shot playing then. When they describe something to bring back, find it by what is seen, what is said, who is in it and the date, and prefer a file that is not already in the film.
If something they ask for is not in the library, make no change for it and say so in unmet, in a short sentence.
why: one short sentence for each change. summary: one or two sentences on what you changed."""

STOP = set("a an the and or but of to in on at for with from by is are was were be been it its this that these those i we you he she they them "
           "me us my our your his her their there here as so if then than too very just can could would should will shall do does did "
           "please put make get show bring back add remove take out more less some any all film shot shots clip clips bit part one "
           "where when what who which into onto about around near before after again also".split())
REVIEW = """

You have already made these changes to the cut:
{done}
THE CUT below is how it stands now. Go through it once more, shot by shot, against what they asked for. Is there a shot that still has what they wanted gone, a direction such as "Action!" still heard, or a part of the request not dealt with? Each place looked up for you is still in the cut now: any they do not want is a change still needed. List only the changes still needed, with the shot ids as they are now. If all of it is done, changes is empty. Never undo a change you made, and never do anything they did not ask for."""

CLOUD_CHARS = 300_000  # of library: Claude or OpenAI read a very large one at once
LOCAL_CHARS = 30_000  # of library: a model on this computer reads the files that best match what was asked (the cut is always shown whole)
DETAIL_CHARS = 60_000  # of library, given second by second, even to a model on this computer
SCRAP = 0.6  # seconds: when part of a shot is taken out, a piece shorter than this is not worth keeping
MAX_SHOT = 90.0  # seconds: a longer part than this was not what anyone meant


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _name(text: str, letters: str) -> int | None:
    """The number in an id the model gave ('s14', 'v3522 (the cake)', '3522'), or None."""
    found = re.search(rf"\b[{letters}]?(\d+)\b", text or "", re.I)
    return int(found.group(1)) if found else None


def _starts(settings: dict, rows: list) -> list[float]:
    """Where each shot starts in the film, in seconds, after the opening card if there is one."""
    at, out = float(settings["start_card_seconds"]) if rows and settings.get("start_card") else 0.0, []
    for r in rows:
        out.append(at)
        at += r["src_out"] - r["src_in"]
    return out


def times_asked(request: str, rows: list, starts: list[float]) -> tuple[str, list[tuple[float, int]]]:
    """Which shot is playing at each time the request names ("at 2:30"), worked out here, as a
    small model easily misreads a long list of times. Returns the hint for the model and, for
    each time, (seconds into the film, index of the shot playing then)."""
    hints, found = [], []
    for m, s in dict.fromkeys(re.findall(r"\b(\d{1,3}):([0-5]\d)\b", request)):
        t = int(m) * 60 + int(s)
        k = max((i for i, a in enumerate(starts) if a <= t), default=0)
        end = starts[k] + rows[k]["src_out"] - rows[k]["src_in"]
        hints.append(f"At {m}:{s} into the film, s{k + 1} is playing ({_clock(starts[k])} to {_clock(end)})."
                     if t < end + 1 else f"{m}:{s} is after the last shot, s{len(rows)}, which ends at {_clock(end)}.")
        found.append((float(t), k))
    return " ".join(hints), found


def heard_asked(con: sqlite3.Connection, settings: dict, request: str, rows: list, speech: dict) -> str:
    """Where the lines the request quotes, and the people it names, are heard in the cut. Looked up
    here, as a model reading a long cut finds one of them and misses the next."""
    heard = edit.hearing(con, rows, settings)
    lines = []  # (shot number, sentence) for all that is heard
    for k, r in enumerate(rows, start=1):
        if r["kind"] == "video" and heard[r["id"]] != "muted":
            lines += [(k, s) for s in cutting.sentences(speech.get(r["media_id"], []))
                      if s["t1"] > r["src_in"] + 0.1 and s["t0"] < r["src_out"] - 0.1]

    def plain(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.lower().replace("’", "").replace("'", "")))

    def places(found: list) -> str:
        return "; ".join(f"s{k} {s['t0']:.1f}-{s['t1']:.1f}s" + (f" ({s['text']})" if len(s["text"]) < 60 else "") for k, s in found[:12])

    opens = re.search(r"\b(start|begin|open)\w*\b[^.\"“]{0,40}[\"“]([^\"”]+)", request, re.I)
    out = []
    for q in dict.fromkeys(a or b for a, b in re.findall(r'"([^"]{2,120})"|“([^”]{2,120})”', request)):
        found = [(k, s) for k, s in lines if plain(q) and f" {plain(q)} " in f" {plain(s['text'])} "]
        if found:
            first = found[0][0]
            out.append(f'"{q}" is heard in the cut at: {places(found)}.')
            if opens and opens.group(2) == q:
                gone = "s1" if first == 2 else f"every shot from s1 to s{first - 1}"
                out.append(f"The film starts with it already, in s{first}." if first == 1 else
                           f"It is first heard in s{first}, so for the film to start with it, remove {gone}, whole. It is in the film: do not add it.")
    for name in sorted({s["speaker"].split(",")[0] for _, s in lines if s["speaker"]}):
        if re.search(rf"\b{re.escape(name)}\b", request, re.I):
            found = [(k, s) for k, s in lines if (s["speaker"] or "").split(",")[0] == name]
            if len(found) == len(lines):
                continue  # the only one who speaks: that tells the model nothing
            out.append(f"{name} is heard in the cut at: {places(found)}" + (f", and {len(found) - 12} more times." if len(found) > 12 else "."))
    return "\n".join(f"- {o}" for o in out)


# "Bring back the candles" must not cost the film another shot, and a small model will sometimes
# swap one out. So when a request only asks for something to be added, nothing may be taken out,
# trimmed or silenced. Any other request is taken at its word: there are too many ways to say
# that something should go ("not any shot of...", "we shouldn't hear...") to list them all.
ADDS = re.compile(r"\b(bring\w*|add\w*|insert\w*|includ\w*|put\w*|show\w*|use|see|give)\b", re.I)
TAKE_OUT = re.compile(r"\b(remov\w*|take\w* (\w+ ){0,3}out|(?<!the )(?<!this )(?<!my )(?<!our )cut|drop\w*|lose|replac\w*|instead|swap\w*|"
                      r"switch\w*|delet\w*|rid of|without|rather than|fewer|less|shorter|skip\w*|no more|don'?t need|do not need|too many|"
                      r"too long|change|not?|never|none|nothing|\w+n['’]t|cannot|only|avoid\w*|hid(e|ing)|mut(e|ed|ing)|silen\w*|trim\w*|"
                      r"shorten\w*|tighten\w*|(start|begin|open|end|finish)\w* (from|with|on))\b", re.I)


def may_take_out(request: str) -> bool:
    """May the model take away from the film? Not when the request only asks for additions.
    Words quoted from the film ("No, wait!") say nothing about what is being asked for."""
    asked = _unquoted(request)
    return bool(TAKE_OUT.search(asked)) or not ADDS.search(asked)


def _unquoted(request: str) -> str:
    return re.sub(r'"[^"]*"|“[^”]*”', " ", request)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 1 and w not in STOP}


def _speech(con: sqlite3.Connection) -> dict[int, list[dict]]:
    """What is said in each clip and by whom, without the hums and mumbles the transcriber guessed at."""
    return {mid: [s for s in lines if not s["unclear"]] for mid, lines in cutting.spoken(con).items()}


def _people(con: sqlite3.Connection) -> dict[int, list[str]]:
    out: dict[int, set] = {}
    for r in con.execute("SELECT DISTINCT f.media_id, p.name FROM faces f JOIN people p ON p.id = f.person_id "
                         "WHERE p.name IS NOT NULL AND NOT p.hidden"):
        out.setdefault(r["media_id"], set()).add(r["name"])
    return {k: sorted(v) for k, v in out.items()}


def said_in(lines: list[dict], a: float, b: float) -> str:
    """What is said between a and b of a clip, sentence by sentence, each with its times and who
    says it, so one sentence can be trimmed off. The transcriber often runs several together."""
    out, last = [], None
    for s in lines:
        if s["t1"] <= a + 0.1 or s["t0"] >= b - 0.1:
            continue
        run: list = []
        words = clip_words([s])
        for k, w in enumerate(words):
            run.append(w)
            if k + 1 < len(words) and not w[2].endswith(SENTENCE_END):
                continue
            t0, t1 = run[0][0], run[-1][1]
            if t1 > a + 0.1 and t0 < b - 0.1:
                who = f" {s['speaker']}:" if s["speaker"] and s["speaker"] != last else ""
                last = s["speaker"]
                out.append(f"[{t0:.1f}-{t1:.1f}s]{who} {' '.join(x[2] for x in run)}")
            run = []
    return " ".join(out)


def cut_text(con: sqlite3.Connection, settings: dict, rows: list, described: dict, speech: dict, room: int = 160,
             talk: int = 600) -> str:
    """The film as it stands, one line per shot, s1 first."""
    at = float(settings["start_card_seconds"]) if rows and settings.get("start_card") else 0.0
    heard = edit.hearing(con, rows, settings)
    lines = []
    for k, r in enumerate(rows, start=1):
        a, b = r["src_in"], r["src_out"]
        when = datetime.fromisoformat(r["captured_at"])
        info = described.get(r["media_id"])
        part = max(info["parts"], key=lambda q: min(b, q["t1"] or b) - max(a, q["t0"] or 0), default=None) if info else None
        shows = ((part or {}).get("summary") or (info or {}).get("summary") or "").strip()[:room]
        said = said_in(speech.get(r["media_id"], []), a, b)[:talk]
        if r["kind"] == "photo":
            used = f"photo p{r['media_id']}"
        else:
            used = f"video v{r['media_id']} {a:.1f}s-{b:.1f}s"
        marks = [m for m in ("opening shot" if r["anchor"] == "start" else "", "closing shot" if r["anchor"] == "end" else "",
                             "locked" if r["manual"] else "",
                             "own sound not heard" if r["kind"] == "video" and heard[r["id"]] == "muted" else "") if m]
        lines.append(f"s{k} | {_clock(at)} | {b - a:.0f}s | {when:%a %d %b %Y %H:%M} | {used}" + (f" | {', '.join(marks)}" if marks else "")
                     + (f" | seen: {shows}" if shows else "") + (f" | said: {said}" if said else ""))
        at += b - a
    if settings.get("end_card"):
        lines.append(f"(the closing card follows at {_clock(at)})")
    return "\n".join(lines)


def library(con: sqlite3.Connection, rows: list, described: dict, speech: dict, request: str, budget: int,
            detail: dict[int, str] | None = None) -> tuple[str, int, int]:
    """The footage the model may draw on, as text within `budget` characters: the files that best
    match what was asked for first, then the most interesting, shown in date order.
    With `detail` (see cutting.log), each video is given second by second instead of in outline.
    Returns the text, how many files are shown and how many there are."""
    people = _people(con)
    in_film: dict[int, list[str]] = {}
    for k, r in enumerate(rows, start=1):
        in_film.setdefault(r["media_id"], []).append(f"s{k}")
    taken: dict[int, list[str]] = {}
    for r in con.execute("SELECT media_id, src_in, src_out FROM edit_rejects"):
        taken.setdefault(r["media_id"], []).append(f"{r['src_in'] or 0:.1f}s-{r['src_out'] or 0:.1f}s")
    entries = []
    for m in con.execute(f"SELECT id, kind, captured_at, duration FROM media WHERE {db.ACTIVE} AND (choice IS NULL OR choice != 'exclude') "
                         "ORDER BY captured_at, id"):
        info = described.get(m["id"])
        if info and info["junk"]:
            continue
        when = datetime.fromisoformat(m["captured_at"])
        head = (f"v{m['id']} | VIDEO {when:%a %d %b %Y %H:%M} | {m['duration'] or 0:.0f}s" if m["kind"] == "video"
                else f"p{m['id']} | PHOTO {when:%a %d %b %Y %H:%M}")
        if people.get(m["id"]):
            head += f" | with {', '.join(people[m['id']])}"
        if in_film.get(m["id"]):
            head += f" | in the film as {', '.join(in_film[m['id']])}"
        if taken.get(m["id"]):
            head += f" | taken out earlier: {', '.join(taken[m['id']])}"
        lines = [head]
        if detail and m["id"] in detail:
            lines += detail[m["id"]].split("\n")[1:]
        elif info:
            if m["kind"] == "video" and len(info["parts"]) > 1:
                for q in info["parts"][:10]:
                    lines.append(f"  {q['t0']:.0f}s-{q['t1']:.0f}s seen: {(q.get('summary') or '').strip()[:220]}")
            else:
                lines.append(f"  seen: {info['summary'][:300]}")
            if info.get("occasion"):
                lines[0] += f" | {info['occasion']}"
        said = speech.get(m["id"], [])
        if said and not (detail and m["id"] in detail):
            words = " ".join(f"[{s['t0']:.1f}s]" + (f" {s['speaker']}:" if s["speaker"] else "") + f" {s['text']}" for s in said)
            lines.append(f"  said: {words[:700]}")
        text = "\n".join(lines)
        entries.append({"text": text, "words": _words(text), "interest": (info or {}).get("interest", 2), "order": len(entries)})
    if not entries:
        return "", 0, 0
    # Rare words count most: "candles" picks out a birthday, "the" picks out nothing.
    asked = _words(request)
    df = {w: sum(1 for e in entries if w in e["words"]) for w in asked}
    idf = {w: math.log(1 + len(entries) / n) for w, n in df.items() if n}
    for e in entries:
        e["match"] = sum(v for w, v in idf.items() if w in e["words"])
        e["score"] = e["match"] * 10 + e["interest"]
    chosen, used = [], 0
    for e in sorted(entries, key=lambda e: (-e["score"], e["order"])):
        if used + len(e["text"]) > budget and chosen:
            continue
        chosen.append(e)
        used += len(e["text"]) + 1
    if len(chosen) == len(entries):
        chosen.sort(key=lambda e: e["order"])  # the whole library, by date
        return "\n".join(e["text"] for e in chosen), len(chosen), len(entries)
    # Part of it: the files that best match the words asked for come first, where a small
    # model cannot miss them, then the rest by date.
    best = sorted((e for e in chosen if e["match"]), key=lambda e: -e["match"])[:12]
    rest = sorted((e for e in chosen if e not in best), key=lambda e: e["order"])
    text = ("BEST MATCHES for the words they used:\n" + "\n".join(e["text"] for e in best) + "\n\nOTHER FILES, by date:\n" if best else "") \
        + "\n".join(e["text"] for e in rest)
    return text, len(chosen), len(entries)


def _span(con: sqlite3.Connection, settings: dict, media_id: int, start: float, end: float) -> tuple[float, float] | None:
    """The part of a file to show, kept within the file and to a sensible length; None to let
    the app choose (a photo, or times that make no sense)."""
    m = con.execute("SELECT kind, duration FROM media WHERE id = ?", (media_id,)).fetchone()
    if m is None or m["kind"] != "video":
        return None
    duration = m["duration"] or 0.0
    a, b = max(0.0, float(start or 0)), min(duration, float(end or 0))
    if b - a < cutting.SHORTEST:
        return None
    return a, min(b, a + MAX_SHOT)


def _part(shot, change: dict) -> tuple[float, float] | None:
    """The part of a shot to take out, in seconds into its file; None for the whole shot."""
    a, b = float(change.get("start") or 0), float(change.get("end") or 0)
    lo, hi = shot["src_in"], shot["src_out"]
    if shot["kind"] != "video" or b <= a:
        return None
    if b <= lo and b <= hi - lo + 0.5:
        a, b = a + lo, b + lo  # small models sometimes count from the start of the shot
    if b <= lo or a >= hi:
        raise ValueError("that part is not in the shot")  # better to do nothing than lose the whole shot
    return a, b


def _left(lo: float, hi: float, part: tuple[float, float] | None) -> list[tuple[float, float]]:
    """What stays of lo..hi when `part` of it is taken out, leaving no scraps."""
    if part is None:
        return []
    a, b = part
    if b <= lo or a >= hi:
        return [(lo, hi)]
    return [(x, y) for x, y in ((lo, a), (b, hi)) if y - x >= SCRAP]


def _silence(con: sqlite3.Connection, item_id: int, a: float, b: float, pieces: list[int]) -> float:
    """Silence a to b of a shot and leave the rest of its sound: the shot becomes up to three that
    play straight on from one another. Returns the seconds silenced."""
    now = con.execute("SELECT src_in, src_out, sound FROM edit_items WHERE id = ?", (item_id,)).fetchone()
    lo, hi = now["src_in"], now["src_out"]
    a, b = max(a, lo), min(b, hi)
    if b - a < 0.05 or now["sound"] == "muted":
        return 0.0
    if a - lo < cutting.SHORTEST:  # no slivers either side
        a = lo
    if hi - b < cutting.SHORTEST:
        b = hi
    last = item_id
    for x, y, muted in ((lo, a, False), (a, b, True)):
        if y - x <= 0 or y >= hi:
            continue
        copy = edit.duplicate(con, last)
        edit.trim(con, copy, x, y)
        pieces.insert(pieces.index(last), copy)
        if muted:
            con.execute("UPDATE edit_items SET sound = 'muted' WHERE id = ?", (copy,))
        edit.trim(con, last, y, hi)
    if b >= hi:
        con.execute("UPDATE edit_items SET sound = 'muted' WHERE id = ?", (last,))
    con.commit()
    return b - a


def _place(con: sqlite3.Connection, item_id: int, place: str, next_to: int | None) -> bool:
    """Slide a shot to just before or after another. False when there is nothing to go by."""
    if next_to is None or place not in ("before", "after"):
        return False
    rows = edit.load(con)
    target = next((r for r in rows if r["id"] == next_to), None)
    if target is None:
        return False
    free = [r for r in rows if not r["anchor"] and r["id"] != item_id]
    if target["anchor"] == "start":
        to = 0
    elif target["anchor"] == "end":
        to = len(free)
    else:
        k = next(k for k, r in enumerate(free) if r["id"] == next_to)
        to = k + (1 if place == "after" else 0)
    con.execute("UPDATE edit_items SET anchor = NULL WHERE id = ?", (item_id,))
    edit.move(con, item_id, to)
    return True


def apply(con: sqlite3.Connection, settings: dict, reply: dict, rows: list, note: Callable[[str], None],
          may_remove: bool = True, at: tuple[float, int] | None = None, request: str = "") -> tuple[int, list[str]]:
    """Make the changes the model asked for, in its order. Shots are named by where they were in
    the cut it was shown, so a shot taken out earlier in the list can no longer be moved. Every
    shot added or moved is locked, so directing the film again later keeps your changes.
    Unless `may_remove`, nothing is taken out: a replacement goes in beside the shot instead.
    With `at` (seconds into the film, and the shot playing then) a single new shot goes there,
    wherever the model put it. Returns how many changes were made, and in words, those that were not."""
    starts = _starts(settings, rows)
    gone: set[int] = set()
    held: list[str] = []  # shots the model wanted to take away from, though only additions were asked for
    skipped: list[str] = []
    made = 0

    def skip(text: str) -> None:
        skipped.append(text)
        note(text)

    # The shots each one has become: more than one once a part has been taken out of its middle.
    pieces: dict[int, list[int]] = {r["id"]: [r["id"]] for r in rows}

    def length(shot_id: int) -> float:
        marks = ",".join("?" * len(pieces[shot_id]))
        return con.execute(f"SELECT COALESCE(SUM(src_out - src_in), 0) FROM edit_items WHERE id IN ({marks})", pieces[shot_id]).fetchone()[0]

    def beside(shot_id: int, place: str) -> int:
        return pieces[shot_id][0 if place == "before" else -1]

    def number(name: str) -> int | None:
        k = _name(name, "s")
        return k if k is not None and 1 <= k <= len(rows) else None

    def shot(name: str):
        k = number(name)
        return None if k is None or rows[k - 1]["id"] in gone else rows[k - 1]

    def label(name: str) -> str:
        k = number(name)
        return f"shot {k} (at {_clock(starts[k - 1])})"

    def where(change: dict) -> str:
        return f" {change.get('place')} {label(change.get('next_to'))}" if number(change.get("next_to")) and change.get("place") else ""

    def media_of(clip: str) -> sqlite3.Row | None:
        mid = _name(clip, "vp")
        if mid is None:
            return None
        return con.execute(f"SELECT id, kind, captured_at FROM media WHERE id = ? AND {db.ACTIVE}", (mid,)).fetchone()

    changes = [dict(c) for c in reply.get("changes") or [] if isinstance(c, dict)]
    for c in changes:
        if c.get("action") == "replace" and not may_remove:
            c.update(action="add", place="before", next_to=c.get("shot") or "")
            if number(c["next_to"]):
                held.append(f"replace {label(c['next_to'])}")
                note(f"Kept {label(c['next_to'])}, which the model wanted to replace: your request read as only adding to the film")
    adds = [c for c in changes if c.get("action") == "add"]
    if at is not None and len(adds) == 1:
        t, k = at
        near = number(adds[0].get("next_to"))
        if near is None or abs(near - 1 - k) > 1:
            # The time you named wins: the new shot goes in at the cut nearest to it.
            end = starts[k] + rows[k]["src_out"] - rows[k]["src_in"]
            adds[0].update(next_to=f"s{k + 1}", place="before" if t - starts[k] < end - t else "after")

    for change in changes:
        action = change.get("action")
        why = (change.get("why") or "").strip()
        why = f": {why}" if why else ""
        try:
            if action in ("add", "replace"):
                m = media_of(change.get("clip"))
                old = shot(change.get("shot")) if action == "replace" else None
                if m is None or (action == "replace" and old is None):
                    skip(f"Skipped a change the model asked for: it named {'a shot' if m else 'a file'} that is not there")
                    continue
                span = _span(con, settings, m["id"], change.get("start"), change.get("end"))
                if span and action == "add" and request and not ADDS.search(_unquoted(request)) and any(
                        r["media_id"] == m["id"] and min(r["src_out"], span[1]) - max(r["src_in"], span[0]) > 0.8 * (span[1] - span[0]) for r in edit.load(con)):
                    skip("Skipped a shot the model wanted to add, as that moment is in the film already")
                    continue
                new_id = edit.add_media(con, settings, m["id"], span)
                if new_id is None:
                    continue
                item = con.execute("SELECT src_in, src_out FROM edit_items WHERE id = ?", (new_id,)).fetchone()
                what = (f"the photo from {datetime.fromisoformat(m['captured_at']):%d %b}" if m["kind"] == "photo" else
                        f"{item['src_out'] - item['src_in']:.0f}s of the video from {datetime.fromisoformat(m['captured_at']):%d %b %H:%M}")
                if old is not None:
                    _place(con, new_id, "before", beside(old["id"], "before"))
                    for i in pieces[old["id"]]:
                        edit.remove(con, i)
                    gone.add(old["id"])
                    note(f"{label(change['shot']).capitalize()} replaced with {what}{why}")
                else:
                    target = shot(change.get("next_to"))
                    placed = _place(con, new_id, change.get("place") or "", beside(target["id"], change.get("place")) if target else None)
                    note(f"Added {what}" + (where(change) if placed else ", in date order") + why)
            elif action == "remove":
                old = shot(change.get("shot"))
                if old is None:
                    continue
                if not may_remove:
                    held.append(f"take out {label(change['shot'])}")
                    note(f"Kept {label(change['shot'])}, which the model wanted to take out: your request read as only adding to the film")
                    continue
                part, was = _part(old, change), length(old["id"])
                for item_id in list(pieces[old["id"]]):
                    now = con.execute("SELECT src_in, src_out FROM edit_items WHERE id = ?", (item_id,)).fetchone()
                    left = _left(now["src_in"], now["src_out"], part)
                    if not left:
                        edit.remove(con, item_id)
                        pieces[old["id"]].remove(item_id)
                        continue
                    if len(left) == 2:  # what is left either side plays on as it was
                        copy = edit.duplicate(con, item_id)
                        edit.trim(con, copy, *left[0])
                        pieces[old["id"]].insert(pieces[old["id"]].index(item_id), copy)
                    if left[-1] != (now["src_in"], now["src_out"]):
                        edit.trim(con, item_id, *left[-1])
                if pieces[old["id"]]:
                    lost = was - length(old["id"])
                    if lost < 0.05:
                        continue
                    note(f"Took {lost:.1f}s out of {label(change['shot'])}{why}")
                else:
                    gone.add(old["id"])
                    note(f"Took out {label(change['shot'])}{why}")
            elif action == "retime":
                old = shot(change.get("shot"))
                if old is None or old["kind"] != "video" or not pieces[old["id"]]:
                    continue
                words = clip_words(con.execute("SELECT * FROM speech WHERE media_id = ? ORDER BY t0", (old["media_id"],)))
                length_of = con.execute("SELECT duration FROM media WHERE id = ?", (old["media_id"],)).fetchone()[0] or old["src_out"]
                span = cutting.span(words, change.get("start"), change.get("end"), length_of)
                if span is None:
                    skip(f"Skipped a change the model asked for: it gave no usable times for {label(change['shot'])}")
                    continue
                if not may_remove and (span[0] > old["src_in"] + 0.05 or span[1] < old["src_out"] - 0.05):
                    held.append(f"shorten {label(change['shot'])}")
                    note(f"Left {label(change['shot'])} as it was, which the model wanted to shorten: your request read as only adding to the film")
                    continue
                first, *rest = pieces[old["id"]]
                now = con.execute("SELECT src_in, src_out FROM edit_items WHERE id = ?", (first,)).fetchone()
                if not rest and abs(now["src_in"] - span[0]) < 0.02 and abs(now["src_out"] - span[1]) < 0.02:
                    continue
                for i in rest:
                    edit.remove(con, i)
                pieces[old["id"]] = [first]
                edit.trim(con, first, *span)
                note(f"{label(change['shot']).capitalize()} now plays {span[0]:.1f}s to {span[1]:.1f}s of its clip (it was {old['src_in']:.1f}s to {old['src_out']:.1f}s){why}")
            elif action == "mute":
                old = shot(change.get("shot"))
                if old is None or old["kind"] != "video":
                    continue
                if not may_remove:
                    held.append(f"silence {label(change['shot'])}")
                    note(f"Left {label(change['shot'])} as it was, which the model wanted to silence: your request read as only adding to the film")
                    continue
                part = _part(old, change)
                if part and part[0] <= old["src_in"] + 0.05 and part[1] >= old["src_out"] - 0.05:
                    part = None
                if part is None:
                    con.executemany("UPDATE edit_items SET sound = 'muted', manual = 1 WHERE id = ?", [(i,) for i in pieces[old["id"]]])
                    note(f"Silenced {label(change['shot'])}{why}")
                else:
                    done = 0.0
                    for item_id in list(pieces[old["id"]]):
                        done += _silence(con, item_id, *part, pieces[old["id"]])
                    if not done:
                        continue
                    note(f"Silenced {done:.1f}s of {label(change['shot'])}{why}")
            elif action == "move":
                old, target = shot(change.get("shot")), shot(change.get("next_to"))
                if old is None or target is None or old["id"] == target["id"]:
                    continue
                first, *rest = pieces[old["id"]]
                if not _place(con, first, change.get("place") or "", beside(target["id"], change.get("place"))):
                    continue
                for i in rest:
                    _place(con, i, "after", first)
                    first = i
                note(f"Moved {label(change['shot']).replace(' (at ', ' (was at ')}{where(change)}{why}")
            else:
                continue
            made += 1
        except (TypeError, ValueError, KeyError) as exc:  # one garbled change must not stop the rest
            skip(f"Skipped a change the model asked for that could not be made ({type(exc).__name__})")
    con.commit()
    if held:
        skipped.insert(0, f"The model also wanted to {', '.join(held)}. Your request read as only adding to the film, so that was not done. "
                          "If you do want it, ask for it: \"take out the first shot\".")
    return made, skipped


def revise(con: sqlite3.Connection, settings: dict, request: str, progress: Callable[[float, str], None] | None = None,
           note: Callable[[str], None] | None = None) -> dict:
    """Ask for the changes and make them. Returns what was done, in a few words, for the app."""
    note = note or (lambda text: None)
    rows = edit.load(con)
    if not rows:
        raise RuntimeError("There is no cut to change yet. Direct the film first.")
    ep = llm.endpoint(settings, "planner")
    cloud = ep.provider in llm.PROVIDERS
    described = understand.for_media(con)
    speech = _speech(con)
    budget = int(settings.get("revise_chars") or (CLOUD_CHARS if cloud else LOCAL_CHARS))
    # Little enough footage is given second by second, so any shot can be cut to the instant.
    media = cutting.footage(con)
    detail = None
    if sum(m["duration"] or 0.0 for m in media) <= cutting.MOST_FOOTAGE:
        detail = cutting.log(con, media, speech)
        budget = max(budget, DETAIL_CHARS)
        if sum(len(t) for t in detail.values()) > 0.9 * budget:
            detail = None
    system = SYSTEM.format(brief=_brief(settings, con))
    allowed = may_take_out(request)

    def ask(rows: list, hint: str, already: list[str]) -> dict:
        facts = heard_asked(con, settings, request, rows, speech)
        if facts:
            facts = "\n\nLOOKED UP FOR YOU, in the cut as it is now (every place, so deal with each one that they do not want):\n" + facts
        cut = cut_text(con, settings, rows, described, speech, room=240 if cloud else 110)
        lib, shown, total = library(con, rows, described, speech, request, budget, detail)
        if not already:
            note(f"Shown to {ep.model}: the cut ({len(rows)} shots) and " + (f"all {total} files in the library" if shown == total else
                 f"the {shown} of {total} files in the library that best match what you asked for"))
        asked = request.strip() + (f"\n({hint})" if hint else "")
        review = REVIEW.format(done="\n".join(f"- {d}" for d in already)) if already else ""
        text = f"WHAT THEY ASK FOR:\n{asked}{review}{facts}\n\nTHE CUT:\n{cut}\n\nTHE LIBRARY:\n{lib}\n\nWHAT THEY ASK FOR, again:\n{asked}{facts}"
        kw = dict(schema=SCHEMA, max_tokens=2500, num_ctx=min(65536, len(text) // (2 if detail else 3) + 6144),
                  think=settings.get("planner_think"))
        try:
            return llm.chat(ep, system, text, **kw)
        except llm.LLMError:
            return llm.chat(ep, system, text, **kw)  # local models now and then return broken JSON; a second go nearly always works

    if progress:
        progress(0.1, f"Asking {ep.model} for the changes")
    hint, times = times_asked(request, rows, _starts(settings, rows))
    reply = ask(rows, hint, [])
    if progress:
        progress(0.5, "Making the changes")
    changed: list[str] = []

    def tell(text: str) -> None:
        changed.append(text)
        note(text)

    made, skipped = apply(con, settings, reply, rows, tell, may_remove=allowed, at=times[0] if len(times) == 1 else None, request=request)
    rows = edit.load(con)
    if made and allowed and rows:
        # The first pass deals with what it notices. Seeing the result, the model finds what it missed.
        if progress:
            progress(0.55, "Looking the new cut over")
        try:
            more = ask(rows, "", changed)
        except llm.LLMError as exc:
            note(f"The new cut could not be looked over ({exc})")
        else:
            added = any(c.get("action") in ("add", "replace") for c in reply.get("changes") or [])
            again = [c for c in more.get("changes") or [] if isinstance(c, dict) and not (added and c.get("action") in ("add", "replace"))]
            extra, not_made = apply(con, settings, {"changes": again}, rows, note, may_remove=allowed, request=request)
            made += extra
            skipped += not_made
    unmet = [u.strip() for u in reply.get("unmet") or [] if u and u.strip()]
    for u in unmet:
        note(f"Not done: {u}")
    # The model's own account is shown only when its changes were made: it may describe one that could not be.
    summary = (reply.get("summary") or "").strip() if made else ""
    if not made and not unmet:
        note("No changes were made" if reply.get("changes") else "The model suggested no changes")
    return {"made": made, "unmet": unmet, "skipped": skipped, "summary": summary, "model": ep.model}
