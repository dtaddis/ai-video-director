"""Changes to the cut, asked for in words.

Once a film has been directed and is nearly right, re-directing it would plan it afresh and
lose what was good. Instead the planning model is shown the cut as it stands, shot by shot
with where each falls in the film, and the footage it could draw on, and is asked for the
few changes you want: a shot brought back, something shown at a particular moment, a shot
taken out or moved. Only those are made; every other shot stays exactly where it is.

The model sees text only (descriptions written on this computer, what was said, dates and
names), as when directing. A long library is narrowed to the files that best match what you
asked for, so a model with a modest context window can still do it."""
from __future__ import annotations

import math
import re
import sqlite3
from datetime import datetime
from typing import Callable

from . import db, edit, llm, understand
from .director import _brief
from .voices import Speakers

SCHEMA = llm.obj(
    changes={"type": "array", "items": llm.obj(
        action={"type": "string", "enum": ["add", "remove", "replace", "move"]},
        shot={"type": "string"},  # s14: the shot taken out, replaced or moved; "" when adding
        clip={"type": "string"},  # v123 or p45: the file to show; "" when removing or moving
        start={"type": "number"},  # seconds into the clip
        end={"type": "number"},
        place={"type": "string", "enum": ["before", "after", ""]},
        next_to={"type": "string"},  # the shot it goes before or after
        why={"type": "string"},
    )},
    unmet={"type": "array", "items": {"type": "string"}},
    summary={"type": "string"},
)

SYSTEM = """You are the editor of a family's film. They have watched the current cut and like it; now they ask for a few specific changes.
{brief}
Make the changes they ask for and nothing else. Every shot you are not asked to change stays exactly as it is, so never tidy up, shorten or reorder anything on your own.

You are given:
- THE CUT: every shot in order. Each line: shot id | where it starts in the film (minutes:seconds) | how long | date filmed | the file and the part used | what is seen | what is said. A shot marked 'locked' was adjusted by hand: change it only when asked by name or by time.
- THE LIBRARY: the footage it can draw on. When it is long, the files whose descriptions best match their words come first. A video (id like v12) lists what is seen in each stretch, with times in seconds into the clip, and the words said with their times. A photo has an id like p40. A file already in the film says which shot uses it; one marked 'taken out earlier' was in the film once and removed.

Each change is one of:
- add: show part of a library file. clip = its id; start and end = seconds into the clip (for a photo, 0 and 0). place = "before" or "after" and next_to = the shot it goes next to.
- replace: show a library file in place of a shot. shot = the shot it replaces; clip, start and end as for add.
- remove: take a shot out. shot = its id.
Replace or remove a shot only when they ask for something to go. To bring something back or show something, add it.
- move: put a shot somewhere else. shot = its id; place and next_to = where it goes.
Leave every field that does not apply as "" or 0.

Choosing the part of a clip: a picture with no one talking needs 3 to 6 seconds around the moment that matters; when someone speaks, include their whole sentence, from just before the first word to just after the last. Use the times the library gives.
When they name a time in the film ("at 2:30", "near the end"), place the change next to the shot playing then. When they describe something to bring back, find it by what is seen, what is said, who is in it and the date, and prefer a file that is not already in the film.
If something they ask for is not in the library, make no change for it and say so in unmet, in a short sentence.
why: one short sentence for each change. summary: one or two sentences on what you changed."""

STOP = set("a an the and or but of to in on at for with from by is are was were be been it its this that these those i we you he she they them "
           "me us my our your his her their there here as so if then than too very just can could would should will shall do does did "
           "please put make get show bring back add remove take out more less some any all film shot shots clip clips bit part one "
           "where when what who which into onto about around near before after again also".split())
CLOUD_CHARS = 300_000  # of library: Claude or OpenAI read a whole year's at once
LOCAL_CHARS = 30_000  # of library: a model on this computer reads the files that best match what was asked (the cut is always shown whole)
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


# Words that ask for something to go. Without one, the model may add and move shots but never
# take one out: "bring back the candles" must not cost the film another shot.
TAKE_OUT = re.compile(r"\b(remov\w*|take\w* (\w+ ){0,3}out|(?<!the )(?<!this )(?<!my )(?<!our )cut|drop\w*|lose|replac\w*|instead|swap\w*|"
                      r"switch\w*|delet\w*|rid of|without|rather than|fewer|less|shorter|skip\w*|no more|don'?t need|do not need|too many|"
                      r"too long|change)\b", re.I)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 1 and w not in STOP}


def _speech(con: sqlite3.Connection) -> dict[int, list[dict]]:
    speakers = Speakers(con)
    out: dict[int, list[dict]] = {}
    for s in con.execute("SELECT media_id, t0, t1, text, speaker, voice_id, no_speech_prob, avg_logprob FROM speech ORDER BY media_id, t0"):
        if (s["no_speech_prob"] or 0) > 0.6 or (s["avg_logprob"] or 0) < -1.0:
            continue  # a hum or a mumble the transcriber guessed at
        out.setdefault(s["media_id"], []).append({"t0": s["t0"], "t1": s["t1"], "text": (s["text"] or "").strip(),
                                                  "speaker": speakers.label(s["media_id"], s["voice_id"], s["speaker"])})
    return out


def _people(con: sqlite3.Connection) -> dict[int, list[str]]:
    out: dict[int, set] = {}
    for r in con.execute("SELECT DISTINCT f.media_id, p.name FROM faces f JOIN people p ON p.id = f.person_id "
                         "WHERE p.name IS NOT NULL AND NOT p.hidden"):
        out.setdefault(r["media_id"], set()).add(r["name"])
    return {k: sorted(v) for k, v in out.items()}


def cut_text(con: sqlite3.Connection, settings: dict, rows: list, described: dict, speech: dict, room: int = 160) -> str:
    """The film as it stands, one line per shot, s1 first."""
    at = float(settings["start_card_seconds"]) if rows and settings.get("start_card") else 0.0
    lines = []
    for k, r in enumerate(rows, start=1):
        a, b = r["src_in"], r["src_out"]
        when = datetime.fromisoformat(r["captured_at"])
        info = described.get(r["media_id"])
        part = max(info["parts"], key=lambda q: min(b, q["t1"] or b) - max(a, q["t0"] or 0), default=None) if info else None
        shows = ((part or {}).get("summary") or (info or {}).get("summary") or "").strip()[:room]
        said = " ".join(s["text"] for s in speech.get(r["media_id"], []) if s["t1"] > a + 0.1 and s["t0"] < b - 0.1)[:room]
        if r["kind"] == "photo":
            used = f"photo p{r['media_id']}"
        else:
            used = f"video v{r['media_id']} {a:.1f}s-{b:.1f}s"
        marks = [m for m in ("opening shot" if r["anchor"] == "start" else "", "closing shot" if r["anchor"] == "end" else "",
                             "locked" if r["manual"] else "") if m]
        lines.append(f"s{k} | {_clock(at)} | {b - a:.0f}s | {when:%a %d %b %Y %H:%M} | {used}" + (f" | {', '.join(marks)}" if marks else "")
                     + (f" | seen: {shows}" if shows else "") + (f' | said: "{said}"' if said else ""))
        at += b - a
    if settings.get("end_card"):
        lines.append(f"(the closing card follows at {_clock(at)})")
    return "\n".join(lines)


def library(con: sqlite3.Connection, rows: list, described: dict, speech: dict, request: str, budget: int) -> tuple[str, int, int]:
    """The footage the model may draw on, as text within `budget` characters: the files that best
    match what was asked for first, then the most interesting, shown in date order.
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
        if info:
            if m["kind"] == "video" and len(info["parts"]) > 1:
                for q in info["parts"][:10]:
                    lines.append(f"  {q['t0']:.0f}s-{q['t1']:.0f}s seen: {(q.get('summary') or '').strip()[:220]}")
            else:
                lines.append(f"  seen: {info['summary'][:300]}")
            if info.get("occasion"):
                lines[0] += f" | {info['occasion']}"
        said = speech.get(m["id"], [])
        if said:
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
    if b - a < 1.0:
        return None
    return a, min(b, a + MAX_SHOT)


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
          may_remove: bool = True, at: tuple[float, int] | None = None) -> int:
    """Make the changes the model asked for, in its order. Shots are named by where they were in
    the cut it was shown, so a shot taken out earlier in the list can no longer be moved. Every
    shot added or moved is locked, so directing the film again later keeps your changes.
    Unless `may_remove`, nothing is taken out: a replacement goes in beside the shot instead.
    With `at` (seconds into the film, and the shot playing then) a single new shot goes there,
    wherever the model put it. Returns how many changes were made."""
    starts = _starts(settings, rows)
    gone: set[int] = set()
    made = 0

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
            note(f"Kept {label(c['next_to'])}, which the model wanted to replace: you did not ask for anything to be taken out"
                 if number(c["next_to"]) else "The model wanted to replace a shot; you did not ask for anything to be taken out, so none was")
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
                    note(f"Skipped a change the model asked for: it named {'a shot' if m else 'a file'} that is not there")
                    continue
                span = _span(con, settings, m["id"], change.get("start"), change.get("end"))
                new_id = edit.add_media(con, settings, m["id"], span)
                if new_id is None:
                    continue
                item = con.execute("SELECT src_in, src_out FROM edit_items WHERE id = ?", (new_id,)).fetchone()
                what = (f"the photo from {datetime.fromisoformat(m['captured_at']):%d %b}" if m["kind"] == "photo" else
                        f"{item['src_out'] - item['src_in']:.0f}s of the video from {datetime.fromisoformat(m['captured_at']):%d %b %H:%M}")
                if old is not None:
                    _place(con, new_id, "before", old["id"])
                    edit.remove(con, old["id"])
                    gone.add(old["id"])
                    note(f"{label(change['shot']).capitalize()} replaced with {what}{why}")
                else:
                    target = shot(change.get("next_to"))
                    placed = _place(con, new_id, change.get("place") or "", target["id"] if target else None)
                    note(f"Added {what}" + (where(change) if placed else ", in date order") + why)
            elif action == "remove":
                old = shot(change.get("shot"))
                if old is None:
                    continue
                if not may_remove:
                    note(f"Kept {label(change['shot'])}, which the model wanted to take out: you did not ask for anything to be taken out")
                    continue
                edit.remove(con, old["id"])
                gone.add(old["id"])
                note(f"Took out {label(change['shot'])}{why}")
            elif action == "move":
                old, target = shot(change.get("shot")), shot(change.get("next_to"))
                if old is None or target is None or old["id"] == target["id"]:
                    continue
                if not _place(con, old["id"], change.get("place") or "", target["id"]):
                    continue
                note(f"Moved {label(change['shot']).replace(' (at ', ' (was at ')}{where(change)}{why}")
            else:
                continue
            made += 1
        except (TypeError, ValueError, KeyError) as exc:  # one garbled change must not stop the rest
            note(f"Skipped a change the model asked for that could not be made ({type(exc).__name__})")
    con.commit()
    return made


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
    cut = cut_text(con, settings, rows, described, speech, room=240 if cloud else 110)
    budget = int(settings.get("revise_chars") or (CLOUD_CHARS if cloud else LOCAL_CHARS))
    lib, shown, total = library(con, rows, described, speech, request, budget)
    note(f"Shown to {ep.model}: the cut ({len(rows)} shots) and " + (f"all {total} files in the library" if shown == total else
         f"the {shown} of {total} files in the library that best match what you asked for"))
    if progress:
        progress(0.1, f"Asking {ep.model} for the changes")
    hint, times = times_asked(request, rows, _starts(settings, rows))
    asked = request.strip() + (f"\n({hint})" if hint else "")
    text = f"WHAT THEY ASK FOR:\n{asked}\n\nTHE CUT:\n{cut}\n\nTHE LIBRARY:\n{lib}\n\nWHAT THEY ASK FOR, again:\n{asked}"
    kw = dict(schema=SCHEMA, max_tokens=2500, num_ctx=min(65536, len(text) // 3 + 6144), think=settings.get("planner_think"))
    system = SYSTEM.format(brief=_brief(settings, con))
    try:
        reply = llm.chat(ep, system, text, **kw)
    except llm.LLMError:
        reply = llm.chat(ep, system, text, **kw)  # local models now and then return broken JSON; a second go nearly always works
    if progress:
        progress(0.9, "Making the changes")
    made = apply(con, settings, reply, rows, note, may_remove=bool(TAKE_OUT.search(request)),
                 at=times[0] if len(times) == 1 else None)
    unmet = [u.strip() for u in reply.get("unmet") or [] if u and u.strip()]
    for u in unmet:
        note(f"Not done: {u}")
    # The model's own account is shown only when its changes were made: it may describe one that could not be.
    summary = (reply.get("summary") or "").strip() if made else ""
    if not made and not unmet:
        note("No changes were made" if reply.get("changes") else "The model suggested no changes")
    return {"made": made, "unmet": unmet, "summary": summary, "model": ep.model}
