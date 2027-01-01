"""The director: a language model reads what happened in each event (what the vision
model saw, who was there, what was said and by whom) and decides what the film
should be about.

It works in two passes so that a model with a modest context window can do it.
First each event is read on its own: it gets a title, a one-line summary, an
importance, and a rating for every candidate moment. Then everything filmed is laid
out as one line per event, and each event is given its share of the film.

The model only ever chooses between moments the signal analysis proposed, so
speech is still cut on sentence boundaries and video on steady stretches."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import edit, llm, understand
from .script import spell

CATEGORIES = ["birthday", "celebration_or_festival", "trip_or_holiday", "school_or_performance", "milestone_or_first",
              "day_out", "everyday_life", "other"]
EVENT_SCHEMA = llm.obj(
    title={"type": "string"},
    summary={"type": "string"},
    category={"type": "string", "enum": CATEGORIES},
    importance={"type": "integer", "minimum": 1, "maximum": 5},
    why={"type": "string"},
    ratings={"type": "array", "items": llm.obj(id={"type": "string"}, rating={"type": "integer", "minimum": 1, "maximum": 5})},
)
FILM_SCHEMA = llm.obj(
    story={"type": "string"},
    headline={"type": "array", "items": {"type": "integer"}},
    reasons={"type": "array", "items": llm.obj(id={"type": "integer"}, why={"type": "string"})},
    leave_out={"type": "array", "items": {"type": "integer"}},
)
# An event's share of the film by the place the director gave it.
HEADLINE, LEFT_OUT = 10.0, 0.0
RULES_VERSION = "5"  # bump when the instructions below change, so stored answers are not reused

EVENT_SYSTEM = """You are helping someone choose what goes into a film made from their own footage. It can be any kind of film: a family's highlights, a trip, a wedding, a day out, or a short film with a made-up story.
{brief}
You are given ONE event: a continuous stretch of recording on one day. Each video and photo has a description written by a vision model, the words that were said (with the speaker where known; a speaker marked 'behind the camera' is the person filming, heard but never in the picture, so never one of the people described as seen), the sounds heard other than speech (laughter, shrieks, cheering), and candidate moments with ids like m3. A candidate marked 'moment' was looked at frame by frame and is cut around something happening: the action, then the reaction to it.

Reply with:
- title: at most 6 words and specific to what happened ("Sixth birthday party at home", "Learning to ride without stabilisers"), never generic ("Family time"). Say "first" only if the words spoken or the descriptions say it was a first time.
- summary: one sentence saying what happened. Describe only what the descriptions and speech support; do not embroider.
- category: the best fit. Use school_or_performance only for school, nursery, a class, a show or a recital.
- importance: how much this event belongs in the film. When the notes above say what the film is about, judge by that first: footage the film is about is a 4 or a 5. Otherwise use this scale, and be strict: among many events only a handful are a 5, and most are a 2 or a 3.
  5 = a defining occasion: a birthday party, Christmas Day, a wedding or graduation, a big trip away, a show or ceremony one of them took part in.
  4 = a memorable day out or a special visit, or a real achievement that is clearly shown or spoken about.
  3 = an ordinary day with real character: something funny, sweet or new.
  2 = routine: a pleasant but unremarkable outing, meal or bit of play.
  1 = nothing worth showing: errands, objects, screens, accidental or empty recordings.
- why: one short sentence, at most 15 words, on why it gets that importance.
- ratings: rate EVERY candidate moment from 1 to 5. Favour moments where something happens: laughter, a reaction, an attempt at something, a funny or touching line, the key instant of the occasion (the first rip of the wrapping paper and the face that follows). Rate speech by what is said, not just that someone speaks. When several moments show the same thing, give only the best a high rating. When the film tells a made-up story, favour the moments that tell it in character, the best take of each, and give a 1 to "Action!", "Cut!", directions to the actors and talk about the filming, unless the notes ask for bloopers."""

FILM_SYSTEM = """You are planning a film about {length} long, made from someone's own footage: {span}.
{brief}
Below is every event filmed, one per line, in date order: id | date | title | category | importance | amount of material | summary.

Reply with:
- story: two or three sentences describing the arc of the film as it should be told. Follow the notes above where they say what it is about. Mention only things that appear in the list or the notes; do not invent scenes.
- headline: the ids of the events that define this film, {n_head} at most. They get the most screen time. Prefer what the notes above say the film is about, then real occasions (birthdays, Christmas, holidays away, performances, ceremonies, achievements), and spread them across the time covered rather than choosing several from close together.
- reasons: for each headline event, its id and why it defines the film, in at most 12 words.
- leave_out: the ids of events that should not appear at all: errands, screens, objects, dull or accidental recordings.
Every other event gets a share that follows its importance. An id must not be in both lists."""


@dataclass
class Dossier:
    event_id: int
    text: str
    moments: dict[str, edit.Candidate] = field(default_factory=dict)
    day: str = ""  # the event's date, for showing progress
    line: str = ""  # material summary for the pass over every event

    def digest(self, salt: str) -> str:
        return hashlib.sha1((salt + self.text).encode()).hexdigest()


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _span(first: str, last: str) -> str:
    """The time the footage covers, in words, so the model knows a day's filming from a year's."""
    a, b = datetime.fromisoformat(first), datetime.fromisoformat(last)
    if a.date() == b.date():
        return f"all filmed on one day, {a:%d %B %Y}"
    return f"filmed over {(b.date() - a.date()).days + 1} days, from {a:%d %B %Y} to {b:%d %B %Y}"


def _brief(settings: dict, con: sqlite3.Connection | None = None) -> str:
    """What the person making the film told us: what it is about, the mood they want, and who matters most."""
    lines = []
    brief = (settings.get("brief") or "").strip()
    if brief:
        lines.append(f"About this film, in the words of the person making it: {brief}")
    mood = (settings.get("mood") or "").strip()
    if mood:
        lines.append(f"The mood they want for the film: {mood}. Let it guide which moments you favour.")
    if con is not None:
        cast: dict[str, list[str]] = {}
        for r in con.execute("SELECT DISTINCT name, tier FROM people WHERE name IS NOT NULL AND tier IS NOT NULL AND NOT hidden ORDER BY name"):
            cast.setdefault(r["tier"], []).append(r["name"])
        labels = {"star": "Stars (the film is about them)", "costar": "Co-stars", "character": "Supporting characters", "extra": "Extras (do not seek out)"}
        parts = [f"{labels[t]}: {', '.join(cast[t])}" for t in labels if t in cast]
        if parts:
            lines.append("The cast, most important first. " + ". ".join(parts) + ". Moments with the stars and co-stars matter more than moments with only others.")
    return "\n".join(lines) + "\n" if lines else ""


def dossiers(con: sqlite3.Connection, root: Path, cands: list[edit.Candidate] | None = None) -> list[Dossier]:
    """Everything the director is shown about each event, as text."""
    cands = cands if cands is not None else edit.candidates(con, root)
    described = understand.for_media(con)
    speech: dict[int, list] = {}
    from .voices import Speakers

    speakers = Speakers(con)
    for s in con.execute("SELECT media_id, t0, t1, text, speaker, voice_id FROM speech ORDER BY media_id, t0"):
        s = dict(s)
        s["speaker"] = speakers.label(s["media_id"], s["voice_id"], s["speaker"])  # 'Ann, behind the camera' when filming
        speech.setdefault(s["media_id"], []).append(s)
    media = {r["id"]: r for r in con.execute("SELECT id, kind, path, captured_at, duration, origin FROM media")}
    people: dict[int, set] = {}
    for r in con.execute("SELECT DISTINCT f.media_id, p.name FROM faces f JOIN people p ON p.id = f.person_id WHERE p.name IS NOT NULL AND NOT p.hidden"):
        people.setdefault(r["media_id"], set()).add(r["name"])

    by_event: dict[int, list[edit.Candidate]] = {}
    for c in cands:
        if c.event_id is not None and not described.get(c.media_id, {}).get("junk"):
            by_event.setdefault(c.event_id, []).append(c)

    from . import sounds as sounds_mod

    heard: dict[int, list] = {}
    for r in con.execute("SELECT media_id, t0, label FROM sounds ORDER BY media_id, t0"):
        if r["label"] != sounds_mod.SUDDEN:
            heard.setdefault(r["media_id"], []).append(r)
    out = []
    for e in con.execute("SELECT * FROM events ORDER BY t0"):
        group = by_event.get(e["id"], [])
        videos = [c for c in group if c.role != "photo"]
        photos = [c for c in group if c.role == "photo"]
        if not videos and len(photos) < 3:
            continue  # a stray photo or two: not worth a question
        keep = sorted(videos, key=lambda c: -c.score)[:26] + sorted(photos, key=lambda c: -c.score)[:8]
        keep.sort(key=lambda c: (c.when, c.media_id, c.src_in))
        d = Dossier(e["id"], "")
        t0, t1 = datetime.fromisoformat(e["t0"]), datetime.fromisoformat(e["t1"])
        lines = [f"EVENT on {t0:%A %d %B %Y}, {t0:%H:%M} to {t1:%H:%M}: {e['n_videos']} videos ({_clock(e['video_seconds'] or 0)} in total), {e['n_photos']} photos."]
        last = None
        for i, c in enumerate(keep, start=1):
            mid = f"m{i}"
            d.moments[mid] = c
            m, info = media[c.media_id], described.get(c.media_id)
            if c.media_id != last:
                last = c.media_id
                when = datetime.fromisoformat(m["captured_at"])
                who = f" With: {', '.join(sorted(people[c.media_id]))}." if people.get(c.media_id) else ""
                about = f"{info['summary']} (interest {info['interest']}/5)" if info else "not described yet"
                if m["kind"] == "video":
                    lines.append(f"\nVIDEO at {when:%H:%M}, {m['duration']:.0f}s: {about}{who}")
                    if heard.get(c.media_id):
                        lines.append("  sounds: " + ", ".join(f"{_clock(r['t0'])} {r['label']}" for r in heard[c.media_id][:8]))
                else:
                    lines.append(f"\nPHOTO at {when:%H:%M}: {about}{who}")
            if c.moment and not c.moment.startswith("around "):
                said = [s for s in speech.get(c.media_id, []) if s["t1"] > c.src_in and s["t0"] < c.src_out]
                words = " ".join(s["text"].strip() for s in said)[:160]
                lines.append(f"  {mid} moment {_clock(c.src_in)}-{_clock(c.src_out)}: {c.moment[:240]}" + (f' (heard: "{words}")' if words else ""))
            elif c.role == "talk":
                said = [s for s in speech.get(c.media_id, []) if s["t1"] > c.src_in and s["t0"] < c.src_out]
                words = " ".join(f"{s['speaker']}: {s['text']}" if s["speaker"] else s["text"] for s in said)[:220]
                lines.append(f"  {mid} speech {_clock(c.src_in)}-{_clock(c.src_out)}: \"{words}\"")
            elif c.moment:
                lines.append(f"  {mid} shot {_clock(c.src_in)}-{_clock(c.src_out)}, {c.moment}")
            elif c.role == "broll":
                part = next((p for p in (info or {}).get("parts", []) if p["t0"] <= c.src_in < max(p["t1"], p["t0"] + 1)), None)
                doing = f": {part['activity']}" if part and part.get("activity") and len((info or {}).get("parts", [])) > 1 else ""
                lines.append(f"  {mid} steady shot {_clock(c.src_in)}-{_clock(c.src_out)}{doing}")
            else:
                lines.append(f"  {mid} the photo")
        lines.append(f"\nRate every one of these moments: {', '.join(d.moments)}.")
        d.text = "\n".join(lines)
        d.day = f"{t0:%d %b}"
        d.line = f"{e['n_videos']} videos {_clock(e['video_seconds'] or 0)}, {e['n_photos']} photos"
        out.append(d)
    return out


def _ask(ep: llm.Endpoint, system: str, text: str, schema: dict, **kw) -> dict:
    """Ask once, and once more if the reply was unusable: local models occasionally
    return malformed or truncated JSON, and a second attempt nearly always works."""
    try:
        return llm.chat(ep, system, text, schema=schema, **kw)
    except llm.LLMError:
        return llm.chat(ep, system, text, schema=schema, **kw)


def direct(con: sqlite3.Connection, root: Path, settings: dict, progress: Callable[[float, str], None] | None = None,
           note: Callable[[str], None] | None = None, stage: Callable[[str], None] | None = None) -> dict:
    """Run both passes and store the result. Events already read with the same content are not asked about again."""
    ep = llm.endpoint(settings, "planner")
    brief = _brief(settings, con)
    think = settings.get("planner_think")  # None leaves the model's own habit alone
    todo = dossiers(con, root)
    known = {r["event_id"]: r["digest"] for r in con.execute("SELECT event_id, digest FROM events_ai")}
    live = {d.event_id for d in todo}
    con.executemany("DELETE FROM events_ai WHERE event_id = ?", [(e,) for e in known if e not in live])
    salt = RULES_VERSION + ep.model + brief  # anything that would change an answer makes events be read again
    fresh = [d for d in todo if known.get(d.event_id) != d.digest(salt)]
    from .pipeline import level

    if note:
        note(f"{len(todo)} events to weigh; planning with {ep.model}")
        if len(todo) > len(fresh):
            note(f"{len(todo) - len(fresh)} events are unchanged since they were last read, so that reading is kept")
    if level(settings) == "quick":
        # After a quick scan the most promising events are read; the rest still take part, weighed
        # by their own material. After a standard or deep scan, every one is read.
        ranked = sorted(todo, key=lambda d: -sum(sorted((c.score for c in d.moments.values()), reverse=True)[:12]))
        keep = {d.event_id for d in ranked[:int(settings.get("quick_events", 60))]}
        skipped = [d for d in fresh if d.event_id not in keep]
        fresh = [d for d in fresh if d.event_id in keep]
        if skipped and note:
            note(f"After a quick scan only the most promising events are read: {len(skipped)} others are weighed by their pictures and sound alone")
    failed = 0

    def read(d: Dossier):
        try:
            return d, _ask(ep, EVENT_SYSTEM.format(brief=brief), d.text, EVENT_SCHEMA, max_tokens=900, num_ctx=8192, think=think)
        except Exception as exc:  # one bad answer must not stop the rest
            return d, exc

    with ThreadPoolExecutor(max_workers=int(settings.get("describe_parallel", 2))) as pool:
        for i, (d, reply) in enumerate(pool.map(read, fresh), start=1):
            if progress:
                progress(i / max(1, len(fresh)), f"Reading event {i} of {len(fresh)}")
            if isinstance(reply, Exception):
                failed += 1
                if note:
                    note(f"{d.day}: could not be read ({type(reply).__name__}); weighed by its pictures and sound instead")
                continue
            data = {k: reply.get(k) for k in ("title", "summary", "category", "importance", "why")}
            data["importance"] = int(min(5, max(1, data["importance"] or 3)))
            title = (data.get("title") or "").strip()
            # Small models love to call things a "first". Keep the word only when the event's own notes use it.
            if "first" in title.lower() and "first" not in d.text.lower():
                title = " ".join(w for w in title.split() if w.lower() not in ("first", "first-ever")).strip()
                title = title[:1].upper() + title[1:]
            data["title"] = title or "Untitled"
            if note:
                rated = [int(r.get("rating", 0)) for r in reply.get("ratings") or []]
                why = (data.get("why") or data.get("summary") or "").strip()
                note(f"{d.day}: {data['title']}, importance {data['importance']} of 5" + (f". {why}" if why else "")
                     + (f" ({sum(1 for r in rated if r >= 4)} of {len(rated)} moments rated 4 or 5)" if rated else ""))
            con.execute("INSERT OR REPLACE INTO events_ai (event_id, digest, data, weight) VALUES (?, ?, ?, NULL)",
                        (d.event_id, d.digest(salt), json.dumps(data)))
            for c in d.moments.values():
                con.execute("DELETE FROM moments_ai WHERE media_id = ? AND role = ? AND src_in = ?", (c.media_id, c.role, round(c.src_in, 1)))
            for r in reply.get("ratings") or []:
                c = d.moments.get(str(r.get("id", "")).strip())
                if c is not None:
                    con.execute("INSERT OR REPLACE INTO moments_ai (media_id, role, src_in, rating) VALUES (?, ?, ?, ?)",
                                (c.media_id, c.role, round(c.src_in, 1), int(min(5, max(1, r.get("rating", 3))))))
            con.commit()

    # Everything at once: one line per event.
    rows = con.execute("SELECT a.event_id, a.data, e.t0 FROM events_ai a JOIN events e ON e.id = a.event_id ORDER BY e.t0").fetchall()
    material = {d.event_id: d.line for d in todo}
    lines = []
    for r in rows:
        data = json.loads(r["data"])
        lines.append(f"{r['event_id']} | {datetime.fromisoformat(r['t0']):%d %b} | {data['title']} | {data['category']} | importance {data['importance']} | "
                     f"{material.get(r['event_id'], '')} | {data['summary']}")
    story, weights, problem, reasons = "", {}, "", {}
    if lines:
        if progress:
            progress(1.0, "Every event read")
        if stage:
            stage("weigh")
        try:
            n_head = min(len(lines), max(3, min(12, round(len(lines) * 0.06))))
            reply = _ask(ep, FILM_SYSTEM.format(brief=brief, length=spell(float(settings["target_minutes"])), span=_span(rows[0]["t0"], rows[-1]["t0"]), n_head=n_head),
                         "\n".join(lines), FILM_SCHEMA, max_tokens=900 + 4 * len(lines), num_ctx=min(65536, 6144 + 90 * len(lines)), think=think)
            story = reply.get("story") or ""
            reasons = {int(x.get("id", -1)): (x.get("why") or "").strip() for x in reply.get("reasons") or [] if str(x.get("id", "")).lstrip("-").isdigit()}
            importance_of = {r["event_id"]: json.loads(r["data"])["importance"] for r in rows}
            for event_id in reply.get("leave_out") or []:
                if importance_of.get(event_id, 5) <= 2:  # never drop an event that was judged to matter
                    weights[int(event_id)] = LEFT_OUT
            # Small models do not keep to a limit, so it is enforced here: the first few it names,
            # and only events that were themselves judged at least ordinary-with-character.
            headline = [e for e in dict.fromkeys(reply.get("headline") or []) if importance_of.get(e, 0) >= 3]
            for event_id in headline[:n_head]:
                weights[int(event_id)] = HEADLINE
        except Exception as exc:
            failed += 1
            problem = f"The events could not be weighed up ({type(exc).__name__}: {exc}); each event's own importance was used instead."
    for r in rows:
        importance = json.loads(r["data"])["importance"]
        # Below the headline events, each event's own importance sets its share: a defining
        # occasion gets a sequence, a memorable day a few shots, an ordinary one a glimpse.
        by_importance = {5: 6.0, 4: 4.0, 3: 1.5, 2: 0.5, 1: 0.0}[importance]
        con.execute("UPDATE events_ai SET weight = ? WHERE event_id = ?", (weights.get(r["event_id"], by_importance), r["event_id"]))
    con.commit()
    final = {r["event_id"]: r["weight"] for r in con.execute("SELECT event_id, weight FROM events_ai")}
    titles = {r["event_id"]: json.loads(r["data"])["title"] for r in rows}
    days = {r["event_id"]: f"{datetime.fromisoformat(r['t0']):%d %b}" for r in rows}
    headline = [titles[e] for e in titles if final.get(e) == HEADLINE]
    left_out = [e for e in titles if final.get(e) == LEFT_OUT]
    dropped = len(left_out)
    if note:
        if story:
            note(f"The story: {story}")
        for e in titles:
            if final.get(e) == HEADLINE:
                note(f"Headline: {days[e]} {titles[e]}" + (f". {reasons[e]}" if reasons.get(e) else ""))
        if left_out:
            named = ", ".join(f"{days[e]} {titles[e]}" for e in left_out[:12])
            note(f"Left out {dropped} of {len(rows)} events as routine or empty: {named}" + (f", and {dropped - 12} more" if dropped > 12 else ""))
        else:
            note(f"None of the {len(rows)} events left out")
        shares = {}
        for e in titles:
            w = final.get(e)
            if w not in (HEADLINE, LEFT_OUT, None):
                shares[w] = shares.get(w, 0) + 1
        if shares:
            note("The rest get screen time by importance: " + ", ".join(
                f"{n} {'a sequence' if w >= 6 else 'a few shots' if w >= 4 else 'a glimpse' if w >= 1 else 'a moment at most'}"
                for w, n in sorted(shares.items(), reverse=True)))
    if progress:
        progress(1.0, "Done")
    return {"events": len(rows), "read": len(fresh) - failed, "failed": failed, "story": story, "model": ep.model, "problem": problem,
            "headline": headline, "left_out": dropped}


def screen_time(con: sqlite3.Connection) -> list[tuple[str, float]]:
    """The events with the most of the film, as (date and title, seconds), most first."""
    titles = {r["event_id"]: json.loads(r["data"]).get("title") or "Untitled" for r in con.execute("SELECT event_id, data FROM events_ai")}
    starts = {r["id"]: r["t0"] for r in con.execute("SELECT id, t0 FROM events")}
    out = []
    for r in con.execute("SELECT event_id, SUM(src_out - src_in) AS secs FROM edit_items WHERE event_id IS NOT NULL GROUP BY event_id ORDER BY secs DESC"):
        day = f"{datetime.fromisoformat(starts[r['event_id']]):%d %b} " if r["event_id"] in starts else ""
        out.append((f"{day}{titles.get(r['event_id'], 'an unread event')}", r["secs"]))
    return out


def guidance(con: sqlite3.Connection) -> dict | None:
    """What the planner should take from the models, or None if they have not been run."""
    described = understand.for_media(con)
    ratings = {(r["media_id"], r["role"], r["src_in"]): r["rating"] for r in con.execute("SELECT * FROM moments_ai")}
    weights = {r["event_id"]: r["weight"] for r in con.execute("SELECT event_id, weight FROM events_ai WHERE weight IS NOT NULL")}
    if not described and not ratings:
        return None
    return {"described": described, "ratings": ratings, "weights": weights}


def apply(cands: list[edit.Candidate], g: dict) -> list[edit.Candidate]:
    """Rescore candidates: the director's rating counts for most, then the vision model's
    interest in the clip, with the measured quality as the tie-breaker. Anything that is
    not their own footage (a meme, a forward, a screenshot) is dropped, unless
    you pinned it yourself."""
    out = []
    for c in cands:
        info = g["described"].get(c.media_id)
        if not c.locked:
            if info and info["junk"]:
                continue
            rating = g["ratings"].get((c.media_id, c.role, round(c.src_in, 1)))
            if rating:
                c.score = 0.35 * c.score + 0.65 * rating / 5
            elif info:
                c.score = 0.6 * c.score + 0.4 * info["interest"] / 5
        out.append(c)
    return out
