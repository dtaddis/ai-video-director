"""Photo highlights: the best few photos from each day, week, month or year.

Useful for a printed calendar (say, five per month) or an album. The ranking uses
what analysis measured (sharpness, exposure, size, who is in the picture) and, once
the vision model has looked at the photos, how interesting it found each one. It
leaves out screenshots, documents and forwarded pictures. Treat the result as a
strong shortlist: the final say on expressions and composition is yours."""
from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import db, people, understand

PERIODS = ("day", "week", "month", "year")
NOT_PHOTOS = {"screenshot", "document", "forwarded_or_meme", "screen_recording"}
# Photos taken close together are one moment (a burst, a pose taken five times): the choice
# shows the best of each and keeps the rest one click away, and only one of each is picked.
MOMENT_GAP = 120     # seconds between photos that still belong to the same moment
MOMENT_SPAN = 600    # but a moment is never longer than this, so a busy afternoon is not one moment
# When moments are ranked, one too like those already ahead of it (the same people, the same
# kind of scene, the same day) gives way, so the best few are varied rather than ten of one party.
LIKENESS = 0.35
STOP = set("""the and with her his their they them its into onto from that this there while near next some
other photo picture image shows showing taken holding wearing stands standing sits sitting looks looking front
behind side small large young little each both one two three four group""".split())


def words(text: str) -> set[str]:
    """The telling words of a description, for comparing two moments."""
    return {w for w in "".join(ch if ch.isalnum() else " " for ch in text.lower()).split() if len(w) > 2 and w not in STOP}


def likeness(a: dict, b: dict) -> float:
    """How alike two moments are, 0 to 1: what the vision model said of them and who is in them,
    and a little for being on the same day."""
    union = a["marks"] | b["marks"]
    shared = len(a["marks"] & b["marks"]) / len(union) if union else 0.0
    return 0.75 * shared + 0.25 * (a["day"] == b["day"])


def varied(moments: list[dict], wanted: int) -> list[dict]:
    """The moments best first, where each next one is the best remaining after it loses ground for
    looking like those already ahead of it. Only the top of the list needs the care: past `wanted`
    times three, the rest follow in plain score order."""
    pool = sorted(moments, key=lambda m: -m["score"])
    head, tail = pool[:max(30, 3 * wanted)], pool[max(30, 3 * wanted):]
    out: list[dict] = []
    closest = [0.0] * len(head)
    while head:
        k = max(range(len(head)), key=lambda i: head[i]["score"] - LIKENESS * closest[i])
        best = head.pop(k)
        closest.pop(k)
        out.append(best)
        closest = [max(c, likeness(m, best)) for c, m in zip(closest, head)]
    return out + tail


def moments(times: list[datetime]) -> list[int]:
    """For photos in time order, the moment each belongs to (0, 1, 2, ...)."""
    out, start, last, n = [], None, None, -1
    for t in times:
        if last is None or (t - last).total_seconds() > MOMENT_GAP or (t - start).total_seconds() > MOMENT_SPAN:
            n += 1
            start = t
        out.append(n)
        last = t
    return out


def period_of(captured_at: str, period: str) -> tuple[str, str]:
    """(sortable key, label to show) for the period a photo falls in."""
    when = datetime.fromisoformat(captured_at)
    if period == "day":
        return when.strftime("%Y-%m-%d"), when.strftime("%a %d %b %Y")
    if period == "week":
        monday = when - timedelta(days=when.weekday())
        return monday.strftime("%Y-%m-%d"), f"Week of {monday:%d %b %Y}"
    if period == "year":
        return when.strftime("%Y"), when.strftime("%Y")
    return when.strftime("%Y-%m"), when.strftime("%B %Y")


def suggest(con: sqlite3.Connection, count: int = 5, period: str = "month", shown: int | None = None,
            skip: set[str] | frozenset[str] = frozenset()) -> list[dict]:
    """For each period, the photos that could be chosen, in time order and grouped into moments:
    the best of each moment leads it, and the automatic picks (the best `count`, one per moment
    and spread over the days) are marked. Your own say on a photo (media.calendar: 1 on, -1 off,
    0 none) is laid over the picks, so `on` is what goes out. With `shown`, only that many moments
    of each period are offered (the best ones), and always any moment with a photo that is on.
    A period named in `skip` (as 'month:2025-12') is left out: nothing in it is on."""
    period = period if period in PERIODS else "month"
    rows = con.execute(
        f"""SELECT m.id, m.captured_at, m.width, m.height, m.origin, m.choice, m.calendar, v.sharpness, v.brightness,
                   (SELECT path FROM thumbs t WHERE t.media_id = m.id LIMIT 1) AS thumb
            FROM media m JOIN visual v ON v.media_id = m.id
            WHERE m.kind = 'photo' AND {db.ACTIVE} AND (m.choice IS NULL OR m.choice != 'exclude')
            ORDER BY m.captured_at"""
    ).fetchall()
    if not rows:
        return []
    faces: dict[int, list[tuple[float, float]]] = {}
    who_in: dict[int, set[str]] = {}  # the people in each photo, as marks for comparing moments
    for f in con.execute(
        "SELECT f.media_id, f.h, f.person_id, f.embedding IS NOT NULL AS known, p.tier, p.name, p.hidden FROM faces f "
        "LEFT JOIN people p ON p.id = f.person_id JOIN media m ON m.id = f.media_id WHERE m.kind = 'photo'"
    ):
        faces.setdefault(f["media_id"], []).append((f["h"] or 0.0, people.weight(f["tier"], f["name"], f["hidden"], bool(f["known"]))))
        if f["person_id"] is not None:
            who_in[f["media_id"]] = who_in.get(f["media_id"], set()) | {f"#{f['person_id']}"}
    described = understand.for_media(con)

    # Sharpness varies wildly with subject matter, so use its rank rather than its value.
    sharp = np.array([r["sharpness"] or 0 for r in rows])
    rank = np.argsort(np.argsort(sharp)) / max(1, len(rows) - 1)

    groups: dict[str, dict] = {}
    for r, sharp_rank in zip(rows, rank):
        info = described.get(r["id"])
        if info and info["kind"] in NOT_PHOTOS and r["calendar"] != 1 and r["choice"] != "pin":
            continue
        seen = faces.get(r["id"], [])
        who = max((w for _, w in seen), default=0.0)
        score = 0.3 * float(sharp_rank) + 0.35 * who
        score += 0.35 * (info["interest"] / 5 if info else 0.6)
        # Warmth or a laugh, as the vision model saw it, lifts a photo; an older description without them counts as neutral.
        heart = max(info.get("feeling") or 0, info.get("humour") or 0) if info else 0
        score += 0.1 * (heart - 3) if heart else 0.0
        if seen and 0.08 <= max(h for h, _ in seen) <= 0.6:
            score += 0.1  # someone is a comfortable size in the frame
        megapixels = (r["width"] or 0) * (r["height"] or 0) / 1e6
        score += 0.15 if megapixels >= 8 else (-0.3 if megapixels < 2 else 0.0)  # it has to survive printing
        if not 45 <= (r["brightness"] or 128) <= 215:
            score -= 0.3
        if r["origin"] == "whatsapp":
            score -= 0.1
        if r["choice"] == "pin":
            score += 1.0
        key, label = period_of(r["captured_at"], period)
        groups.setdefault(key, {"key": key, "label": label, "all": []})["all"].append((score, r))

    out = []
    per_day = {"day": count, "week": 2, "month": 2, "year": 1}[period]
    for key in sorted(groups):
        g = groups[key]
        g["all"].sort(key=lambda sr: sr[1]["captured_at"])
        moment_of = dict(zip((r["id"] for _, r in g["all"]), moments([datetime.fromisoformat(r["captured_at"]) for _, r in g["all"]])))
        ranked = sorted(g["all"], key=lambda sr: -sr[0])
        lead: dict[int, int] = {}  # moment -> its best photo
        for score, r in ranked:
            lead.setdefault(moment_of[r["id"]], r["id"])
        info_of = {r["id"]: (score, r) for score, r in g["all"]}
        marks: dict[int, set[str]] = {}  # moment -> what was said of it and who is in it
        for pid, m in moment_of.items():
            said = described.get(pid) or {}
            marks.setdefault(m, set()).update(words(f"{said.get('summary') or ''} {said.get('occasion') or ''}"), who_in.get(pid, ()))
        order = varied([{"moment": m, "lead": pid, "score": info_of[pid][0], "day": info_of[pid][1]["captured_at"][:10], "marks": marks[m]}
                        for m, pid in lead.items()], max(count, shown or 0))
        picks, days, taken = [], {}, set()
        for mo in order:  # the best moments, varied, one photo of each, and not too many of one day
            if len(picks) >= count:
                break
            r = info_of[mo["lead"]][1]
            day = r["captured_at"][:10]
            if days.get(day, 0) >= per_day:
                continue
            picks.append(r["id"])
            days[day] = days.get(day, 0) + 1
            taken.add(mo["moment"])
        for mo in order:  # a period short on days still gets one of each moment before any repeats
            if len(picks) >= count:
                break
            if mo["moment"] not in taken:
                picks.append(mo["lead"])
                taken.add(mo["moment"])
        for score, r in ranked:  # and a period short on moments still gets its full count
            if len(picks) >= count:
                break
            if r["id"] not in picks:
                picks.append(r["id"])
        size = {}
        for m in moment_of.values():
            size[m] = size.get(m, 0) + 1
        skipped = f"{period}:{key}" in skip
        items = []
        for score, r in g["all"]:
            mine = r["calendar"] or 0
            pick = r["id"] in picks
            items.append({"id": r["id"], "t": r["captured_at"], "thumb": r["thumb"], "score": round(score, 2),
                          "pick": pick, "mine": mine, "on": not skipped and (mine == 1 or (pick and mine != -1)), "moment": moment_of[r["id"]],
                          "lead": lead[moment_of[r["id"]]] == r["id"], "similar": size[moment_of[r["id"]]] - 1})
        keep = {i["moment"] for i in items if i["on"]}  # a moment with something going out is always offered
        for mo in order:  # then the best moments left, varied
            if shown is not None and len(keep) >= shown:
                break
            keep.add(mo["moment"])
        out.append({"key": key, "label": g["label"], "skipped": skipped, "photos": len(items), "moments": len(lead), "shown": len(keep),
                    "items": [i for i in items if i["moment"] in keep],
                    "watched": sum(1 for _, r in g["all"] if r["id"] in described)})
    return out


def selected(periods: list[dict]) -> dict[str, list[int]]:
    """What goes out for each period: the automatic picks you left on, and the photos you turned on."""
    return {p["key"]: [i["id"] for i in p["items"] if i["on"]] for p in periods}


def export(con: sqlite3.Connection, dest: Path, count: int, period: str, skip: set[str] | frozenset[str] = frozenset()) -> dict:
    """Copy the highlights into one folder per period. Originals are never moved or changed."""
    periods = [p for p in suggest(con, count, period, skip=skip) if not p["skipped"]]
    labels = {p["key"]: p["label"] for p in periods}
    copied = total = 0
    for key, ids in selected(periods).items():
        folder = dest / (f"{key} {labels[key]}" if labels[key] != key else key).replace(":", "-")
        for media_id in ids:
            row = con.execute("SELECT path FROM media WHERE id = ?", (media_id,)).fetchone()
            src = Path(row["path"])
            total += 1
            if src.is_file():
                folder.mkdir(parents=True, exist_ok=True)
                if not (folder / src.name).exists():
                    shutil.copy2(src, folder / src.name)
                    copied += 1
    return {"folder": str(dest), "chosen": total, "copied": copied, "periods": len(periods)}
