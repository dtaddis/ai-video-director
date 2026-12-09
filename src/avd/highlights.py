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


def suggest(con: sqlite3.Connection, count: int = 5, period: str = "month") -> list[dict]:
    """For each period, every photo that could be chosen, in time order and grouped into moments:
    the best of each moment leads it, the automatic picks (the best `count`, one per moment and
    spread over the days) are marked, and so is anything you chose yourself."""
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
    for f in con.execute(
        "SELECT f.media_id, f.h, f.embedding IS NOT NULL AS known, p.tier, p.name, p.hidden FROM faces f "
        "LEFT JOIN people p ON p.id = f.person_id JOIN media m ON m.id = f.media_id WHERE m.kind = 'photo'"
    ):
        faces.setdefault(f["media_id"], []).append((f["h"] or 0.0, people.weight(f["tier"], f["name"], f["hidden"], bool(f["known"]))))
    described = understand.for_media(con)

    # Sharpness varies wildly with subject matter, so use its rank rather than its value.
    sharp = np.array([r["sharpness"] or 0 for r in rows])
    rank = np.argsort(np.argsort(sharp)) / max(1, len(rows) - 1)

    groups: dict[str, dict] = {}
    for r, sharp_rank in zip(rows, rank):
        info = described.get(r["id"])
        if info and info["kind"] in NOT_PHOTOS and not r["calendar"] and r["choice"] != "pin":
            continue
        seen = faces.get(r["id"], [])
        who = max((w for _, w in seen), default=0.0)
        score = 0.3 * float(sharp_rank) + 0.35 * who
        score += 0.35 * (info["interest"] / 5 if info else 0.6)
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
        picks, days, taken = [], {}, set()
        for score, r in ranked:  # the best, one of each moment, and not too many of one day
            if len(picks) >= count:
                break
            day, m = r["captured_at"][:10], moment_of[r["id"]]
            if days.get(day, 0) >= per_day or m in taken:
                continue
            picks.append(r["id"])
            days[day] = days.get(day, 0) + 1
            taken.add(m)
        for score, r in ranked:  # a period short on days still gets one of each moment before any repeats
            if len(picks) >= count:
                break
            if r["id"] not in picks and moment_of[r["id"]] not in taken:
                picks.append(r["id"])
                taken.add(moment_of[r["id"]])
        for score, r in ranked:  # and a period short on moments still gets its full count
            if len(picks) >= count:
                break
            if r["id"] not in picks:
                picks.append(r["id"])
        size = {}
        for m in moment_of.values():
            size[m] = size.get(m, 0) + 1
        items = [{"id": r["id"], "t": r["captured_at"], "thumb": r["thumb"], "score": round(score, 2),
                  "pick": r["id"] in picks, "chosen": bool(r["calendar"]), "moment": moment_of[r["id"]],
                  "lead": lead[moment_of[r["id"]]] == r["id"], "similar": size[moment_of[r["id"]]] - 1}
                 for score, r in g["all"]]
        out.append({"key": key, "label": g["label"], "photos": len(items), "moments": len(lead), "items": items,
                    "watched": sum(1 for _, r in g["all"] if r["id"] in described)})
    return out


def selected(periods: list[dict]) -> dict[str, list[int]]:
    """What goes out for each period: your own choices if you made any there, otherwise the automatic picks."""
    out = {}
    for p in periods:
        chosen = [i["id"] for i in p["items"] if i["chosen"]]
        out[p["key"]] = chosen or [i["id"] for i in p["items"] if i["pick"]]
    return out


def export(con: sqlite3.Connection, dest: Path, count: int, period: str) -> dict:
    """Copy the highlights into one folder per period. Originals are never moved or changed."""
    periods = suggest(con, count, period)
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
