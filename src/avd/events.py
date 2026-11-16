"""Group media into events: runs of captures with no long gap between them."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

from . import db


def build(con: sqlite3.Connection, gap_hours: float) -> int:
    rows = con.execute(
        f"SELECT id, kind, captured_at, duration, lat, lon FROM media WHERE {db.ACTIVE} "
        "AND captured_at IS NOT NULL ORDER BY captured_at, id"
    ).fetchall()
    gap = timedelta(hours=gap_hours)
    groups: list[list[sqlite3.Row]] = []
    last: datetime | None = None
    for r in rows:
        when = datetime.fromisoformat(r["captured_at"])
        if last is None or when - last > gap:
            groups.append([])
        groups[-1].append(r)
        last = when
    con.execute("DELETE FROM events")
    con.execute("UPDATE media SET event_id = NULL")
    for event_id, members in enumerate(groups, start=1):
        located = [(m["lat"], m["lon"]) for m in members if m["lat"] is not None]
        lat = sum(p[0] for p in located) / len(located) if located else None
        lon = sum(p[1] for p in located) / len(located) if located else None
        con.execute(
            "INSERT INTO events (id, t0, t1, n_videos, n_photos, video_seconds, lat, lon) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id, members[0]["captured_at"], members[-1]["captured_at"],
                sum(m["kind"] == "video" for m in members), sum(m["kind"] == "photo" for m in members),
                sum(m["duration"] or 0 for m in members if m["kind"] == "video"), lat, lon,
            ),
        )
        con.executemany("UPDATE media SET event_id = ? WHERE id = ?", [(event_id, m["id"]) for m in members])
    con.commit()
    return len(groups)
