"""A local HTML page showing what ingest and analysis found. It references preview
images by relative path, so it only works on this machine and uploads nothing."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path

from . import db
from .pipeline import summary

CSS = """
:root { --bg:#f6f5f2; --card:#fff; --ink:#1f1d1a; --dim:#6b665e; --line:#e2dfd8; --accent:#a8452c; }
@media (prefers-color-scheme: dark) { :root { --bg:#191817; --card:#232120; --ink:#ece9e3; --dim:#a39d92; --line:#383532; --accent:#e58a6d; } }
* { box-sizing: border-box; }
body { margin:0; padding:24px 16px 64px; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, sans-serif; }
main { max-width:1100px; margin:0 auto; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:18px; margin:36px 0 12px; }
.dim { color:var(--dim); } .small { font-size:13px; }
.stats { display:grid; grid-template-columns:repeat(auto-fit, minmax(130px, 1fr)); gap:10px; margin-top:16px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
.stat b { display:block; font-size:22px; font-variant-numeric:tabular-nums; }
.people { display:flex; flex-wrap:wrap; gap:12px; }
.person { width:96px; text-align:center; font-size:13px; }
.person img { width:96px; height:96px; object-fit:cover; border-radius:50%; border:1px solid var(--line); display:block; }
.event { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; margin-bottom:12px; }
.event h3 { margin:0; font-size:16px; } .event h3 span { color:var(--accent); }
.strip { display:flex; gap:6px; overflow-x:auto; margin-top:10px; padding-bottom:4px; }
.strip a { position:relative; flex:none; }
.strip img { height:110px; border-radius:6px; display:block; }
.strip .tag { position:absolute; left:4px; bottom:4px; background:rgba(0,0,0,.65); color:#fff; font-size:11px; padding:1px 5px; border-radius:4px; }
.warn { border-left:3px solid var(--accent); padding:8px 12px; background:var(--card); border-radius:0 8px 8px 0; margin-top:12px; }
"""


def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds or 0))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _when(t0: str, t1: str) -> str:
    a, b = datetime.fromisoformat(t0), datetime.fromisoformat(t1)
    if a.date() == b.date():
        return f"{a:%a %d %b %Y}, {a:%H:%M}–{b:%H:%M}"
    return f"{a:%a %d %b %Y %H:%M} – {b:%a %d %b %H:%M}"


def build(con: sqlite3.Connection, root: Path, name: str, max_per_event: int = 40) -> Path:
    s = summary(con)
    out = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{escape(name)} – library</title><style>{CSS}</style></head><body><main>",
        f"<h1>{escape(name)}</h1><div class='dim'>Library report · generated {datetime.now():%d %b %Y %H:%M} · everything here stays on this computer</div>",
        "<div class='stats'>",
    ]
    for value, label in [
        (s["videos"], "videos"), (f"{s['video_hours']:.1f} h", "of video"), (s["photos"], "photos"),
        (s["events"], "events"), (s["people"], "people found"), (f"{s['speech_minutes']:.0f} min", "of speech"),
        (s["duplicates"], "duplicates skipped"), (s["skipped"], "too small to use"), (s["unreadable"], "unreadable files"),
    ]:
        out.append(f"<div class='stat'><b>{value}</b><span class='dim small'>{label}</span></div>")
    out.append("</div>")
    if s["visual_pending"] or s["speech_pending"]:
        out.append(f"<div class='warn'>Analysis is not finished: {s['visual_pending']} files still need visual analysis "
                   f"and {s['speech_pending']} need transcription. Run <code>avd scan</code> to continue.</div>")
    guessed = s["date_sources"].get("mtime", 0)
    if guessed:
        out.append(f"<div class='warn'>{guessed} files had no capture date in their metadata or name, so the file's "
                   "modified time was used. They may be filed under the wrong event.</div>")

    people = con.execute("SELECT * FROM people ORDER BY n_faces DESC").fetchall()
    if people:
        out.append("<h2>People</h2><div class='dim small'>Name the ones that matter with "
                   "<code>avd name &lt;number&gt; \"Name\"</code>. Unnamed faces are treated as background.</div>"
                   "<div class='people' style='margin-top:12px'>")
        for p in people:
            img = f"<img src='{escape(p['exemplar'])}' alt='' loading='lazy'>" if p["exemplar"] else ""
            label = escape(p["name"]) if p["name"] else f"#{p['id']}"
            out.append(f"<div class='person'>{img}<b>{label}</b><div class='dim'>{p['n_media']} files</div></div>")
        out.append("</div>")

    out.append("<h2>Events</h2>")
    for e in con.execute("SELECT * FROM events ORDER BY t0").fetchall():
        media = con.execute(
            f"SELECT id, kind, duration, path FROM media WHERE event_id = ? AND {db.ACTIVE} ORDER BY captured_at, id",
            (e["id"],),
        ).fetchall()
        frames: dict[int, list[str]] = {}
        for t in con.execute(
            "SELECT t.media_id, t.path FROM thumbs t JOIN media m ON m.id = t.media_id WHERE m.event_id = ? ORDER BY t.t",
            (e["id"],),
        ):
            frames.setdefault(t["media_id"], []).append(t["path"])
        who = con.execute(
            """SELECT COALESCE(p.name, '#' || p.id) AS label, COUNT(DISTINCT f.media_id) AS n
               FROM faces f JOIN people p ON p.id = f.person_id JOIN media m ON m.id = f.media_id
               WHERE m.event_id = ? GROUP BY p.id ORDER BY n DESC LIMIT 8""",
            (e["id"],),
        ).fetchall()
        talk = con.execute(
            "SELECT COALESCE(SUM(s.t1 - s.t0), 0) FROM speech s JOIN media m ON m.id = s.media_id WHERE m.event_id = ?",
            (e["id"],),
        ).fetchone()[0]
        bits = [f"{e['n_videos']} videos ({_fmt_duration(e['video_seconds'])})", f"{e['n_photos']} photos"]
        if talk:
            bits.append(f"{_fmt_duration(talk)} of speech")
        if who:
            bits.append("with " + ", ".join(escape(w["label"]) for w in who))
        out.append(f"<div class='event'><h3><span>{e['id']}.</span> {_when(e['t0'], e['t1'])}</h3>"
                   f"<div class='dim small'>{' · '.join(bits)}</div><div class='strip'>")
        for m in media[:max_per_event]:
            if m["id"] not in frames:
                continue
            thumb = frames[m["id"]][len(frames[m["id"]]) // 2]  # the middle preview frame
            tag = _fmt_duration(m["duration"]) if m["kind"] == "video" else "photo"
            out.append(f"<a href='{escape(Path(m['path']).as_uri())}' title='{escape(m['path'])}'>"
                       f"<img src='{escape(thumb)}' alt='' loading='lazy'><span class='tag'>{tag}</span></a>")
        out.append("</div>")
        if len(media) > max_per_event:
            out.append(f"<div class='dim small'>+ {len(media) - max_per_event} more</div>")
        out.append("</div>")
    out.append("</main></body></html>")
    path = root / "report.html"
    path.write_text("\n".join(out), encoding="utf-8")
    return path
