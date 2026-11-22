"""Runs each analysis stage over the library. Every stage is resumable: finished
files are recorded, so stopping and re-running picks up where it left off."""
from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable

from . import db, events, people, visual
from .ingest import Track, _plain
from .project import Project


def run_visual(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None, faces: bool = True) -> dict:
    todo = db.pending(con, "visual", readable=True)[:limit]
    if not todo:
        return {"processed": 0, "failed": 0}
    if faces:
        from .models import ensure_models

        ensure_models()  # download once here rather than racing in every worker
    jobs = [
        {"id": r["id"], "kind": r["kind"], "path": r["path"], "root": str(proj.root), "faces": faces,
         "analysis_fps": proj.settings["analysis_fps"], "thumb_interval": proj.settings["thumb_interval"]}
        for r in todo
    ]
    failed = 0
    with ProcessPoolExecutor(max_workers=max(1, int(proj.settings["workers"]))) as pool:
        futures = [pool.submit(visual.analyze, job) for job in jobs]
        for n, future in enumerate(track(as_completed(futures), len(futures), "Analysing pictures"), start=1):
            res = future.result()
            mid = res["media_id"]
            if "error" in res:
                failed += 1
                db.mark_failed(con, mid, "visual", res["error"])
            else:
                _store_visual(con, res)
                db.mark_done(con, mid, "visual")
            con.commit()  # per file, so the app can save your choices while this runs
    con.commit()
    return {"processed": len(jobs) - failed, "failed": failed}


def _store_visual(con: sqlite3.Connection, res: dict) -> None:
    mid = res["media_id"]
    for table in ("visual", "thumbs", "faces"):
        con.execute(f"DELETE FROM {table} WHERE media_id = ?", (mid,))
    con.execute(
        "INSERT INTO visual (media_id, sharpness, brightness, motion, shake, cuts, signals) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (mid, res["sharpness"], res["brightness"], res["motion"], res["shake"], json.dumps(res["cuts"]), res["signals"]),
    )
    con.executemany("INSERT INTO thumbs (media_id, t, path) VALUES (?, ?, ?)", [(mid, t["t"], t["path"]) for t in res["thumbs"]])
    con.executemany(
        "INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(mid, f["t"], f["x"], f["y"], f["w"], f["h"], f["score"], f["size_px"],
          f["emb"].tobytes() if f["emb"] is not None else None) for f in res["faces"]],
    )


def run_speech(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None,
               say: Callable[[str], None] = lambda s: None) -> dict:
    todo = db.pending(con, "speech", "kind = 'video' AND has_audio = 1", readable=True)[:limit]
    if not todo:
        return {"processed": 0, "failed": 0, "segments": 0}
    from . import speech, voices

    model, description = speech.load_model(proj.settings["whisper_model"])
    say(f"Speech model: {description}")
    failed = segments = 0
    for n, r in enumerate(track(todo, len(todo), "Transcribing speech"), start=1):
        try:
            audio = speech.decode_audio(r["path"])
            found = speech.transcribe(model, r["path"], proj.settings["language"], audio=audio)
        except Exception as exc:
            failed += 1
            db.mark_failed(con, r["id"], "speech", f"{type(exc).__name__}: {exc}")
            continue
        # While the sound is in memory, take each stretch's voice-print (used to tell who is talking).
        for s in found:
            s["voice"] = None
            part = audio[int(s["t0"] * 16000): int(s["t1"] * 16000)]
            if len(part) >= voices.MIN_SECONDS * 16000:
                try:
                    s["voice"] = voices.voiceprint(part).tobytes()
                except Exception:
                    pass  # voices are a refinement; never lose a transcript over one
        con.execute("DELETE FROM speech WHERE media_id = ?", (r["id"],))
        con.executemany(
            "INSERT INTO speech (media_id, t0, t1, text, language, avg_logprob, no_speech_prob, words, voice) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(r["id"], s["t0"], s["t1"], s["text"], s["language"], s["avg_logprob"], s["no_speech_prob"], json.dumps(s["words"]), s["voice"])
             for s in found],
        )
        db.mark_done(con, r["id"], "speech")
        segments += len(found)
        con.commit()
    con.commit()
    return {"processed": len(todo) - failed, "failed": failed, "segments": segments}


def run_sounds(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None) -> dict:
    """Listen to every recording for laughter, shrieks, cheering, paper tearing and sudden noises."""
    todo = db.pending(con, "sounds", "kind = 'video' AND has_audio = 1", readable=True)[:limit]
    if not todo:
        return {"processed": 0, "failed": 0, "sounds": 0}
    from . import sounds, speech

    model = sounds.tagger()
    failed = found = 0
    for r in track(todo, len(todo), "Listening for laughter and reactions"):
        try:
            audio = speech.decode_audio(r["path"])
            heard = sounds.tag(model, audio) + sounds.sudden(audio)
        except Exception as exc:
            failed += 1
            db.mark_failed(con, r["id"], "sounds", f"{type(exc).__name__}: {exc}")
            continue
        con.execute("DELETE FROM sounds WHERE media_id = ?", (r["id"],))
        con.executemany("INSERT INTO sounds (media_id, t0, t1, label, score) VALUES (?, ?, ?, ?, ?)",
                        [(r["id"], *h) for h in heard])
        db.mark_done(con, r["id"], "sounds")
        found += len(heard)
        con.commit()
    return {"processed": len(todo) - failed, "failed": failed, "sounds": found}


def run_describe(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None,
                 say: Callable[[str], None] = lambda s: None) -> dict:
    """Have the vision model describe every clip and photo not yet described. Videos go first."""
    from concurrent.futures import ThreadPoolExecutor

    from . import llm, understand

    todo = db.pending(con, "describe", "id IN (SELECT media_id FROM thumbs)")
    todo.sort(key=lambda r: r["kind"] != "video")
    todo = todo[:limit]
    if not todo:
        return {"processed": 0, "failed": 0}
    ep = llm.endpoint(proj.settings, "vision")
    say(f"Vision model: {ep.model} at {ep.url}")
    failed = 0

    def work(row):
        jobs = understand.jobs_for(thread_con(), proj.root, row)
        return row["id"], [understand.describe(ep, j) for j in jobs]

    import threading

    local = threading.local()

    def thread_con():
        if not hasattr(local, "con"):
            local.con = db.connect(proj.db_path, init=False)
        return local.con

    with ThreadPoolExecutor(max_workers=int(proj.settings.get("describe_parallel", 2))) as pool:
        for mid, results in track(pool.map(work, todo), len(todo), "Watching clips and photos"):
            errors = [r["error"] for r in results if "error" in r]
            if errors or not results:
                failed += 1
                db.mark_failed(con, mid, "describe", errors[0] if errors else "no preview frames")
            else:
                for r in results:
                    understand.store(con, r, ep.model)
                db.mark_done(con, mid, "describe")
            con.commit()
    return {"processed": len(todo) - failed, "failed": failed}


def run_people(proj: Project, con: sqlite3.Connection) -> int:
    return people.rebuild(con, proj.root, float(proj.settings["face_match"]))


def run_events(proj: Project, con: sqlite3.Connection) -> int:
    return events.build(con, float(proj.settings["event_gap_hours"]))


def summary(con: sqlite3.Connection) -> dict:
    from .moments import LOOK_STAGE

    """Counts for the status command and the report. Contains no media content."""
    one = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "videos": one(f"SELECT COUNT(*) FROM media WHERE kind = 'video' AND {db.ACTIVE}"),
        "photos": one(f"SELECT COUNT(*) FROM media WHERE kind = 'photo' AND {db.ACTIVE}"),
        "video_hours": (one(f"SELECT COALESCE(SUM(duration), 0) FROM media WHERE kind = 'video' AND {db.ACTIVE}") or 0) / 3600,
        "duplicates": one("SELECT COUNT(*) FROM media WHERE duplicate_of IS NOT NULL AND missing = 0"),
        "unreadable": one("SELECT COUNT(*) FROM media WHERE error IS NOT NULL AND error NOT LIKE 'skipped:%' AND missing = 0"),
        "skipped": one("SELECT COUNT(*) FROM media WHERE error LIKE 'skipped: too small%' AND missing = 0"),
        "outside": one("SELECT COUNT(*) FROM media WHERE error LIKE 'skipped: outside%' AND missing = 0"),
        "missing": one("SELECT COUNT(*) FROM media WHERE missing = 1"),
        "date_sources": dict(con.execute(f"SELECT date_source, COUNT(*) FROM media WHERE {db.ACTIVE} GROUP BY 1").fetchall()),
        "origins": dict(con.execute(f"SELECT origin, COUNT(*) FROM media WHERE {db.ACTIVE} GROUP BY 1").fetchall()),
        "failed": dict(con.execute("SELECT stage, COUNT(*) FROM failed GROUP BY 1").fetchall()),
        "described": one("SELECT COUNT(*) FROM done WHERE stage = 'describe'"),
        "describe_pending": len(db.pending(con, "describe", "id IN (SELECT media_id FROM thumbs)")),
        "visual_done": one("SELECT COUNT(*) FROM done WHERE stage = 'visual'"),
        "speech_done": one("SELECT COUNT(*) FROM done WHERE stage = 'speech'"),
        "speech_pending": len(db.pending(con, "speech", "kind = 'video' AND has_audio = 1")),
        "visual_pending": len(db.pending(con, "visual")),
        "speech_minutes": (one("SELECT COALESCE(SUM(t1 - t0), 0) FROM speech") or 0) / 60,
        "faces": one("SELECT COUNT(*) FROM faces"),
        "people": one("SELECT COUNT(*) FROM people"),
        "events": one("SELECT COUNT(*) FROM events"),
        "looked": con.execute("SELECT COUNT(*) FROM done WHERE stage = ?", (LOOK_STAGE,)).fetchone()[0],
    }
