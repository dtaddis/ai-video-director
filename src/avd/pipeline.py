"""Runs each analysis stage over the library. Every stage is resumable: finished
files are recorded, so stopping and re-running picks up where it left off."""
from __future__ import annotations

import json
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable

from . import db, events, people, visual
from . import sounds as sounds_mod
from .ingest import Track, _plain
from .project import Project


# How thoroughly the footage is gone through, on this computer, before the film is directed.
#   quick: videos sampled at their keyframes; the vision model watches the most promising clip of
#          each event and looks closely at the best moment of the best clips; the director reads
#          the most promising events.
#   standard: sampled the same way, but every clip and photo is watched, the most promising
#          few clips of each event get a full close look, and the director reads every event.
#   deep: every video analysed frame by frame, everything watched, every video looked at closely.
LEVELS = ("quick", "standard", "deep")


def level(settings: dict) -> str:
    chosen = settings.get("scan_level")
    if chosen in LEVELS:
        return chosen
    return "deep" if settings.get("deep_scan") else "quick"  # projects from before there were levels


def quick(settings: dict) -> bool:
    """Videos are sampled at their keyframes, not analysed frame by frame, unless the scan is deep."""
    return level(settings) != "deep"


# Rough costs on a typical graphics card, in seconds, from timing real family libraries.
SAMPLED_PER_VIDEO = 0.8  # pictures sampled at keyframes, several videos at once
FULL_PER_VIDEO_SECOND = 0.11  # pictures frame by frame, per second of video
PER_PHOTO = 0.05
SPEECH_PER_RECORDING = 1.0  # transcribed alongside the pictures
WATCH_PER_ITEM = 1.5  # the vision model watching one clip or photo
LOOK_FULL_PER_CLIP = 20.0  # a close look at every moment worth it in one clip
LOOK_QUICK_PER_CLIP = 5.0  # the strongest moment only
QUICK_WATCH, QUICK_LOOKS = 300, 30  # how much a quick scan watches and looks at, at most
STANDARD_LOOKS_PER_EVENT, STANDARD_LOOKS = 3, 150


def estimates(con: sqlite3.Connection) -> dict[str, dict[str, float]]:
    """For each level, roughly how many seconds of work are left, step by step, for the files
    found so far. What is done already is remembered, so a level part-way through costs less."""
    from .moments import LOOK_STAGE

    one = lambda sql, *a: con.execute(sql, a).fetchone()[0] or 0  # noqa: E731
    new = db.pending(con, "visual")
    new_videos = [r for r in new if r["kind"] == "video"]
    new_photos = len(new) - len(new_videos)
    new_seconds = sum(r["duration"] or 0 for r in new_videos)
    sampled_seconds = one("SELECT SUM(m.duration) FROM media m JOIN visual v ON v.media_id = m.id WHERE v.detail = 'quick'")
    speech = len(db.pending(con, "speech", "kind = 'video' AND has_audio = 1"))
    videos = one(f"SELECT COUNT(*) FROM media WHERE kind = 'video' AND {db.ACTIVE}")
    items = one(f"SELECT COUNT(*) FROM media WHERE {db.ACTIVE}")
    events = one("SELECT COUNT(*) FROM events") or (items // 20 + 1 if items else 0)  # before grouping: a guess
    described = one("SELECT COUNT(*) FROM done WHERE stage = 'describe'")
    looked_full = one("SELECT COUNT(*) FROM done WHERE stage = ?", LOOK_STAGE)
    looked_any = one("SELECT COUNT(DISTINCT media_id) FROM done WHERE stage IN (?, ?)", LOOK_STAGE, LOOK_STAGE + "q")
    to_watch = max(0, items - described)
    speech_time = speech * SPEECH_PER_RECORDING
    sampled = max(len(new_videos) * SAMPLED_PER_VIDEO + new_photos * PER_PHOTO, speech_time)  # side by side
    full = max((new_seconds + sampled_seconds) * FULL_PER_VIDEO_SECOND + new_photos * PER_PHOTO, speech_time)
    return {
        # A quick scan watches one item of each event and looks at one clip of each: never more than a standard one.
        "quick": {"pictures": sampled, "watch": max(0, min(QUICK_WATCH, events, items) - described) * WATCH_PER_ITEM,
                  "look": max(0, min(QUICK_LOOKS, events, videos) - looked_any) * LOOK_QUICK_PER_CLIP},
        "standard": {"pictures": sampled, "watch": to_watch * WATCH_PER_ITEM,
                     "look": max(0, min(STANDARD_LOOKS, STANDARD_LOOKS_PER_EVENT * events, videos) - looked_full) * LOOK_FULL_PER_CLIP},
        "deep": {"pictures": full, "watch": to_watch * WATCH_PER_ITEM, "look": max(0, videos - looked_full) * LOOK_FULL_PER_CLIP},
    }


def run_visual(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None, faces: bool = True) -> dict:
    fast = quick(proj.settings)
    todo = db.pending(con, "visual", readable=True)
    redo: set[int] = set()
    if not fast:  # a deep scan looks again, frame by frame, at what a quick one only sampled
        seen = {r["id"] for r in todo}
        todo += [r for r in con.execute(
            "SELECT m.* FROM media m JOIN visual v ON v.media_id = m.id WHERE v.detail = 'quick' AND m.missing = 0 AND m.error IS NULL")
            if r["id"] not in seen]
        redo = {r["id"] for r in todo} - seen
    todo = todo[:limit]
    if not todo:
        return {"processed": 0, "failed": 0}
    if faces:
        from .models import ensure_models

        ensure_models()  # download once here rather than racing in every worker
    gpu = False
    if fast:
        from .speech import cuda_available

        gpu = cuda_available()
    jobs = [
        # Looking again keeps the previews and the faces found already (they are sampled the same
        # way either way), so the people you named stay as they are.
        {"id": r["id"], "kind": r["kind"], "path": r["path"], "root": str(proj.root), "faces": faces and r["id"] not in redo,
         "thumbs": r["id"] not in redo,
         "analysis_fps": proj.settings["analysis_fps"], "thumb_interval": proj.settings["thumb_interval"], "quick": fast, "gpu": gpu}
        for r in todo
    ]
    failed = 0
    workers = int(proj.settings["workers"])
    if fast:  # mostly waiting on the drive and the video decoder, so more at once helps
        workers = max(workers, min(12, (os.cpu_count() or 4) // 2))
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(visual.analyze, job) for job in jobs]
        for n, future in enumerate(track(as_completed(futures), len(futures), "Analysing pictures"), start=1):
            res = future.result()
            mid = res["media_id"]
            if "error" in res:
                failed += 1
                db.mark_failed(con, mid, "visual", res["error"])
            else:
                _store_visual(con, res, signals_only=mid in redo)
                db.mark_done(con, mid, "visual")
            con.commit()  # per file, so the app can save your choices while this runs
    con.commit()
    return {"processed": len(jobs) - failed, "failed": failed}


def _store_visual(con: sqlite3.Connection, res: dict, signals_only: bool = False) -> None:
    mid = res["media_id"]
    for table in ("visual",) if signals_only else ("visual", "thumbs", "faces"):
        con.execute(f"DELETE FROM {table} WHERE media_id = ?", (mid,))
    con.execute(
        "INSERT INTO visual (media_id, sharpness, brightness, motion, shake, cuts, signals, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (mid, res["sharpness"], res["brightness"], res["motion"], res["shake"], json.dumps(res["cuts"]), res["signals"], res.get("detail", "full")),
    )
    if signals_only:
        return
    con.executemany("INSERT INTO thumbs (media_id, t, path) VALUES (?, ?, ?)", [(mid, t["t"], t["path"]) for t in res["thumbs"]])
    con.executemany(
        "INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(mid, f["t"], f["x"], f["y"], f["w"], f["h"], f["score"], f["size_px"],
          f["emb"].tobytes() if f["emb"] is not None else None) for f in res["faces"]],
    )


def run_speech(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None,
               say: Callable[[str], None] = lambda s: None) -> dict:
    """Transcribe every recording, and while each one's sound is in memory take its voice-prints
    and listen for laughter and other reactions. The graphics card transcribes one file while
    the next files are read from the drive and the last one's voices and sounds are worked out
    on the processor, so none of them waits for the others."""
    todo = db.pending(con, "speech", "kind = 'video' AND has_audio = 1", readable=True)[:limit]
    if not todo:
        return {"processed": 0, "failed": 0, "segments": 0}
    from concurrent.futures import ThreadPoolExecutor

    from . import speech, voices

    model, description = speech.load_model(proj.settings["whisper_model"])
    say(f"Speech model: {description}")
    tagger = None
    try:
        tagger = sounds_mod.tagger()
    except Exception as exc:  # noqa: BLE001  (the sound pass can still run on its own later)
        say(f"Sound tagger unavailable: {exc}")
    want_sounds = {r["id"] for r in todo if tagger is not None and not db.is_done(con, r["id"], "sounds")}

    def after(mid: int, audio, found: list[dict]):
        """On the processor: each stretch's voice-print, and the sounds heard."""
        for s in found:
            s["voice"] = None
            part = audio[int(s["t0"] * 16000): int(s["t1"] * 16000)]
            if len(part) >= voices.MIN_SECONDS * 16000:
                try:
                    s["voice"] = voices.voiceprint(part).tobytes()
                except Exception:  # noqa: BLE001  (voices are a refinement; never lose a transcript over one)
                    pass
        heard = None
        if mid in want_sounds:
            try:
                heard = sounds_mod.tag(tagger, audio) + sounds_mod.sudden(audio)
            except Exception:  # noqa: BLE001  (left for the sound pass to try again)
                heard = None
        return mid, found, heard

    failed = segments = 0
    ahead = 4
    with ThreadPoolExecutor(2) as reading, ThreadPoolExecutor(1) as working:
        loads = {i: reading.submit(speech.decode_audio, todo[i]["path"]) for i in range(min(ahead, len(todo)))}
        pending: list = []

        def store(wait: bool) -> None:
            nonlocal segments
            keep = []
            for fut in pending:
                if not wait and not fut.done():
                    keep.append(fut)
                    continue
                mid, found, heard = fut.result()
                con.execute("DELETE FROM speech WHERE media_id = ?", (mid,))
                con.executemany(
                    "INSERT INTO speech (media_id, t0, t1, text, language, avg_logprob, no_speech_prob, words, voice, voice_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(mid, s["t0"], s["t1"], s["text"], s["language"], s["avg_logprob"], s["no_speech_prob"], json.dumps(s["words"]), s["voice"],
                      voices.PRINT_MODEL if s["voice"] else None)
                     for s in found])
                db.mark_done(con, mid, "speech")
                if heard is not None:
                    con.execute("DELETE FROM sounds WHERE media_id = ?", (mid,))
                    con.executemany("INSERT INTO sounds (media_id, t0, t1, label, score) VALUES (?, ?, ?, ?, ?)", [(mid, *h) for h in heard])
                    db.mark_done(con, mid, "sounds")
                segments += len(found)
                con.commit()
            pending[:] = keep

        for i, r in enumerate(track(todo, len(todo), "Transcribing speech")):
            if i + ahead < len(todo):
                loads[i + ahead] = reading.submit(speech.decode_audio, todo[i + ahead]["path"])
            try:
                audio = loads.pop(i).result()
                found = speech.transcribe(model, r["path"], proj.settings["language"], audio=audio)
            except Exception as exc:
                failed += 1
                db.mark_failed(con, r["id"], "speech", f"{type(exc).__name__}: {exc}")
                con.commit()
                continue
            pending.append(working.submit(after, r["id"], audio, found))
            store(wait=False)
        store(wait=True)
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


def run_recordings(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None) -> dict:
    """Find which clips were also recorded separately, and how clearly each was heard."""
    from . import recorder

    return recorder.run(con, proj.sources, proj.music, track, max(int(proj.settings["workers"]), min(8, (os.cpu_count() or 4) // 2)), limit)


def quick_picks(con: sqlite3.Connection, root, per_event: int = 1, most: int = 300) -> set[int]:
    """For a quick scan, the clips and photos worth having the vision model watch: the most
    promising of each event (by sharpness, steadiness, who is in them, what is said and heard),
    and anything you marked Must use."""
    from . import edit

    best: dict[int, tuple[float, int | None]] = {}
    for c in edit.candidates(con, root):
        if c.score > best.get(c.media_id, (-1.0, None))[0]:
            best[c.media_id] = (c.score, c.event_id)
    by_event: dict[int | None, list[tuple[float, int]]] = {}
    for mid, (score, event) in best.items():
        by_event.setdefault(event, []).append((score, mid))
    chosen = [top for group in by_event.values() for top in sorted(group, reverse=True)[:per_event]]
    picked = {mid for _, mid in sorted(chosen, reverse=True)[:most]}
    picked |= {r[0] for r in con.execute(f"SELECT id FROM media WHERE choice = 'must' AND {db.ACTIVE}")}
    return picked


def run_describe(proj: Project, con: sqlite3.Connection, track: Track = _plain, limit: int | None = None,
                 say: Callable[[str], None] = lambda s: None, only: set[int] | None = None) -> dict:
    """Have the vision model describe every clip and photo not yet described (or only those
    given). Videos go first."""
    from concurrent.futures import ThreadPoolExecutor

    from . import llm, understand

    todo = db.pending(con, "describe", "id IN (SELECT media_id FROM thumbs)")
    if only is not None:
        todo = [r for r in todo if r["id"] in only]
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
        "looked": con.execute("SELECT COUNT(DISTINCT media_id) FROM done WHERE stage IN (?, ?)", (LOOK_STAGE, LOOK_STAGE + "q")).fetchone()[0],
        "quick_seconds": one("SELECT COALESCE(SUM(m.duration), 0) FROM media m JOIN visual v ON v.media_id = m.id WHERE v.detail = 'quick'") or 0,
    }
