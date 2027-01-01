"""Command-line interface."""
from __future__ import annotations

import logging
import socket
import sys
import webbrowser
from pathlib import Path
from typing import Annotated, Callable, Iterable, Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from . import archive, colour, db, keepawake, pipeline
from .media import AUDIO_EXT
from .project import Project, find_project, slugify
from .runlock import RunLock

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Turn your photos and videos into a finished film, entirely on this computer.")


def utf8_output() -> None:
    """Write everything as UTF-8. On Windows, output sent to a log file (as the app does for a
    scan, Direct or a render) is otherwise in the old Windows-1252 encoding, and one name or
    model with a character outside it (an α, an emoji) stops the whole run."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass  # replaced by something that cannot be reconfigured, such as a test's capture


utf8_output()
console = Console()
ProjectOpt = Annotated[Optional[Path], typer.Option("--project", "-p", help="Project folder (default: the only one under ./projects).")]
STAGES = ("visual", "speech", "people", "events")  # the first steps of a scan, which "analyze" can also run one by one


def _track(items: Iterable, total: int, description: str) -> Iterable:
    if not total:
        yield from items
        return
    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task(description, total=total)
        for item in items:
            yield item
            progress.advance(task)


def _open(project: Optional[Path]) -> Project:
    try:
        return find_project(project)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


@app.command()
def new(
    name: str,
    source: Annotated[list[Path], typer.Option("--source", "-s", help="Folder of photos and videos. Repeatable.")] = [],
    music: Annotated[list[Path], typer.Option("--music", "-m", help="Audio track. Repeatable.")] = [],
    directory: Annotated[Optional[Path], typer.Option("--dir", help="Where to keep the project (default: ./projects/<name>).")] = None,
):
    """Create a project."""
    root = directory or Path.cwd() / "projects" / slugify(name)
    if (root / "project.json").exists():
        console.print(f"[red]A project already exists at {root}[/red]")
        raise typer.Exit(1)
    proj = Project(root=root, name=name)
    _add_sources(proj, source)
    _add_music(proj, music)
    proj.save()
    console.print(f"Created [bold]{name}[/bold] at {root}")
    console.print("Next: [bold]avd scan[/bold], then [bold]avd direct[/bold]")


def _add_sources(proj: Project, folders: list[Path]) -> None:
    for f in folders:
        f = f.resolve()
        if not f.is_dir():
            console.print(f"[red]Not a folder: {f}[/red]")
            raise typer.Exit(1)
        if str(f) not in proj.sources:
            proj.sources.append(str(f))


def _add_music(proj: Project, files: list[Path]) -> None:
    for f in files:
        f = f.resolve()
        if not f.is_file() or f.suffix.lower() not in AUDIO_EXT:
            console.print(f"[red]Not an audio file: {f}[/red]")
            raise typer.Exit(1)
        if str(f) not in proj.music:
            proj.music.append(str(f))


@app.command()
def add(folders: list[Path], project: ProjectOpt = None):
    """Add source folders to the project."""
    proj = _open(project)
    _add_sources(proj, folders)
    proj.save()
    console.print(f"{len(proj.sources)} source folders")


@app.command()
def music(files: list[Path], project: ProjectOpt = None):
    """Add music tracks to the project."""
    proj = _open(project)
    _add_music(proj, files)
    proj.save()
    console.print(f"{len(proj.music)} music tracks")


@app.command()
def ingest(project: ProjectOpt = None):
    """Scan the source folders, read dates and metadata, flag duplicates."""
    proj = _open(project)
    _ingest(proj)


def _ingest(proj: Project, track: Callable = _track, note: Callable[[str], None] | None = None) -> dict:
    from .ingest import ingest as run

    if not proj.sources:
        console.print("[red]No source folders yet. Add some with: avd add <folder>[/red]")
        raise typer.Exit(1)
    note = note or console.print
    con = db.connect(proj.db_path)
    console.print(f"Scanning {len(proj.sources)} source folders")
    result = run(con, proj.sources, track, proj.settings.get("date_from") or None, proj.settings.get("date_to") or None)
    note(f"Found {result['found']:,} photos and videos: {result['new_or_changed']:,} new or changed, "
         f"{result['duplicates']:,} copies set aside, {result['outside']:,} outside the project's dates, {result['missing']:,} no longer on disk")
    for why in result["unreachable"]:
        note(f"Skipped for now: {why} Its files keep what was learned about them and are scanned once it can be read.")
    con.close()
    return result


@app.command()
def analyze(
    project: ProjectOpt = None,
    stage: Annotated[str, typer.Option(help="visual, speech, people, events or all")] = "all",
    limit: Annotated[Optional[int], typer.Option(help="Only process this many files per stage (for a quick trial).")] = None,
    retry: Annotated[bool, typer.Option("--retry", help="Try again the files that failed before.")] = False,
):
    """Analyse the library: quality, motion, faces, speech, events."""
    proj = _open(project)
    keepawake.hold()  # hours of work: do not let the computer doze off
    if retry:
        con = db.connect(proj.db_path)
        con.execute("DELETE FROM failed")
        con.commit()
        con.close()
    if stage != "all" and stage not in STAGES + ("describe", "sounds", "recordings"):
        console.print(f"[red]Unknown stage '{stage}'. Choose from: {', '.join(STAGES)}, all[/red]")
        raise typer.Exit(1)
    _analyze(proj, STAGES if stage == "all" else (stage,), limit)


def _pictures_and_speech(proj: Project, track: Callable, limit: Optional[int] = None) -> tuple[dict, dict]:
    """Pictures on the processor and speech on the graphics card, at the same time."""
    import threading

    result: dict = {}

    def speech_side():
        con2 = db.connect(proj.db_path)
        try:
            result["speech"] = pipeline.run_speech(proj, con2, track, limit, console.print)
        except Exception as exc:  # noqa: BLE001  (reported below, after the pictures finish)
            result["error"] = exc
        finally:
            con2.close()

    side = threading.Thread(target=speech_side, daemon=True)
    side.start()
    con = db.connect(proj.db_path)
    try:
        r = pipeline.run_visual(proj, con, track, limit)
    finally:
        con.close()
    side.join()
    if "error" in result:
        raise result["error"]
    return r, result["speech"]


def _visual_and_speech(proj: Project, limit: Optional[int]) -> None:
    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        def track(items, total, description):
            if not total:
                yield from items
                return
            task = progress.add_task(description, total=total)
            for item in items:
                yield item
                progress.advance(task)

        r, s = _pictures_and_speech(proj, track, limit)
    console.print(f"Visual analysis: {r['processed']} files" + (f", [red]{r['failed']} failed[/red]" if r["failed"] else ""))
    console.print(f"Speech: {s['processed']} files, {s['segments']} spoken segments" + (f", [red]{s['failed']} failed[/red]" if s["failed"] else ""))


def _analyze(proj: Project, stages: Iterable[str], limit: Optional[int]) -> None:
    stages = list(stages)
    if "visual" in stages and "speech" in stages:
        _visual_and_speech(proj, limit)
        stages = [s for s in stages if s not in ("visual", "speech")]
    con = db.connect(proj.db_path)
    for stage in stages:
        if stage == "visual":
            r = pipeline.run_visual(proj, con, _track, limit)
            console.print(f"Visual analysis: {r['processed']} files" + (f", [red]{r['failed']} failed[/red]" if r["failed"] else ""))
        elif stage == "speech":
            r = pipeline.run_speech(proj, con, _track, limit, console.print)
            console.print(f"Speech: {r['processed']} files, {r['segments']} spoken segments" + (f", [red]{r['failed']} failed[/red]" if r["failed"] else ""))
        elif stage == "people":
            console.print(f"People: {pipeline.run_people(proj, con)} found")
        elif stage == "describe":
            try:
                r = pipeline.run_describe(proj, con, _track, limit, console.print)
            except Exception as exc:
                console.print(f"[red]{exc}[/red]")
                raise typer.Exit(1)
            console.print(f"Described: {r['processed']} files" + (f", [red]{r['failed']} failed[/red]" if r["failed"] else ""))
        elif stage == "sounds":
            r = pipeline.run_sounds(proj, con, _track, limit)
            console.print(f"Sounds: {r['processed']} files, {r['sounds']} sounds heard" + (f", [red]{r['failed']} failed[/red]" if r["failed"] else ""))
        elif stage == "recordings":
            colour.note_log(con)
            r = pipeline.run_recordings(proj, con, _track, limit)
            console.print(_heard_apart(r))
        elif stage == "events":
            console.print(f"Events: {pipeline.run_events(proj, con)}")
    con.close()


def _heard_apart(r: dict) -> str:
    """What came of matching the separate recordings, in words."""
    if not r["recordings"]:
        return "No separate sound recordings in the source folders"
    return (f"{r['recordings']:,} separate sound recordings: {r['matched']:,} clips were recorded in them too, clearer overall in {r['clearer']:,}"
            + (f"; {r['failed']} clips could not be read" if r["failed"] else ""))


SCAN_STAGES = [("find", "Finding photos and videos"), ("pictures", "Measuring pictures, finding faces, transcribing speech"),
               ("people", "Recognising people"), ("events", "Grouping into events"), ("voices", "Telling voices apart"),
               ("watch", "Watching clips and photos"), ("sounds", "Listening for laughter and reactions"),
               ("recordings", "Matching separate sound recordings"),
               ("look", "Looking closely at the best moments")]


@app.command()
def scan(
    project: ProjectOpt = None,
    level: Annotated[Optional[str], typer.Option(help="quick, standard or deep (default: the project's own choice)")] = None,
):
    """Go through every photo and video, all on this computer: dates and quality, faces and who
    they are, what is said and by whom, what the vision model sees, and the moments worth a close
    look. Everything the director needs, as text. Safe to stop and re-run."""
    proj = _open(project)
    if level:
        if level not in pipeline.LEVELS:
            console.print(f"[red]Choose a level from: {', '.join(pipeline.LEVELS)}[/red]")
            raise typer.Exit(1)
        proj.settings["scan_level"] = level
        proj.save()
    _scan(proj)


def _scan(proj: Project) -> None:
    from . import edit, moments, voices
    from .runstatus import Status

    keepawake.hold()  # hours of work: do not let the computer doze off
    lvl = pipeline.level(proj.settings)
    lock = RunLock(proj.root)
    if not lock.acquire():
        console.print("[red]Another run is already working on this project.[/red]")
        raise typer.Exit(1)
    st = Status(proj.root / "output" / "scan.json", [(k, label, 1 / len(SCAN_STAGES)) for k, label in SCAN_STAGES],
                say=console.print, level=lvl)
    con = None
    try:
        st.enter("find")
        _ingest(proj, st.tracker, st.note)
        con = db.connect(proj.db_path)
        colour.note_log(con)
        flat = con.execute(f"SELECT COUNT(*) FROM media WHERE log = 1 AND {db.ACTIVE}").fetchone()[0]
        if flat:
            st.note(f"{flat:,} drone clips were filmed in flat Log colour" + ("; the film gives them normal colour" if proj.settings.get("fix_log", True) else ""))
        # Now the files are known, each step's share of the bar follows how long it should take.
        est = pipeline.estimates(con)[lvl]
        weights = {"find": 20, "pictures": est["pictures"] + 30, "people": 20, "events": 2, "voices": 30,
                   "watch": est["watch"] + 10, "sounds": 30, "recordings": 60, "look": est["look"] + 10}
        total = sum(weights.values())
        st.stages = [(k, label, weights[k] / total) for k, label, _ in st.stages]
        note = st.note
        note(f"A {lvl} scan: roughly {_duration(sum(est.values()))} of work left on a typical graphics card")

        st.enter("pictures")
        r, s = _pictures_and_speech(proj, st.tracker)
        how = "sampled at their keyframes" if pipeline.quick(proj.settings) else "analysed frame by frame"
        if r["processed"] or r["failed"]:
            note(f"Pictures: {r['processed']:,} files {how}" + (f"; {r['failed']} could not be read" if r["failed"] else ""))
        if s["processed"] or s["failed"]:
            note(f"Speech: {s['processed']:,} recordings transcribed, {s['segments']:,} things said"
                 + (f"; {s['failed']} could not be read" if s["failed"] else ""))
        total_speech = (con.execute("SELECT COALESCE(SUM(t1 - t0), 0) FROM speech").fetchone()[0] or 0) / 60
        note(f"{total_speech:,.0f} minutes of speech in the library")

        st.enter("people")
        found = pipeline.run_people(proj, con)
        named = con.execute("SELECT COUNT(*) FROM people WHERE name IS NOT NULL AND name != ''").fetchone()[0]
        note(f"{found} people recognised by face" + (f", {named} of them named by you" if named else "; name them on the People tab"))

        st.enter("events")
        n_events = pipeline.run_events(proj, con)
        note(f"{n_events} events: each a stretch of filming, split where nothing was taken for {proj.settings['event_gap_hours']:g} hours")

        st.enter("voices")
        made = voices.embed(con, st.tracker)
        told = voices.rebuild(con)
        note(f"{told} voices told apart" + (f" ({made:,} new voice-prints)" if made else ""))

        st.enter("watch")
        only = None
        if lvl == "quick":  # the most promising of each event; a standard or deep scan watches everything
            only = pipeline.quick_picks(con, proj.root, int(proj.settings.get("quick_per_event", 1)),
                                        int(proj.settings.get("quick_describe", pipeline.QUICK_WATCH)))
            note(f"Chose {len(only):,} clips and photos for the vision model to watch: the most promising of each event")
        r = pipeline.run_describe(proj, con, st.tracker, say=console.print, only=only)
        seen = pipeline.summary(con)["described"]
        note(f"{seen:,} clips and photos watched and described" + (f" ({r['processed']:,} new this time)" if r["processed"] else " (all from earlier)")
             + (f"; {r['failed']} could not be read" if r["failed"] else ""))

        st.enter("sounds")
        try:
            r = pipeline.run_sounds(proj, con, st.tracker)
            heard = con.execute("SELECT COUNT(*) FROM sounds WHERE label != 'sudden loud sound'").fetchone()[0]
            note(f"{heard:,} laughs, shrieks, cheers and other sounds heard" + (f" ({r['processed']:,} clips listened to now)" if r["processed"] else "")
                 + (f"; {r['failed']} could not be read" if r["failed"] else ""))
        except Exception as exc:  # the sound model could not be fetched or run: carry on without it
            note(f"Could not listen for reactions ({type(exc).__name__}: {exc}); carrying on without")

        st.enter("recordings")
        try:
            r = pipeline.run_recordings(proj, con, st.tracker)
            if r["recordings"]:
                note(_heard_apart(r))
        except Exception as exc:  # noqa: BLE001  (the camera's own sound is always there)
            note(f"Could not match the separate recordings ({type(exc).__name__}: {exc}); the cameras' own sound is used")

        st.enter("look")
        per, most = moments.caps(proj.settings)
        picks = moments.picks_for_highlights(con, edit.candidates(con, proj.root), per, most)
        note(f"Chose {len(picks):,} clips for a close look" + ("" if lvl == "deep" else f": the most promising {per} of each event, {most} at most")
             + (", at every moment worth it in each" if moments.full_looks(proj.settings) else ", at the strongest moment of each"))
        moments.look_at(con, proj.root, proj.settings, picks, st.write, note)

        summary = pipeline.summary(con)
        con.close()
        con = None
        try:
            _report(proj, False)
        except Exception as exc:  # noqa: BLE001  (the report is a convenience; the scan itself is done)
            console.print(f"[yellow]The report could not be written: {exc}[/yellow]")
        st.finish(level=lvl, files=summary["videos"] + summary["photos"], people=summary["people"], events=summary["events"],
                  described=summary["described"], looked=summary["looked"], speech_minutes=summary["speech_minutes"])
    except typer.Exit:
        st.fail(RuntimeError("No folders to search yet. Add some on the Project tab."))
        raise
    except Exception as exc:
        st.fail(exc)
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    finally:
        if con is not None:
            con.close()
        archive.mark_unsaved(proj.root)
        lock.release()


def _duration(seconds: float) -> str:
    if seconds < 90:
        return "a minute"
    if seconds < 3600:
        return f"{round(seconds / 60)} minutes"
    return f"{seconds / 3600:.1f} hours"


@app.command()
def go(
    project: ProjectOpt = None,
    show: Annotated[bool, typer.Option("--open/--no-open", help="Open the report when done.")] = True,
):
    """The same as scan, then open the report. Safe to stop and re-run."""
    proj = _open(project)
    _scan(proj)
    if show:
        _report(proj, True)


@app.command()
def report(project: ProjectOpt = None, show: Annotated[bool, typer.Option("--open/--no-open")] = True):
    """Build the local HTML report of what was found."""
    _report(_open(project), show)


def _report(proj: Project, show: bool) -> None:
    from .report import build

    con = db.connect(proj.db_path)
    path = build(con, proj.root, proj.name)
    con.close()
    console.print(f"Report: {path}")
    if show:
        webbrowser.open(path.as_uri())


@app.command()
def status(project: ProjectOpt = None):
    """Show what is in the library and how far analysis has got."""
    proj = _open(project)
    con = db.connect(proj.db_path)
    s = pipeline.summary(con)
    con.close()
    table = Table(title=proj.name, show_header=False)
    table.add_row("Videos", f"{s['videos']} ({s['video_hours']:.1f} hours)")
    table.add_row("Photos", str(s["photos"]))
    table.add_row("Duplicates skipped", str(s["duplicates"]))
    table.add_row("Unreadable", str(s["unreadable"]))
    table.add_row("Too small (stickers etc.)", str(s["skipped"]))
    table.add_row("Outside the project's dates", str(s["outside"]))
    table.add_row("Date taken from", ", ".join(f"{k}: {v}" for k, v in sorted(s["date_sources"].items())) or "-")
    table.add_row("Origin", ", ".join(f"{k}: {v}" for k, v in sorted(s["origins"].items())) or "-")
    table.add_row("Visual analysis", f"{s['visual_done']} done, {s['visual_pending']} to go")
    table.add_row("Speech", f"{s['speech_done']} done, {s['speech_pending']} to go, {s['speech_minutes']:.0f} min found")
    if s["failed"]:
        table.add_row("Failed (retry with --retry)", ", ".join(f"{k}: {v}" for k, v in sorted(s["failed"].items())))
    table.add_row("Faces / people", f"{s['faces']} / {s['people']}")
    table.add_row("Events", str(s["events"]))
    console.print(table)


@app.command()
def people(project: ProjectOpt = None):
    """List the people found. Their pictures are in the report."""
    proj = _open(project)
    con = db.connect(proj.db_path)
    table = Table("#", "Name", "Files", "Sightings")
    for p in con.execute("SELECT * FROM people ORDER BY n_faces DESC"):
        table.add_row(str(p["id"]), p["name"] or "", str(p["n_media"]), str(p["n_faces"]))
    con.close()
    console.print(table)


@app.command()
def name(person: int, label: str, project: ProjectOpt = None):
    """Give a person a name, e.g. avd name 3 "Grandma"."""
    proj = _open(project)
    con = db.connect(proj.db_path)
    changed = con.execute("UPDATE people SET name = ? WHERE id = ?", (label, person)).rowcount
    con.commit()
    con.close()
    if not changed:
        console.print(f"[red]No person #{person}[/red]")
        raise typer.Exit(1)
    console.print(f"#{person} is now {label}")


@app.command(name="edit")
def build_edit(
    project: ProjectOpt = None,
    minutes: Annotated[Optional[float], typer.Option(help="How long the film should be.")] = None,
):
    """Plan the film: choose the moments and put them in order."""
    from . import edit

    proj = _open(project)
    if minutes:
        proj.settings["target_minutes"] = minutes
        proj.save()
    con = db.connect(proj.db_path)
    with console.status("Choosing moments"):
        edit.build(con, proj.root, proj.settings)
    s = edit.stats(edit.load(con))
    con.close()
    if not s["items"]:
        console.print("[red]Nothing to build from yet. Run: avd scan[/red]")
        raise typer.Exit(1)

    def share(kind: str) -> str:
        return f"{100 * s[kind] / s['seconds']:.0f}%"

    console.print(f"{s['seconds'] / 60:.1f} minutes, {s['items']} shots: {share('broll')} video over music, "
                  f"{share('talk')} speech, {share('photo')} photos")


@app.command()
def render(
    project: ProjectOpt = None,
    seconds: Annotated[Optional[float], typer.Option(help="Only render this much from the start, for a quick look.")] = None,
    size: Annotated[Optional[str], typer.Option(help="Picture size, e.g. 1920x1080 (default: from the project's resolution and shape).")] = None,
    preview: Annotated[bool, typer.Option("--preview", help="Make a small, quick file instead of the finished one.")] = False,
):
    """Render the film to an MP4, using the project's resolution, shape, quality and codec."""
    import json
    import time

    from . import render as renderer

    proj = _open(project)
    keepawake.hold()
    out_dir = proj.root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    status = out_dir / "render.json"
    out = out_dir / f"{slugify(proj.name)}{'-preview' if preview else ''}.mp4"
    last = [0.0]

    def report(fraction: float, message: str, **extra) -> None:
        if time.time() - last[0] > 0.5 or extra.get("done") or extra.get("error"):  # the app reads this file to show progress
            last[0] = time.time()
            status.write_text(json.dumps({"fraction": fraction, "message": message, **extra}), encoding="utf-8")

    con = db.connect(proj.db_path)
    try:
        dims = tuple(int(x) for x in size.lower().split("x")) if size else None
        last[0] = 0.0
        report(0.0, "Starting", running=True)
        result = renderer.render(con, proj, out, size=dims, progress=lambda f, m: report(f, m, running=True), max_seconds=seconds, preview=preview)
    except Exception as exc:
        report(0.0, f"{type(exc).__name__}: {exc}", error=True)
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    finally:
        con.close()
    report(1.0, "Done", done=True, file=out.name, seconds=result["seconds"])
    console.print(f"Rendered {result['seconds'] / 60:.1f} minutes to {out}")


@app.command()
def export(project: ProjectOpt = None):
    """Write a timeline file (FCPXML) that DaVinci Resolve can open and edit."""
    from . import fcpxml

    proj = _open(project)
    con = db.connect(proj.db_path)
    try:
        result = fcpxml.export(con, proj, proj.root / "output")
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    finally:
        con.close()
    console.print(f"Timeline: {result['fcpxml']}")
    if result["music"]:
        console.print(f"Music with dips under speech: {result['music']}")
    console.print("In Resolve: File > Import > Timeline, and choose the .fcpxml file.")


# Directing is deciding: the planning model reads what the scan found (all of it text) and
# decides what the film is about, then the film is built. A film told through what people say
# also has its script written from every line spoken; between reading what was said and writing
# the script, the clips the passages want to show get a close look if the scan has not given them one.
DIRECT_STAGES = [("read", "Reading each event", 0.85), ("weigh", "Weighing up the events", 0.1), ("build", "Building the film", 0.05)]
STORY_STAGES = [("read", "Reading each event", 0.3), ("weigh", "Weighing up the events", 0.04), ("script", "Reading what was said", 0.3),
                ("look", "Looking closely at the footage", 0.2), ("film", "Writing the script", 0.12), ("build", "Building the film", 0.04)]


@app.command()
def direct(project: ProjectOpt = None):
    """The considered cut: the planning model reads what the scan found, decides what the
    film is about and which moments tell it, then the edit is built. Run a scan first. Safe to stop and re-run."""
    from . import director, edit, moments, script
    from .runstatus import Status

    proj = _open(project)
    story = proj.settings.get("telling") == "story"
    keepawake.hold()
    st = Status(proj.root / "output" / "direct.json", STORY_STAGES if story else DIRECT_STAGES, say=console.print)
    write, note, enter = st.write, st.note, st.enter
    lock = RunLock(proj.root)
    if not lock.acquire():
        console.print("[red]Another run is already working on this project.[/red]")
        raise typer.Exit(1)
    con = db.connect(proj.db_path)
    try:
        enter("read")
        s = pipeline.summary(con)
        if not s["events"] or not s["visual_done"]:
            raise RuntimeError("Nothing has been scanned yet. Scan the footage first, on the Scan tab.")
        lvl = pipeline.level(proj.settings)
        note(f"Working from a {lvl} scan: {s['described']:,} clips and photos watched, {s['looked']:,} clips looked at closely, "
             f"{s['speech_minutes']:,.0f} minutes of speech, {s['people']} people")
        if s["visual_pending"] or s["speech_pending"]:
            note(f"{s['visual_pending'] + s['speech_pending']:,} scanning steps are still to do and those files are left out for now: "
                 "scan again to bring them in")

        def look(ids: list[int]) -> None:
            moments.look_at(con, proj.root, proj.settings, ids, write, note)

        d = director.direct(con, proj.root, proj.settings, write, note, enter)
        console.print(f"Director ({d['model']}): {d['events']} events weighed" + (f", [red]{d['failed']} failed[/red]" if d["failed"] else ""))
        if d["problem"]:
            note(d["problem"])
        proj.settings["story"] = d["story"]
        written = None
        if story:
            enter("script")
            written = script.write(con, proj.settings, director._brief(proj.settings, con), write, note, look=look, enter=enter, music=bool(proj.music))
            if written["problem"]:
                note(written["problem"])
            if written["outline"]:
                proj.settings["story"] = written["outline"]
        proj.save()
        enter("build")
        edit.build(con, proj.root, proj.settings)
        s = edit.stats(edit.load(con))
        note(f"The film: {s['seconds'] / 60:.1f} minutes in {s['items']} shots")
        biggest = director.screen_time(con)[:6]
        if biggest:
            note("Most screen time: " + "; ".join(f"{title} ({secs / 60:.1f} min)" for title, secs in biggest))
    except Exception as exc:
        st.fail(exc)
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    finally:
        con.close()
        archive.mark_unsaved(proj.root)
        lock.release()
    st.finish(minutes=s["seconds"] / 60, shots=s["items"], headline=d["headline"], left_out=d["left_out"],
              events=d["events"], story=proj.settings["story"], passages=len(written["passages"]) if written else None)
    console.print(f"Film: {s['seconds'] / 60:.1f} minutes, {s['items']} shots")


REVISE_STAGES = [("ask", "Reading the cut and what you asked for", 0.9), ("build", "Making the changes", 0.1)]


@app.command()
def revise(
    request: Annotated[Optional[str], typer.Argument(help='The changes, in words: "Bring back the shot of the candles being blown out".')] = None,
    from_file: Annotated[Optional[Path], typer.Option("--from-file", help="Read the changes from this text file instead.")] = None,
    project: ProjectOpt = None,
):
    """Change the cut you have by saying what you want: a shot brought back, something shown at a
    particular time, a shot taken out or moved. Only those changes are made; the rest of the film
    stays as it is. Its progress shows on the Film tab, like Direct's."""
    import json

    from . import edit
    from . import revise as revise_mod
    from .runstatus import Status

    if from_file is not None:
        request = from_file.read_text(encoding="utf-8")
    request = (request or "").strip()
    if not request:
        console.print("[red]Say what to change.[/red]")
        raise typer.Exit(1)
    proj = _open(project)
    path = proj.root / "output" / "direct.json"
    # What the film's last Direct decided stays on show beside the changes made since.
    try:
        before = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    keepawake.hold()
    st = Status(path, REVISE_STAGES, say=console.print, revising=True, summary=before.get("summary"))  # kept if it stops
    st.notes = list((before.get("notes") or [])[-80:])
    lock = RunLock(proj.root)
    if not lock.acquire():
        console.print("[red]Another run is already working on this project.[/red]")
        raise typer.Exit(1)
    con = db.connect(proj.db_path)
    try:
        st.enter("ask")
        st.note(f"You asked: {request}")

        def progress(part: float, message: str) -> None:
            if part >= 0.9 and st.stage == "ask":
                st.enter("build")
            st.write(part, message)

        done = revise_mod.revise(con, proj.settings, request, progress, st.note)
        s = edit.stats(edit.load(con))
        st.note(f"The film: {s['seconds'] / 60:.1f} minutes in {s['items']} shots")
    except Exception as exc:
        st.fail(exc)
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    finally:
        con.close()
        archive.mark_unsaved(proj.root)
        lock.release()
    st.finish(**{**(before.get("summary") or {}), "minutes": s["seconds"] / 60, "shots": s["items"],
                 "revised": {"asked": request, **done}})
    console.print(f"{done['made']} {'change' if done['made'] == 1 else 'changes'} made. Film: {s['seconds'] / 60:.1f} minutes, {s['items']} shots")


@app.command()
def save(
    project: ProjectOpt = None,
    to: Annotated[Optional[Path], typer.Argument(help="Where to write the .avdp file (default: next to the project folder).")] = None,
):
    """Save the project as a single .avdp file: settings, library and preview cache in one zip."""
    from . import archive

    proj = _open(project)
    with console.status("Packing the project"):
        dest = archive.save(proj, to)
    console.print(f"Saved {dest} ({dest.stat().st_size / 1e6:,.0f} MB)")


@app.command(name="open")
def open_file(
    file: Annotated[Path, typer.Argument(help="An .avdp project file.")],
    replace: Annotated[bool, typer.Option("--replace", help="Overwrite the unpacked copy if one exists.")] = False,
):
    """Open an .avdp project file: it is unpacked into ./projects, ready to work on."""
    from . import archive

    try:
        proj = archive.load(file, Path.cwd(), replace=replace)
    except (FileExistsError, ValueError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    console.print(f"Opened [bold]{proj.name}[/bold] in {proj.root}")


def _not_a_dropped_connection(record: logging.LogRecord) -> bool:
    """On Windows, Python prints a page of error each time the browser drops a connection, as it
    does whenever you move on from a video before it has loaded. Nothing is wrong, so it is left out."""
    return not (record.exc_info and isinstance(record.exc_info[1], (ConnectionResetError, ConnectionAbortedError))
                and "_call_connection_lost" in record.getMessage())


@app.command(name="app")
def run_app(
    project: ProjectOpt = None,
    port: Annotated[int, typer.Option(help="Port to listen on (this computer only).")] = 8765,
    show: Annotated[bool, typer.Option("--open/--no-open", help="Open the app in your browser.")] = True,
):
    """Open the app: browse the library, pick people, pin and exclude clips."""
    import uvicorn

    from .server import create_app

    try:
        proj = find_project(project)
    except FileNotFoundError:
        proj = None  # the app offers to create one
    with socket.socket() as probe:  # if the usual port is taken, let the system pick a free one
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    console.print(f"AI Video Director is running at [bold]{url}[/bold] (this computer only). Press Ctrl+C to stop.")
    if show:
        webbrowser.open(url)
    web = create_app(Path.cwd(), proj)
    logging.getLogger("asyncio").addFilter(_not_a_dropped_connection)
    server = uvicorn.Server(uvicorn.Config(web, host="127.0.0.1", port=port, log_level="warning"))
    web.state.shutdown = lambda: setattr(server, "should_exit", True)  # the Quit button
    server.run()
    console.print("AI Video Director has closed.")
