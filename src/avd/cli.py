"""Command-line interface."""
from __future__ import annotations

import socket
import webbrowser
from pathlib import Path
from typing import Annotated, Iterable, Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from . import archive, db, keepawake, pipeline
from .media import AUDIO_EXT
from .project import Project, find_project, slugify
from .runlock import RunLock

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Turn a year of family photos and videos into a highlights film, entirely on this computer.")
console = Console()
ProjectOpt = Annotated[Optional[Path], typer.Option("--project", "-p", help="Project folder (default: the only one under ./projects).")]
STAGES = ("visual", "speech", "people", "events")  # what "go" runs; "describe" and "voices" are run by "direct"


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
    console.print("Next: [bold]avd go[/bold]")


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


def _ingest(proj: Project) -> None:
    from .ingest import ingest as run

    if not proj.sources:
        console.print("[red]No source folders yet. Add some with: avd add <folder>[/red]")
        raise typer.Exit(1)
    con = db.connect(proj.db_path)
    console.print(f"Scanning {len(proj.sources)} source folders")
    result = run(con, proj.sources, _track, proj.settings.get("date_from") or None, proj.settings.get("date_to") or None)
    console.print(f"Found {result['found']} files: {result['new_or_changed']} new or changed, "
                  f"{result['duplicates']} duplicates, {result['outside']} outside the project's dates, {result['missing']} no longer on disk")
    for why in result["unreachable"]:
        console.print(f"[yellow]Skipped for now: {why} Its files keep what was learned about them and are analysed once it can be read.[/yellow]")
    con.close()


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
    if stage != "all" and stage not in STAGES + ("describe", "sounds"):
        console.print(f"[red]Unknown stage '{stage}'. Choose from: {', '.join(STAGES)}, all[/red]")
        raise typer.Exit(1)
    _analyze(proj, STAGES if stage == "all" else (stage,), limit)


def _visual_and_speech(proj: Project, limit: Optional[int]) -> None:
    """Pictures on the processor and speech on the graphics card, at the same time."""
    import threading

    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn())
    result: dict = {}
    with Progress(*columns, console=console) as progress:
        def track(items, total, description):
            if not total:
                yield from items
                return
            task = progress.add_task(description, total=total)
            for item in items:
                yield item
                progress.advance(task)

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
    console.print(f"Visual analysis: {r['processed']} files" + (f", [red]{r['failed']} failed[/red]" if r["failed"] else ""))
    if "error" in result:
        raise result["error"]
    s = result["speech"]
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
        elif stage == "events":
            console.print(f"Events: {pipeline.run_events(proj, con)}")
    con.close()


@app.command()
def go(
    project: ProjectOpt = None,
    limit: Annotated[Optional[int], typer.Option(help="Only analyse this many files per stage (for a quick trial).")] = None,
    show: Annotated[bool, typer.Option("--open/--no-open", help="Open the report when done.")] = True,
):
    """Do everything: ingest, analyse, and build the report. Safe to stop and re-run."""
    proj = _open(project)
    keepawake.hold()  # hours of work: do not let the computer doze off
    lock = RunLock(proj.root)
    if not lock.acquire():
        console.print("[red]Another run is already working on this project.[/red]")
        raise typer.Exit(1)
    try:
        _ingest(proj)
        _analyze(proj, STAGES, limit)
        _report(proj, show)
    finally:
        archive.mark_unsaved(proj.root)
        lock.release()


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
        console.print("[red]Nothing to build from yet. Run: avd go[/red]")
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


DIRECT_STAGES = [("voices", "Listening to voices", 0.03), ("watch", "Watching clips and photos", 0.55),
                 ("sounds", "Listening for laughter and reactions", 0.04), ("look", "Looking closely at the moments", 0.17),
                 ("read", "Reading each event", 0.17), ("year", "Weighing up the year", 0.02), ("build", "Building the film", 0.02)]
# A film told through what people say also has its script written, from every line spoken. The
# close look comes between reading what was said and writing the script: it looks at the clips
# the passages want to show.
STORY_STAGES = [("voices", "Listening to voices", 0.03), ("watch", "Watching clips and photos", 0.45),
                ("sounds", "Listening for laughter and reactions", 0.04), ("read", "Reading each event", 0.07),
                ("year", "Weighing up the year", 0.01), ("script", "Reading what was said", 0.2),
                ("look", "Looking closely at the moments", 0.12), ("film", "Writing the script", 0.06), ("build", "Building the film", 0.02)]


@app.command()
def direct(project: ProjectOpt = None):
    """The considered cut: watch every clip, work out who is talking, let the planning model
    decide what the year's film is about, then build the edit. Safe to stop and re-run."""
    import json
    import time

    from . import director, edit, moments, script, voices

    proj = _open(project)
    story = proj.settings.get("telling") == "story"
    stages = STORY_STAGES if story else DIRECT_STAGES
    keepawake.hold()
    out_dir = proj.root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    status = out_dir / "direct.json"
    st = {"stage": "voices", "since": time.time(), "started": time.time(), "done": [], "notes": [], "last": 0.0}

    def write(part: float, message: str, **extra) -> None:
        """Progress for the app: where we are, what has been decided, and how long this step has left."""
        now = time.time()
        if now - st["last"] < 0.5 and not extra:
            return
        st["last"] = now
        before = sum(share for key, _, share in stages if key in st["done"])
        share = next(share for key, _, share in stages if key == st["stage"])
        eta = (now - st["since"]) * (1 - part) / part if 0.04 < part < 1 and now - st["since"] > 5 else None
        status.write_text(json.dumps({
            "fraction": before + share * part, "message": message, "running": True, "stage": st["stage"],
            "stages": [{"key": key, "label": label, "state": "done" if key in st["done"] else "now" if key == st["stage"] else "todo"}
                       for key, label, _ in stages],
            "eta_seconds": eta, "elapsed": now - st["started"], "notes": st["notes"][-80:], **extra}), encoding="utf-8")

    def enter(stage: str) -> None:
        if st["stage"] != stage:
            st["done"].append(st["stage"])
        st["stage"], st["since"] = stage, time.time()
        write(0.0, next(label for key, label, _ in stages if key == stage), entered=stage)

    def note(text: str) -> None:
        st["notes"].append(text)
        console.print(f"  {text}")

    def tracker(items, total, description):
        for i, item in enumerate(items, start=1):
            yield item
            write(i / max(1, total), f"{description}: {i:,} of {total:,}")

    lock = RunLock(proj.root)
    if not lock.acquire():
        console.print("[red]Another run is already working on this project.[/red]")
        raise typer.Exit(1)
    con = db.connect(proj.db_path)
    try:
        enter("voices")
        made = voices.embed(con, tracker)
        found = voices.rebuild(con)
        note(f"{found} voices told apart" + (f" ({made:,} new voice-prints)" if made else ""))
        enter("watch")
        only = None
        if pipeline.quick(proj.settings):  # the most promising of each event; a deep scan watches everything
            only = pipeline.quick_picks(con, proj.root, int(proj.settings.get("quick_per_event", 1)), int(proj.settings.get("quick_describe", 300)))
        r = pipeline.run_describe(proj, con, tracker, say=console.print, only=only)
        seen = pipeline.summary(con)["described"]
        note(f"{seen:,} clips and photos described" + (f" ({r['processed']:,} new this time)" if r["processed"] else " (all from earlier)")
             + (f"; {r['failed']} could not be read" if r["failed"] else ""))
        enter("sounds")
        try:
            r = pipeline.run_sounds(proj, con, tracker)
            heard = con.execute("SELECT COUNT(*) FROM sounds WHERE label != 'sudden loud sound'").fetchone()[0]
            note(f"{heard:,} laughs, shrieks, cheers and other sounds heard" + (f" ({r['processed']:,} clips listened to now)" if r["processed"] else "")
                 + (f"; {r['failed']} could not be read" if r["failed"] else ""))
        except Exception as exc:  # the sound model could not be fetched or run: carry on without it
            note(f"Could not listen for reactions ({type(exc).__name__}: {exc}); carrying on without")

        def look(ids: list[int]) -> None:
            moments.look_at(con, proj.root, proj.settings, ids, write, note)

        if not story:
            enter("look")
            look(moments.picks_for_highlights(con, edit.candidates(con, proj.root), *moments.caps(proj.settings)))
        enter("read")
        d = director.direct(con, proj.root, proj.settings, write, note, enter)
        console.print(f"Director ({d['model']}): {d['events']} events weighed" + (f", [red]{d['failed']} failed[/red]" if d["failed"] else ""))
        if d["problem"]:
            note(d["problem"])
        proj.settings["story"] = d["story"]
        written = None
        if story:
            enter("script")
            written = script.write(con, proj.settings, director._brief(proj.settings, con), write, note, look=look, enter=enter)
            if written["problem"]:
                note(written["problem"])
            if written["outline"]:
                proj.settings["story"] = written["outline"]
        proj.save()
        enter("build")
        edit.build(con, proj.root, proj.settings)
        s = edit.stats(edit.load(con))
        note(f"The film: {s['seconds'] / 60:.1f} minutes in {s['items']} shots")
    except Exception as exc:
        status.write_text(json.dumps({"fraction": 0.0, "message": f"{type(exc).__name__}: {exc}", "error": True, "running": False,
                                      "notes": st["notes"][-80:]}), encoding="utf-8")
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    finally:
        con.close()
        archive.mark_unsaved(proj.root)
        lock.release()
    st["done"].append("build")
    status.write_text(json.dumps({
        "fraction": 1.0, "message": "Done", "done": True, "running": False, "elapsed": time.time() - st["started"],
        "stages": [{"key": key, "label": label, "state": "done"} for key, label, _ in stages], "notes": st["notes"][-80:],
        "summary": {"minutes": s["seconds"] / 60, "shots": s["items"], "headline": d["headline"], "left_out": d["left_out"],
                    "events": d["events"], "story": proj.settings["story"],
                    "passages": len(written["passages"]) if written else None}}), encoding="utf-8")
    console.print(f"Film: {s['seconds'] / 60:.1f} minutes, {s['items']} shots")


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
    server = uvicorn.Server(uvicorn.Config(web, host="127.0.0.1", port=port, log_level="warning"))
    web.state.shutdown = lambda: setattr(server, "should_exit", True)  # the Quit button
    server.run()
    console.print("AI Video Director has closed.")
