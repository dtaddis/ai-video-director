"""The local app: a small web server that only answers on this computer.
It serves the browser UI and an API over the project's library."""
from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import archive, audio, colour, db, drives, edit, highlights, llm, pipeline, recorder, render
from . import script as script_mod
from . import events as events_mod
from . import ingest as ingest_mod
from . import people as people_mod
from .media import AUDIO_EXT
from .project import CONFIG_NAME, Project, remember, slugify
from .runlock import is_running

STATIC = Path(__file__).parent / "static"
mimetypes.add_type("image/webp", ".webp")  # preview frames; Windows' own table may not know it
# Requests that do not change the project itself: saving, opening, choosing files, starting or watching jobs, exporting.
QUIET_PATHS = ("/api/project/", "/api/pick", "/api/run", "/api/edit/render", "/api/edit/export", "/api/smart", "/api/highlights/export",
               "/api/projects", "/api/open")
BROWSER_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


class NewProject(BaseModel):
    name: str


class OpenProject(BaseModel):
    slug: str


class PathChange(BaseModel):
    add: str | None = None
    remove: str | None = None


class Pick(BaseModel):
    kind: str  # 'folder' | 'save' | 'project' | 'audio' | 'highlights'


class Choice(BaseModel):
    ids: list[int]
    choice: str | None  # 'pin' | 'exclude' | None


class Flag(BaseModel):
    ids: list[int]
    on: bool


class HighlightSkip(BaseModel):
    key: str  # the period, as /api/highlights names it
    skip: bool


class HighlightToggle(BaseModel):
    ids: list[int]
    on: bool
    pick: bool = False  # whether the app picked these itself: turning a pick back on just returns it to the app


class Trim(BaseModel):
    id: int
    trim_in: float | None = None
    trim_out: float | None = None


class PersonEdit(BaseModel):
    name: str | None = None
    tier: str | None = None  # 'star' | 'costar' | 'character' | 'extra' | None
    hidden: bool | None = None


class MergeRequest(BaseModel):
    ids: list[int]
    name: str | None = None


class RunAction(BaseModel):
    action: str  # 'start' | 'stop'; for Direct also 'revise', with the changes asked for in `request`
    request: str | None = None


class BuildRequest(BaseModel):
    target_minutes: float | None = None


class ItemEdit(BaseModel):
    id: int
    src_in: float
    src_out: float


class ItemSound(BaseModel):
    id: int
    sound: str | None = None  # None: follow the film's mix | 'muted' | 'mixed' (with the music) | 'alone' (no music)


class ItemMic(BaseModel):
    id: int
    mic: str | None = None  # None: whichever is clearer | 'camera' | 'recorder' (a separate recording)


class Look(BaseModel):
    id: int  # a clip in the library
    look: str | None = None  # None: what was found | 'log' (correct its flat colour) | 'plain' (leave it)


class ItemLock(BaseModel):
    id: int
    locked: bool | None = None
    anchor: str | None = None  # 'start' | 'end' | 'none'; leave out to keep as is


class ItemMove(BaseModel):
    id: int
    to: int  # the place it should take among the shots, counting from 0


class ItemAdd(BaseModel):
    media_id: int


class DroppedFolder(BaseModel):
    name: str
    children: list[str] = []


class ProjectFile(BaseModel):
    path: str | None = None
    replace: bool = False


class OutputName(BaseModel):
    name: str  # a file in the project's output folder


class ItemId(BaseModel):
    id: int


class ItemRemove(BaseModel):
    id: int
    never: bool = False  # also mark the whole file "don't use"


class RenderRequest(BaseModel):
    action: str  # 'start' | 'stop'
    seconds: float | None = None
    preview: bool = False  # a small quick file rather than the finished one


class VoiceEdit(BaseModel):
    name: str | None = None
    camera: bool | None = None  # this voice is the person filming


class FilmedBy(BaseModel):
    media_ids: list[int]
    name: str | None = None  # who held the camera; empty for the usual person


class Settings(BaseModel):
    name: str | None = None  # the project's name
    brief: str | None = None
    mood: str | None = None
    target_minutes: float | None = None
    date_from: str | None = None
    date_to: str | None = None
    resolution: str | None = None
    aspect: str | None = None
    quality: str | None = None
    codec: str | None = None
    start_card: bool | None = None
    start_text: str | None = None
    end_card: bool | None = None
    end_text: str | None = None
    end_card_photo: bool | None = None
    end_photo: int | None = None
    card_font: str | None = None  # an installed font file for the title cards; empty for the default
    photo_highlights: bool | None = None  # show the Photos tab
    highlights_count: int | None = None
    highlights_period: str | None = None
    highlights_moments: int | None = None
    frame_rate: int | None = None
    photo_share: float | None = None
    speech_share: float | None = None
    mixed_share: float | None = None  # video with its own sound mixed with the music
    music_db: float | None = None
    duck_db: float | None = None
    broll_gain_db: float | None = None  # a clip's own sound under music-led video, against speech
    speech_db: float | None = None
    better_sound: bool | None = None  # separate recordings stand in for the camera's sound where they are clearer
    fix_log: bool | None = None  # flat drone footage gets normal colour
    event_fades: bool | None = None
    crossfades: str | None = None
    telling: str | None = None  # 'highlights' (music-led) | 'story' (told through what is said)
    story_share: float | None = None  # in a story, the share of the film that is people speaking
    scan_level: str | None = None  # 'quick' | 'standard' | 'deep': how thoroughly the Scan tab goes through the footage
    planner_model: str | None = None
    planner_provider: str | None = None  # 'local' | 'claude' | 'openai'
    cloud_model: str | None = None
    openai_model: str | None = None


class SplitRequest(BaseModel):
    person_id: int
    move: list[int]  # faces that are someone else
    keep: list[int] = []  # faces you saw and left: they are this person
    name: str | None = None  # who the others are; empty for someone not yet named


class QuitRequest(BaseModel):
    stop: bool = False  # also stop analysis, Direct or a render still running; otherwise they finish on their own


class CloudKey(BaseModel):
    key: str | None = None
    provider: str = "claude"  # 'claude' | 'openai'


class CoverRemove(BaseModel):
    id: int
    index: int | None = None  # which cutaway; None takes them all away


SETTING_KEYS = tuple(Settings.model_fields)[1:]  # everything but the name, which lives on the project itself


class ExportRequest(BaseModel):
    folder: str | None = None


def _folder_label(path: str, roots: list[Path]) -> str:
    parent = Path(path).parent
    for root in roots:
        try:
            return (Path(root.name) / parent.relative_to(root)).as_posix()
        except ValueError:
            continue
    return parent.as_posix()


def create_app(workspace: Path, project: Project | None = None) -> FastAPI:
    app = FastAPI(title="AI Video Director", docs_url=None, redoc_url=None, openapi_url=None)
    state: dict = {"project": project, "run": None}
    if project is not None:
        db.connect(project.db_path).close()  # create or migrate once

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Refuse anything not addressed to this machine (guards against DNS rebinding),
        # and anything a foreign web page could send without permission (plain form posts).
        host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost", "testserver"):
            return JSONResponse({"detail": "This app only answers on localhost."}, status_code=403)
        kind = request.headers.get("content-type") or ""
        upload = request.url.path == "/api/music/upload" and kind.startswith("application/octet-stream")
        if request.method not in ("GET", "HEAD") and not kind.startswith("application/json") and not upload:
            return JSONResponse({"detail": "Requests must be JSON."}, status_code=415)
        response = await call_next(request)
        # Anything that changed the project leaves it with unsaved changes.
        if (request.method == "POST" and response.status_code < 400 and state["project"] is not None
                and not request.url.path.startswith(QUIET_PATHS)):
            archive.mark_unsaved(state["project"].root)
        return response

    def proj() -> Project:
        if state["project"] is None:
            raise HTTPException(409, "No project is open.")
        # Directing runs as its own process and writes what it decided (the story, the script's
        # outline) into the project file. Pick that up, or the app shows, and later saves back,
        # settings from before the run.
        cfg = state["project"].root / CONFIG_NAME
        try:
            stamp = cfg.stat().st_mtime_ns
            if state.get("loaded") != (state["project"].root, stamp):
                state["project"] = Project.load(state["project"].root)
                state["loaded"] = (state["project"].root, stamp)
        except (OSError, ValueError):
            pass  # moved, or caught half-written: keep what is open
        if state.get("remembered") != state["project"].root:  # whichever project is in use is the one reopened next time
            remember(state["project"])
            state["remembered"] = state["project"].root
        return state["project"]

    def con():
        return db.connect(proj().db_path, init=False)

    def media_row(c, media_id: int):
        row = c.execute("SELECT * FROM media WHERE id = ?", (media_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "No such file in the library.")
        return row

    def running() -> bool:
        run = state["run"]
        return (run is not None and run.poll() is None) or is_running(proj().root)

    # ---------------------------------------------------------------- projects

    def projects() -> list[dict]:
        out = []
        for cfg in sorted((workspace / "projects").glob(f"*/{CONFIG_NAME}")):
            try:
                out.append({"slug": cfg.parent.name, "name": Project.load(cfg.parent).name})
            except (OSError, ValueError, KeyError):
                continue
        return out

    @app.get("/api/state")
    def get_state():
        p = state["project"]
        info = None
        if p is not None:
            c = con()
            info = {"name": p.name, "slug": p.root.name, "root": str(p.root), "sources": p.sources, "music": p.music,
                    "summary": pipeline.summary(c), "running": running(),
                    "unsaved": archive.is_unsaved(p.root), "file": p.settings.get("file") or "",
                    "settings": {k: p.settings[k] for k in SETTING_KEYS},
                    "defaults": {"start_text": render.card_text(p, "start") if not p.settings["start_text"] else "",
                                 "end_text": render.card_text(p, "end") if not p.settings["end_text"] else ""},
                    "options": {"resolutions": list(render.RESOLUTIONS), "aspects": list(render.ASPECTS), "qualities": list(render.QUALITIES),
                                "codecs": render.available_codecs(), "size": list(render.output_size(p.settings)),
                                "look": {"curve": colour.curve(), "saturation": colour.SATURATION}}}
            c.close()
        return {"project": info, "projects": projects()}

    @app.post("/api/projects")
    def new_project(body: NewProject):
        name = body.name.strip()
        if not name:
            raise HTTPException(400, "Give the project a name.")
        root = workspace / "projects" / slugify(name)
        if (root / CONFIG_NAME).exists():
            raise HTTPException(400, "A project with that name already exists.")
        p = Project(root=root, name=name)
        p.save()
        db.connect(p.db_path).close()
        state["project"] = p
        return get_state()

    @app.post("/api/open")
    def open_project(body: OpenProject):
        root = workspace / "projects" / Path(body.slug).name
        if not (root / CONFIG_NAME).exists():
            raise HTTPException(404, "No such project.")
        state["project"] = Project.load(root)
        db.connect(state["project"].db_path).close()
        return get_state()

    def busy() -> list[str]:
        """What is still working in the background, in plain words."""
        out = []
        for key, what in (("run", "the scan"), ("direct", "Direct"), ("render", "a render")):
            run = state.get(key)
            if run is not None and run.poll() is None:
                out.append(what)
        return out

    @app.post("/api/quit")
    def quit_app(body: QuitRequest, tasks: BackgroundTasks):
        """Close the app. Work still running in the background is stopped only if asked; left
        alone, it finishes and the app shows the result next time it opens."""
        working = busy()
        if body.stop:
            for key in ("run", "direct", "render"):
                run = state.get(key)
                if run is not None and run.poll() is None:
                    run.terminate()
        # After the answer has gone back, so the page hears that the app is closing.
        tasks.add_task(getattr(app.state, "shutdown", None) or (lambda: None))
        return {"quitting": True, "left_running": [] if body.stop else working}

    @app.get("/api/busy")
    def busy_now():
        return {"busy": busy()}

    @app.post("/api/project/save")
    def save_project(body: ProjectFile):
        """Pack the open project into a single .avdp file."""
        if running():
            raise HTTPException(409, "Wait for the scan or Direct to finish before saving.")
        p = proj()
        target = body.path.strip().strip('"') if body.path else p.settings.get("file")
        if target:
            p.settings["file"] = str(Path(target) if str(target).lower().endswith(archive.EXTENSION) else Path(str(target) + archive.EXTENSION))
        dest = archive.save(p, Path(p.settings["file"]) if p.settings.get("file") else None)
        if p.settings.get("file") != str(dest):
            p.settings["file"] = str(dest)
            p.save()
        return {"path": str(dest), "megabytes": round(dest.stat().st_size / 1e6, 1)}

    @app.post("/api/project/open")
    def open_project_file(body: ProjectFile):
        """Unpack an .avdp file and switch to it."""
        if not body.path:
            raise HTTPException(400, "Choose a project file.")
        source = Path(body.path.strip().strip('"'))
        if not source.is_file():
            raise HTTPException(400, f"No such file: {source}")
        # The unpacked working copy of that file, if there is one, is replaced by the file's
        # contents: but never silently when it holds changes that were not saved.
        target = workspace / "projects" / slugify(source.stem)
        if target.exists() and archive.is_unsaved(target) and not body.replace:
            raise HTTPException(409, "The copy of that project on this computer has unsaved changes. Opening the file would discard them.")
        try:
            opened = archive.load(source, workspace, replace=True)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(400, f"That file could not be opened: {exc}")
        opened.settings["file"] = str(source)
        opened.save()
        (opened.root / archive.UNSAVED).unlink(missing_ok=True)
        state["project"] = opened
        db.connect(opened.db_path).close()
        return get_state()

    @app.post("/api/sources")
    def change_sources(body: PathChange):
        p = proj()
        if body.add:
            folder = Path(body.add.strip().strip('"')).resolve()
            if not folder.is_dir():
                raise HTTPException(400, f"Not a folder: {folder}")
            if str(folder) not in p.sources:
                p.sources.append(str(folder))
        if body.remove and body.remove in p.sources:
            p.sources.remove(body.remove)
        p.save()
        return get_state()

    @app.post("/api/music")
    def change_music(body: PathChange):
        p = proj()
        if body.add:
            f = Path(body.add.strip().strip('"')).resolve()
            if not f.is_file() or f.suffix.lower() not in AUDIO_EXT:
                raise HTTPException(400, f"Not an audio file: {f}")
            if str(f) not in p.music:
                p.music.append(str(f))
        if body.remove and body.remove in p.music:
            p.music.remove(body.remove)
        p.save()
        return get_state()

    @app.get("/music/{index}")
    def music_file(index: int):
        """One of the project's music tracks, for playing the timeline. Only tracks in the project, by position."""
        p = proj()
        if not 0 <= index < len(p.music):
            raise HTTPException(404, "No such track.")
        why = drives.problem(p.music[index])
        if why:
            raise HTTPException(404, why)
        f = Path(p.music[index])
        return FileResponse(f, media_type=mimetypes.guess_type(f.name)[0] or "application/octet-stream")

    @app.post("/api/music/upload")
    async def upload_music(request: Request, name: str):
        """Take a dropped audio file and keep a copy with the project (a web page cannot say where a dropped file lives)."""
        p = proj()
        safe = Path(name).name
        if Path(safe).suffix.lower() not in AUDIO_EXT:
            raise HTTPException(400, f"{safe} is not an audio file the app can use.")
        data = await request.body()
        if not data or len(data) > 600_000_000:
            raise HTTPException(400, "That file is empty or too large.")
        folder = p.root / "music"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / safe).write_bytes(data)
        if str(folder / safe) not in p.music:
            p.music.append(str(folder / safe))
        p.save()
        return get_state()

    @app.post("/api/sources/find")
    def find_dropped_folder(body: DroppedFolder):
        """A dropped folder arrives with its name and contents but not its location. Look for it near
        the folders already added, then in the usual places, and add it if exactly one folder matches."""
        p = proj()
        wanted, inside = body.name.strip(), [c for c in body.children[:8] if c]
        if not wanted or "/" in wanted or "\\" in wanted:
            raise HTTPException(400, "That does not look like a folder.")
        roots: list[tuple[Path, int]] = []
        for src in p.sources:
            for up, depth in ((Path(src).parent, 1), (Path(src).parent.parent, 2)):
                roots.append((up, depth))
        home = Path.home()
        roots += [(home / n, 3) for n in ("Pictures", "Videos", "Desktop", "Downloads", "Documents")] + [(home, 1)]
        if sys.platform == "win32":
            import string

            roots += [(Path(f"{letter}:/"), 2) for letter in string.ascii_uppercase if drives.exists(f"{letter}:/")]
        matches, deadline = [], time.time() + 8

        def search(folder: Path, depth: int) -> None:
            if time.time() > deadline or len(matches) > 1:
                return
            try:
                entries = [e for e in folder.iterdir() if e.is_dir() and not e.name.startswith((".", "$"))]
            except OSError:
                return
            for e in entries:
                if e.name == wanted and all((e / c).exists() for c in inside) and e.resolve() not in matches:
                    matches.append(e.resolve())
                elif depth > 1:
                    search(e, depth - 1)

        seen = set()
        for root, depth in roots:
            if drives.exists(root) and root not in seen and len(matches) < 2:
                seen.add(root)
                search(root, depth)
        if len(matches) != 1:
            why = "could not be found" if not matches else "matches more than one place"
            raise HTTPException(404, f"The folder “{wanted}” {why}. A web page is not told where a dropped folder lives, so use “Add folder…” for this one.")
        if str(matches[0]) not in p.sources:
            p.sources.append(str(matches[0]))
            p.save()
        return get_state()

    @app.post("/api/pick")
    def pick(body: Pick):
        """Show the operating system's own folder or file chooser and return what was picked."""
        if body.kind == "folder":
            code = "p = filedialog.askdirectory(title='Choose a folder of photos and videos'); print(p)"
        elif body.kind == "save":
            start = slugify(state["project"].name) if state["project"] else "project"
            code = (f"p = filedialog.asksaveasfilename(title='Save project as', defaultextension='.avdp', initialfile={start!r}, "
                    "filetypes=[('AI Video Director project', '*.avdp')]); print(p)")
        elif body.kind == "project":
            code = "p = filedialog.askopenfilename(title='Open a project file', filetypes=[('AI Video Director project', '*.avdp')]); print(p)"
        elif body.kind == "highlights":  # where to copy the photo highlights: opens where they went last time
            p = state["project"]
            start = str((p.settings.get("highlights_folder") or p.root) if p else Path.home())
            code = (f"p = filedialog.askdirectory(title='Choose where to copy the photo highlights', initialdir={start!r}, mustexist=False);"
                    " print(p)")
        elif body.kind == "audio":
            code = ("ps = filedialog.askopenfilenames(title='Choose music tracks', filetypes=[('Audio', '*.mp3 *.m4a *.aac *.wav *.flac *.ogg *.opus *.wma')]);"
                    " print('\\n'.join(ps))")
        else:
            raise HTTPException(400, "Unknown picker.")
        script = f"import tkinter\nfrom tkinter import filedialog\nr = tkinter.Tk(); r.withdraw(); r.attributes('-topmost', True)\n{code}"
        try:
            done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return {"paths": []}
        if done.returncode != 0:
            raise HTTPException(500, "The file chooser could not be opened. Paste the path instead.")
        return {"paths": [line for line in done.stdout.splitlines() if line.strip()]}

    # ---------------------------------------------------------------- scanning

    def run_status(key: str, name: str) -> dict:
        """How a scan or Direct is getting on, from the file it writes as it goes."""
        p = proj()
        run = state.get(key)
        info = {"fraction": 0.0, "message": ""}
        status = p.root / "output" / f"{name}.json"
        if status.exists():
            try:
                info = json.loads(status.read_text(encoding="utf-8"))
            except ValueError:
                pass
        # Running if this app started it, or if it was started from a terminal (it holds the project's lock).
        active = (run is not None and run.poll() is None) or (bool(info.get("running")) and is_running(p.root))
        if not active and info.get("running"):
            info = {**info, "running": False, "stopped": True,
                    "message": "Stopped. Press the button to carry on from where it left off."}
        info["running"] = active
        return info

    def other_run(key: str) -> str | None:
        """What else is working on the project, if anything: a scan and Direct never run together."""
        other, what = ("direct", "Direct") if key == "run" else ("run", "the scan")
        run = state.get(other)
        if (run is not None and run.poll() is None) or is_running(proj().root):
            return f"Wait for {what} to finish first." if run is not None and run.poll() is None else "Something else is working on this project."
        return None

    @app.post("/api/run")
    def run(body: RunAction):
        """Start or stop a scan of the footage, at the project's level."""
        p = proj()
        if body.action == "start":
            if state["run"] is not None and state["run"].poll() is None:
                raise HTTPException(409, "The scan is already running.")
            if why := other_run("run"):
                raise HTTPException(409, why)
            if not p.sources:
                raise HTTPException(400, "Add at least one folder first, on the Project tab.")
            (p.root / "output").mkdir(parents=True, exist_ok=True)
            (p.root / "output" / "scan.json").write_text(json.dumps({"fraction": 0.0, "message": "Starting", "running": True,
                                                                     "level": pipeline.level(p.settings)}), encoding="utf-8")
            log = open(p.root / "run.log", "w", encoding="utf-8")
            state["run"] = subprocess.Popen(
                [sys.executable, "-m", "avd", "scan", "--project", str(p.root)],
                stdout=log, stderr=subprocess.STDOUT, cwd=str(workspace),
            )
        elif body.action == "stop":
            if state["run"] is not None and state["run"].poll() is None:
                state["run"].terminate()
        else:
            raise HTTPException(400, "Unknown action.")
        return progress()

    @app.get("/api/progress")
    def progress():
        """The scan: how far it has got, what it has found, and how long each level would take from here."""
        p = proj()
        c = con()
        s = pipeline.summary(c)
        est = {lvl: round(sum(parts.values())) for lvl, parts in pipeline.estimates(c).items()}
        c.close()
        scan = run_status("run", "scan")
        return {"running": running(), "scanning": scan["running"], "summary": s, "scan": scan, "estimates": est,
                "level": pipeline.level(p.settings)}

    # ---------------------------------------------------------------- library

    @app.get("/api/library")
    def library():
        p = proj()
        c = con()
        roots = [Path(s) for s in p.sources]
        thumbs: dict[int, list[str]] = {}
        for r in c.execute("SELECT media_id, path FROM thumbs ORDER BY media_id, t"):
            thumbs.setdefault(r["media_id"], []).append(r["path"])
        speech = dict(c.execute("SELECT media_id, SUM(t1 - t0) FROM speech GROUP BY 1").fetchall())
        seen: dict[int, list[int]] = {}
        for r in c.execute("SELECT DISTINCT media_id, person_id FROM faces WHERE person_id IS NOT NULL"):
            seen.setdefault(r["media_id"], []).append(r["person_id"])
        folders: dict[str, int] = {}
        items = []
        for r in c.execute(
            f"SELECT m.*, v.sharpness FROM media m LEFT JOIN visual v ON v.media_id = m.id WHERE {db.ACTIVE} ORDER BY m.captured_at, m.id"
        ):
            label = _folder_label(r["path"], roots)
            frames = thumbs.get(r["id"], [])
            items.append({
                "id": r["id"], "k": "v" if r["kind"] == "video" else "p", "t": r["captured_at"],
                "f": folders.setdefault(label, len(folders)), "d": r["duration"], "w": r["width"], "h": r["height"],
                "c": r["choice"], "cal": r["calendar"], "th": frames[len(frames) // 2] if frames else None, "n": len(frames),
                "sp": round(speech.get(r["id"], 0) or 0, 1), "pe": seen.get(r["id"], []), "o": r["origin"], "ds": r["date_source"],
                "lg": int(colour.is_log(r, p.settings)),
            })
        c.close()
        return {"folders": list(folders), "items": items}

    @app.get("/api/media/{media_id}")
    def media_detail(media_id: int):
        from .voices import Speakers

        c = con()
        r = media_row(c, media_id)
        speakers = Speakers(c)
        v = c.execute("SELECT * FROM visual WHERE media_id = ?", (media_id,)).fetchone()
        out = {
            "id": r["id"], "name": Path(r["path"]).name, "path": r["path"], "kind": r["kind"], "captured_at": r["captured_at"],
            "date_source": r["date_source"], "origin": r["origin"], "camera": r["camera"], "width": r["width"], "height": r["height"],
            "duration": r["duration"], "size": r["size"], "choice": r["choice"], "trim_in": r["trim_in"], "trim_out": r["trim_out"],
            "browser_image": Path(r["path"]).suffix.lower() in BROWSER_IMAGES,
            "thumbs": [{"t": t["t"], "path": t["path"]} for t in c.execute("SELECT t, path FROM thumbs WHERE media_id = ? ORDER BY t", (media_id,))],
            "speech": [{"t0": s["t0"], "t1": s["t1"], "text": s["text"], "speaker": speakers.label(media_id, s["voice_id"], s["speaker"])}
                       for s in c.execute("SELECT t0, t1, text, speaker, voice_id FROM speech WHERE media_id = ? ORDER BY t0", (media_id,))],
            "filmed_by": r["filmed_by"], "log": colour.is_log(r, proj().settings), "look": r["look"],
            "described": [json.loads(d["data"]) for d in c.execute("SELECT data FROM described WHERE media_id = ? ORDER BY t0", (media_id,))],
            "people": [p["person_id"] for p in c.execute("SELECT DISTINCT person_id FROM faces WHERE media_id = ? AND person_id IS NOT NULL", (media_id,))],
            "sharpness": v["sharpness"] if v else None, "shake": v["shake"] if v else None, "motion": v["motion"] if v else None,
        }
        c.close()
        return out

    @app.get("/api/search")
    def search(q: str):
        """Files whose name, folder or spoken words contain the text."""
        like = f"%{q.strip()}%"
        c = con()
        ids = {r[0] for r in c.execute("SELECT id FROM media WHERE path LIKE ?", (like,))}
        ids |= {r[0] for r in c.execute("SELECT DISTINCT media_id FROM speech WHERE text LIKE ?", (like,))}
        ids |= {r[0] for r in c.execute("SELECT DISTINCT media_id FROM described WHERE data LIKE ?", (like,))}
        c.close()
        return {"ids": sorted(ids)}

    @app.post("/api/choice")
    def set_choice(body: Choice):
        if body.choice not in ("pin", "exclude", None):
            raise HTTPException(400, "Choice must be pin, exclude or nothing.")
        c = con()
        c.executemany("UPDATE media SET choice = ? WHERE id = ?", [(body.choice, i) for i in body.ids])
        c.commit()
        c.close()
        return {"updated": len(body.ids)}

    @app.post("/api/trim")
    def set_trim(body: Trim):
        """Remember which part of a video you want used. Either end may be left open."""
        if body.trim_in is not None and body.trim_out is not None and body.trim_out <= body.trim_in:
            raise HTTPException(400, "The end must come after the start.")
        c = con()
        media_row(c, body.id)
        c.execute("UPDATE media SET trim_in = ?, trim_out = ? WHERE id = ?", (body.trim_in, body.trim_out, body.id))
        c.commit()
        c.close()
        return {"trim_in": body.trim_in, "trim_out": body.trim_out}

    # ---------------------------------------------------------------- media files

    @app.get("/cache/{rel:path}")
    def cached(rel: str):
        base = (proj().root / "cache").resolve()
        target = (base / rel).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(404)
        return FileResponse(target, headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/quickthumb/{media_id}")
    def quickthumb(media_id: int):
        """A preview for a file analysis has not reached yet, made on demand and kept."""
        import cv2
        import numpy as np

        p = proj()
        out = p.root / "cache" / "quick" / f"{media_id}.jpg"
        if not out.exists():
            c = con()
            r = media_row(c, media_id)
            c.close()
            try:
                if r["kind"] == "video":
                    import av

                    from .media import oriented_bgr

                    with av.open(r["path"]) as container:
                        v = container.streams.video[0]
                        if r["duration"] and r["duration"] > 2:
                            container.seek(int(r["duration"] / 3 * 1e6))
                        img = oriented_bgr(next(container.decode(v)), 480)
                else:
                    from PIL import Image, ImageOps

                    from .ingest import _register_heif

                    _register_heif()
                    with Image.open(r["path"]) as im:
                        im.draft("RGB", (960, 960))
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((480, 480))
                        img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
            except Exception:
                raise HTTPException(404, "No preview available.")
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(buf.tobytes())
        return FileResponse(out, headers={"Cache-Control": "max-age=3600"})

    @app.get("/file/{media_id}")
    def original(media_id: int):
        """The original file, for playback. Only files in the library can be requested, by id."""
        c = con()
        r = media_row(c, media_id)
        c.close()
        path = Path(r["path"])
        why = drives.problem(path)
        if why:
            raise HTTPException(404, why)
        if r["kind"] == "photo" and path.suffix.lower() not in BROWSER_IMAGES:
            # Browsers cannot show HEIC or TIFF: convert once and keep the result.
            from PIL import Image, ImageOps

            from .ingest import _register_heif

            out = proj().root / "cache" / "preview" / f"{media_id}.jpg"
            if not out.exists():
                _register_heif()
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((2560, 2560))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    im.save(out, quality=90)
            return FileResponse(out)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    # ---------------------------------------------------------------- people

    def people_payload(c) -> dict:
        """One entry per person: every face group carrying the same name is that one person."""
        groups: dict[str, list] = {}
        for r in c.execute("SELECT * FROM people ORDER BY n_media DESC, id"):
            groups.setdefault(r["name"] or f"#{r['id']}", []).append(r)
        out = []
        for members in groups.values():
            ids = [m["id"] for m in members]
            marks = ",".join("?" * len(ids))
            n_media = c.execute(f"SELECT COUNT(DISTINCT media_id) FROM faces WHERE person_id IN ({marks})", ids).fetchone()[0]
            out.append({
                "id": ids[0], "ids": ids, "name": members[0]["name"], "tier": people_mod.best_tier(m["tier"] for m in members),
                "hidden": all(bool(m["hidden"]) for m in members), "n_faces": sum(m["n_faces"] or 0 for m in members),
                "n_media": n_media or members[0]["n_media"], "exemplar": members[0]["exemplar"],
                "looks": [m["exemplar"] for m in members[1:4] if m["exemplar"]],
            })
        rank = {t: i for i, t in enumerate(people_mod.TIERS)}
        out.sort(key=lambda x: (rank.get(x["tier"], len(rank)), -x["n_media"]))
        return {"people": out}

    def same_person(c, person_id: int) -> list[int]:
        """The face groups that make up the person this group belongs to."""
        row = c.execute("SELECT name FROM people WHERE id = ?", (person_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "No such person.")
        if not row["name"]:
            return [person_id]
        return [r["id"] for r in c.execute("SELECT id FROM people WHERE name = ?", (row["name"],))]

    def set_people(c, ids: list[int], **fields) -> None:
        if "tier" in fields:
            fields["is_main"] = int(fields["tier"] in ("star", "costar"))
        marks = ",".join("?" * len(ids))
        for column, value in fields.items():
            c.execute(f"UPDATE people SET {column} = ? WHERE id IN ({marks})", [value, *ids])

    @app.get("/api/people")
    def people():
        c = con()
        out = people_payload(c)
        c.close()
        return out

    @app.get("/api/people/{person_id}/faces")
    def person_faces(person_id: int):
        """A spread of this person's faces, to check the grouping and split off any that are someone else."""
        c = con()
        ids = same_person(c, person_id)
        faces = people_mod.faces_of(c, ids)
        looks = [{"id": r["id"], "exemplar": r["exemplar"], "n_faces": r["n_faces"]} for r in
                 c.execute("SELECT * FROM people WHERE id IN ({}) ORDER BY n_faces DESC".format(",".join("?" * len(ids))), ids)]
        c.close()
        return {"faces": [{"id": f["id"], "media_id": f["media_id"], "t": f["t"], "look": f["person_id"]} for f in faces], "looks": looks}

    @app.get("/api/face/{face_id}")
    def face_image(face_id: int):
        p = proj()
        out = p.root / "cache" / "faces" / f"{face_id}.jpg"
        if not out.exists():
            c = con()
            row = c.execute("SELECT * FROM faces WHERE id = ?", (face_id,)).fetchone()
            data = people_mod.face_jpeg(c, p.root, row) if row else None
            c.close()
            if data is None:
                raise HTTPException(404, "No picture of that face.")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        return FileResponse(out, headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/people/split")
    def split_person(body: SplitRequest):
        """Some of a person's faces are someone else. The ticked faces become that person (an
        existing name, a new name, or someone unnamed); the rest stay. Both are remembered."""
        p = proj()
        if not body.move:
            raise HTTPException(400, "Tick the faces that are someone else.")
        c = con()
        try:
            ids = same_person(c, body.person_id)
            marks = ",".join("?" * len(ids))
            mine = {r["id"] for r in c.execute(f"SELECT id FROM faces WHERE person_id IN ({marks})", ids)}
            move = [f for f in body.move if f in mine]
            keep = [f for f in body.keep if f in mine and f not in move]
            if not move:
                raise HTTPException(400, "None of the ticked faces belong to this person any more. Reload the page.")
            current = c.execute(f"SELECT name FROM people WHERE id IN ({marks}) AND name IS NOT NULL", ids).fetchone()
            name = (body.name or "").strip()
            if current and name == current["name"]:
                raise HTTPException(400, "Give the other person a different name.")
            keep_label = current["name"] if current else people_mod.new_label(c)
            c.executemany("INSERT OR REPLACE INTO face_labels (face_id, label) VALUES (?, ?)", [(f, keep_label) for f in keep])
            move_label = name or people_mod.new_label(c)  # read after the insert above, so it differs from keep_label
            c.executemany("INSERT OR REPLACE INTO face_labels (face_id, label) VALUES (?, ?)", [(f, move_label) for f in move])
            shutil.rmtree(p.root / "cache" / "people", ignore_errors=True)  # people are renumbered: their pictures are redone
            people_mod.rebuild(c, p.root, float(p.settings["face_match"]))
            return people_payload(c)
        finally:
            c.close()

    @app.post("/api/people/merge")
    def merge_people(body: MergeRequest):
        """Say that several face groups are one person. They take the name and the highest
        rank any of them already has; with no name among them they get a placeholder to rename."""
        c = con()
        ids = sorted({i for pid in body.ids for i in same_person(c, pid)})
        if len(ids) < 2:
            raise HTTPException(400, "Choose at least two to merge.")
        marks = ",".join("?" * len(ids))
        rows = c.execute(f"SELECT * FROM people WHERE id IN ({marks}) ORDER BY n_media DESC", ids).fetchall()
        name = (body.name or "").strip() or next((r["name"] for r in rows if r["name"]), None) or f"Person {ids[0]}"
        set_people(c, ids, name=name, tier=people_mod.best_tier(r["tier"] for r in rows), hidden=int(all(r["hidden"] for r in rows)))
        c.commit()
        out = people_payload(c)
        c.close()
        return out

    @app.post("/api/people/{person_id}")
    def edit_person(person_id: int, body: PersonEdit):
        """Rename, rank or hide a person. It applies to every face group that is that person;
        giving a name that someone else already has merges the two."""
        c = con()
        ids = same_person(c, person_id)
        fields = body.model_dump(exclude_unset=True)
        if "name" in fields:
            name = (fields["name"] or "").strip() or None
            if name:
                joined = c.execute("SELECT tier, hidden FROM people WHERE name = ? AND id NOT IN ({})".format(",".join("?" * len(ids))), [name, *ids]).fetchall()
                # Faces you sorted when splitting a group follow the person's new name.
                marks = ",".join("?" * len(ids))
                old = c.execute(f"SELECT name FROM people WHERE id IN ({marks}) AND name IS NOT NULL", ids).fetchone()
                if old:
                    c.execute("UPDATE face_labels SET label = ? WHERE label = ?", (name, old["name"]))
                c.execute(f"UPDATE face_labels SET label = ? WHERE label LIKE '~%' AND face_id IN (SELECT id FROM faces WHERE person_id IN ({marks}))",
                          [name, *ids])
                set_people(c, ids, name=name)
                if joined:  # joining an existing person: one rank and one visibility for all of them
                    everyone = same_person(c, person_id)
                    mine = c.execute("SELECT tier FROM people WHERE id = ?", (person_id,)).fetchone()["tier"]
                    set_people(c, everyone, tier=people_mod.best_tier([mine] + [j["tier"] for j in joined]), hidden=int(all(j["hidden"] for j in joined)))
            else:
                set_people(c, [person_id], name=None)
                ids = [person_id]
        ids = same_person(c, person_id)
        if "tier" in fields:
            if fields["tier"] not in (None, *people_mod.TIERS):
                raise HTTPException(400, "Unknown rank.")
            set_people(c, ids, tier=fields["tier"])
        if fields.get("hidden") is not None:
            set_people(c, ids, hidden=int(fields["hidden"]))
        c.commit()
        out = people_payload(c)
        c.close()
        return out

    # ---------------------------------------------------------------- photo highlights

    @app.get("/api/highlights")
    def get_highlights(count: int | None = None, period: str | None = None, moments: int | None = None):
        p = proj()
        if count or period or moments:  # remember the choice with the project
            if count:
                p.settings["highlights_count"] = max(1, min(int(count), 50))
            if period in highlights.PERIODS:
                p.settings["highlights_period"] = period
            if moments:
                p.settings["highlights_moments"] = max(1, min(int(moments), 999))
            p.save()
        c = con()
        shown = int(p.settings.get("highlights_moments") or 20)
        out = highlights.suggest(c, int(p.settings["highlights_count"]), p.settings["highlights_period"], shown,
                                 set(p.settings.get("highlights_skip") or ()))
        c.close()
        return {"periods": out, "count": p.settings["highlights_count"], "period": p.settings["highlights_period"], "moments": shown}

    @app.post("/api/highlights")
    def choose_highlights(body: HighlightToggle):
        """Turn photos on or off over the automatic picks: 1 on, -1 off, 0 back to what the app picked."""
        c = con()
        value = 0 if body.on == body.pick else (1 if body.on else -1)
        c.executemany("UPDATE media SET calendar = ? WHERE id = ?", [(value, i) for i in body.ids])
        c.commit()
        c.close()
        return {"updated": len(body.ids)}

    @app.post("/api/highlights/skip")
    def skip_highlights(body: HighlightSkip):
        """Leave a whole period out of the photo highlights, or put it back. The film is not affected."""
        p = proj()
        mark = f"{p.settings['highlights_period']}:{body.key}"
        left_out = [k for k in (p.settings.get("highlights_skip") or []) if k != mark]
        p.settings["highlights_skip"] = left_out + [mark] if body.skip else left_out
        p.save()
        return {"skipped": body.skip}

    @app.post("/api/highlights/export")
    def export_highlights(body: ExportRequest):
        """Copy the highlights into one folder per period. Originals are never moved or changed."""
        p = proj()
        dest = Path(body.folder.strip().strip('"')) if body.folder else p.root / "photo-highlights"
        if body.folder:  # the chooser opens here next time
            p.settings["highlights_folder"] = str(dest)
            p.save()
        c = con()
        out = highlights.export(c, dest, int(p.settings["highlights_count"]), p.settings["highlights_period"],
                                set(p.settings.get("highlights_skip") or ()))
        c.close()
        return out

    # ---------------------------------------------------------------- the film

    def edit_payload(c) -> dict:
        rows = edit.load(c)
        quiet = edit.quiet_ids(c, rows)
        heard = edit.hearing(c, rows, proj().settings, quiet)
        better = recorder.choose(c, rows, proj().settings)
        flat = {m["id"] for m in c.execute("SELECT id, kind, log, look FROM media WHERE log = 1 OR look = 'log'") if colour.is_log(m, proj().settings)}
        items = []
        for r in rows:
            rec = better.get(r["id"])
            middle = (r["src_in"] + r["src_out"]) / 2 if r["kind"] == "video" else 0.0
            thumb = c.execute("SELECT path FROM thumbs WHERE media_id = ? ORDER BY ABS(t - ?) LIMIT 1", (r["media_id"], middle)).fetchone()
            items.append({
                "id": r["id"], "media_id": r["media_id"], "role": r["role"], "kind": r["kind"], "src_in": r["src_in"], "src_out": r["src_out"],
                "when": r["captured_at"], "manual": bool(r["manual"]), "anchor": r["anchor"], "thumb": thumb["path"] if thumb else None,
                "event_id": r["event_id"],
                "name": Path(r["path"]).name, "media_duration": r["media_duration"],
                "covers": [{**cv, "log": True} if cv["media_id"] in flat else cv for cv in edit.covers_of(r)], "log": r["media_id"] in flat,
                "mic": r["mic"], "recording": {"name": Path(rec["path"]).name, "gain": round(rec["gain"], 1), "used": rec["used"]} if rec else None,
                "quiet": r["id"] in quiet and not r["sound"], "moment": r["moment"] or "",
                "sound": r["sound"], "heard": heard[r["id"]], "has_audio": bool(r["has_audio"]) and r["kind"] == "video",
            })
        p = proj()
        keys = SETTING_KEYS + ("story", "start_card_seconds", "end_card_seconds")
        events = {}
        for e in c.execute("SELECT a.event_id, a.data, a.weight, e.t0 FROM events_ai a JOIN events e ON e.id = a.event_id"):
            events[e["event_id"]] = {**json.loads(e["data"]), "weight": e["weight"], "date": e["t0"][:10]}
        written = None
        if p.settings.get("telling") == "story":
            s = script_mod.load(c)
            if s:
                # Tie each chapter and passage to the shot that plays it, where it is still in the film.
                def item_for(pas) -> int | None:
                    return next((it["id"] for it in items if it["media_id"] == pas.media_id and (it["role"] == "talk" or pas.kind == "moment")
                                 and min(it["src_out"], pas.src_out) - max(it["src_in"], pas.src_in) > 0.5 * pas.seconds), None)
                by_id = {pas.id: pas for pas in s["passages"]}
                written = {"outline": s["outline"], "approach": s.get("approach", ""), "model": s.get("model"), "problem": s.get("problem"), "exact": bool(s.get("exact")),
                           "chapters": [{"title": ch["title"], "item": item_for(by_id[ch["at"]])} for ch in s["chapters"] if ch["at"] in by_id],
                           "passages": [{"topic": pas.topic, "summary": pas.summary, "text": pas.text, "seconds": pas.seconds,
                                         "rating": pas.rating, "when": pas.when, "item": item_for(pas)} for pas in s["passages"]]}
        return {"items": items, "stats": edit.stats(rows), "settings": {k: p.settings[k] for k in keys}, "music": len(p.music),
                "events": events, "script": written}

    @app.get("/api/edit")
    def get_edit():
        c = con()
        out = edit_payload(c)
        c.close()
        return out

    @app.get("/api/script/full")
    def full_script():
        """The film as a script, shot by shot: what is said, what is seen, where it cuts away, and
        why the planning model put each passage where it is. Read from the edit as it stands now,
        so your own changes on the timeline show too."""
        from . import understand

        p = proj()
        c = con()
        try:
            rows = edit.load(c)
            quiet = edit.quiet_ids(c, rows)
            heard = edit.hearing(c, rows, p.settings, quiet)
            written = script_mod.load(c) if p.settings.get("telling") == "story" else None
            described = understand.for_media(c)
            lines: dict[int, list] = {}
            for s in c.execute("SELECT * FROM speech ORDER BY media_id, t0"):
                if (s["no_speech_prob"] or 0) <= 0.6 and (s["avg_logprob"] or 0) >= -1.0:
                    lines.setdefault(s["media_id"], []).append(s)
            words: dict[int, list] = {}

            def said(mid: int, a: float, b: float) -> str:
                if mid not in words:
                    words[mid] = script_mod.clip_words(lines.get(mid, []))
                return " ".join(w[2] for w in words[mid] if w[1] > a + 0.05 and w[0] < b - 0.05)

            def shows(mid: int, a: float, b: float) -> str:
                d = described.get(mid)
                if not d:
                    return ""
                part = max(d["parts"], key=lambda q: min(b, q["t1"] or b) - max(a, q["t0"] or 0), default=None)
                return ((part or {}).get("summary") or d["summary"] or "").strip()

            passages = written["passages"] if written else []
            reasons = (written or {}).get("reasons") or {}
            chapter_at = {ch["at"]: ch["title"] for ch in (written or {}).get("chapters", [])}
            at = float(p.settings["start_card_seconds"]) if rows and p.settings.get("start_card") else 0.0
            shots = []
            for r in rows:
                length = r["src_out"] - r["src_in"]
                pas = next((q for q in passages if q.media_id == r["media_id"] and (r["role"] == "talk" or q.kind == "moment")
                            and min(r["src_out"], q.src_out) - max(r["src_in"], q.src_in) > 0.5 * q.seconds), None)
                shot = {"id": r["id"], "at": round(at, 2), "seconds": round(length, 2), "role": r["role"], "kind": r["kind"],
                        "media_id": r["media_id"], "name": Path(r["path"]).name, "when": r["captured_at"], "src_in": r["src_in"],
                        "src_out": r["src_out"], "manual": bool(r["manual"]), "quiet": r["id"] in quiet and not r["sound"], "moment": r["moment"] or "",
                        "sound": r["sound"], "heard": heard[r["id"]], "has_audio": bool(r["has_audio"]) and r["kind"] == "video",
                        "shows": shows(r["media_id"], r["src_in"], r["src_out"]),
                        "said": said(r["media_id"], r["src_in"], r["src_out"]) if r["kind"] == "video" else "",
                        "chapter": chapter_at.get(pas.id) if pas else None,
                        "passage": {"id": pas.id, "topic": pas.topic, "summary": pas.summary, "rating": pas.rating, "kind": pas.kind,
                                    "why": reasons.get(pas.id, "")} if pas else None,
                        "covers": [{"at": cv["at"], "seconds": round(cv["src_out"] - cv["src_in"], 2), "media_id": cv["media_id"],
                                    "shows": shows(cv["media_id"], cv["src_in"], cv["src_out"])} for cv in edit.covers_of(r)]}
                shots.append(shot)
                at += length
            head = {"model": written.get("model"), "outline": written.get("outline", ""), "approach": written.get("approach", ""),
                    "scenes": written.get("scenes", []), "considered": written.get("considered", []), "problem": written.get("problem", ""),
                    "exact": bool(written.get("exact")), "parts": written.get("parts"), "candidates": written.get("candidates")} if written else None
            return {"title": p.name, "telling": p.settings.get("telling") or "highlights", "seconds": round(at, 2), "script": head, "shots": shots}
        finally:
            c.close()

    @app.post("/api/edit/build")
    def build_edit(body: BuildRequest):
        p = proj()
        if body.target_minutes:
            p.settings["target_minutes"] = max(0.5, min(body.target_minutes, 120.0))
            p.save()
        c = con()
        edit.build(c, p.root, p.settings)
        out = edit_payload(c)
        c.close()
        return out

    @app.post("/api/edit/item")
    def edit_item(body: ItemEdit):
        """Change where a shot starts and ends. The item is then yours: rebuilding leaves it alone."""
        c = con()
        row = c.execute("SELECT e.*, m.kind, m.duration FROM edit_items e JOIN media m ON m.id = e.media_id WHERE e.id = ?", (body.id,)).fetchone()
        if row is None:
            raise HTTPException(404, "That shot is no longer in the film.")
        limit = row["duration"] if row["kind"] == "video" else 30.0
        a, b = max(0.0, body.src_in), min(limit or body.src_out, body.src_out)
        if b - a < edit.SHORTEST:
            raise HTTPException(400, "A shot needs to last at least half a second.")
        edit.trim(c, body.id, a, b)
        out = edit_payload(c)
        c.close()
        return out

    @app.get("/api/models")
    def models():
        """The planning models this computer has, for choosing one."""
        st = proj().settings
        return {"models": llm.local_models(st), "current": st["planner_model"],
                "provider": st.get("planner_provider") or "local",
                # For each cloud service: its models, the one chosen, and whether a key is to hand (never the key itself).
                # A service is asked for its list only while it is the one chosen.
                "clouds": {p: {"company": info["company"], "env": info["env"], "model": llm.cloud_model(st, p), "key": llm.key_status(p),
                               "models": llm.cloud_models(p) if p == st.get("planner_provider") else
                               [{"id": m, "name": n, "about": a} for m, n, a in info["models"]]}
                           for p, info in llm.PROVIDERS.items()}}

    @app.post("/api/cloud/models")
    def cloud_models_now(body: CloudKey):
        """Ask Anthropic or OpenAI again, now, which models the key can use (only the key is sent)."""
        if body.provider not in llm.PROVIDERS:
            raise HTTPException(400, "Unknown service.")
        try:
            models = llm.cloud_models(body.provider, fresh=True)
        except llm.LLMError as exc:
            raise HTTPException(502, str(exc)) from None
        st = proj().settings
        return {"models": models, "model": llm.cloud_model(st, body.provider), "key": llm.key_status(body.provider),
                "listed": len(models) - len(llm.PROVIDERS[body.provider]["models"])}

    @app.post("/api/cloud/key")
    def cloud_key(body: CloudKey):
        """Keep an Anthropic or OpenAI API key in your user folder (not in the project), or forget it."""
        if body.provider not in llm.PROVIDERS:
            raise HTTPException(400, "Unknown service.")
        key = (body.key or "").strip()
        if key and (len(key) > 300 or not key.isprintable() or " " in key):
            raise HTTPException(400, "That does not look like an API key.")
        llm.save_cloud_key(key or None, body.provider)
        return {"key": "saved" if key else None}

    @app.post("/api/edit/covers")
    def edit_covers(body: CoverRemove):
        """Take away one of a shot's cutaways (by position), or all of them, so its own picture shows."""
        c = con()
        row = c.execute("SELECT covers FROM edit_items WHERE id = ?", (body.id,)).fetchone()
        if row is None:
            raise HTTPException(404, "That shot is no longer in the film.")
        covers = json.loads(row["covers"] or "[]")
        covers = [] if body.index is None else [cv for k, cv in enumerate(covers) if k != body.index]
        c.execute("UPDATE edit_items SET covers = ?, manual = 1 WHERE id = ?", (json.dumps(covers) if covers else None, body.id))
        c.commit()
        out = edit_payload(c)
        c.close()
        return out

    @app.post("/api/edit/sound")
    def item_sound(body: ItemSound):
        """Choose how a shot is heard: muted under the music, its own sound mixed with the music, or its
        own sound alone with the music faded out around it (a recital, a song); or leave it to the
        film's mix. A choice makes the shot yours: rebuilding the film keeps it, and keeps it this way."""
        c = con()
        row = c.execute("SELECT m.kind, m.has_audio FROM edit_items e JOIN media m ON m.id = e.media_id WHERE e.id = ?", (body.id,)).fetchone()
        if row is None:
            raise HTTPException(404, "That shot is no longer in the film.")
        if body.sound not in (None, *edit.SOUNDS):
            raise HTTPException(400, "A shot can be muted, mixed with the music, or heard alone.")
        if body.sound and not (row["kind"] == "video" and row["has_audio"]):
            raise HTTPException(400, "This shot has no sound of its own.")
        if body.sound:
            c.execute("UPDATE edit_items SET sound = ?, manual = 1 WHERE id = ?", (body.sound, body.id))
        else:
            c.execute("UPDATE edit_items SET sound = NULL WHERE id = ?", (body.id,))
        c.commit()
        out = edit_payload(c)
        c.close()
        return out

    @app.post("/api/edit/mic")
    def item_mic(body: ItemMic):
        """Choose whose sound a shot has: the camera's, or the separate recording's; or leave it to
        whichever is clearer. A choice makes the shot yours, and rebuilding keeps it."""
        if body.mic not in (None, *recorder.CHOICES):
            raise HTTPException(400, "Choose the camera or the recorder.")
        c = con()
        rows = [r for r in edit.load(c) if r["id"] == body.id]
        if not rows:
            raise HTTPException(404, "That shot is no longer in the film.")
        if body.mic == "recorder" and body.id not in recorder.choose(c, rows, proj().settings):
            raise HTTPException(400, "No separate recording covers this shot.")
        c.execute("UPDATE edit_items SET mic = ?, manual = MAX(manual, ?) WHERE id = ?", (body.mic, int(body.mic is not None), body.id))
        c.commit()
        out = edit_payload(c)
        c.close()
        return out

    @app.get("/api/shot-sound/{item_id}")
    def shot_sound(item_id: int):
        """The separate recording of a shot, cut to it and in step with it, for the preview: found
        just as it is for the film."""
        c = con()
        rows = [r for r in edit.load(c) if r["id"] == item_id]
        use = recorder.choose(c, rows, proj().settings).get(item_id)
        c.close()
        if not use or not use["used"]:
            raise HTTPException(404, "This shot uses the camera's sound.")
        r = rows[0]
        if why := drives.problem(use["path"]) or drives.problem(r["path"]):
            raise HTTPException(404, why)
        # Kept in the temporary folder until the app closes: a player can only jump about in a real file.
        if "sounds" not in state:
            state["sounds"] = tempfile.TemporaryDirectory(prefix="avd-sound-", ignore_cleanup_errors=True)
        key = hashlib.sha1(f"{r['path']}|{r['src_in']}|{r['src_out']}|{use['path']}".encode()).hexdigest()[:16]
        out = Path(state["sounds"].name) / f"{key}.wav"
        if out.exists():
            return FileResponse(out, media_type="audio/wav")
        at = recorder.line_up(audio.read_audio(r["path"], r["src_in"], r["src_out"]), use["path"], use["at"])
        if at is None:
            raise HTTPException(404, "The recording does not line up with this shot, so the camera's sound is used.")
        part = out.with_name(f"{key}-{time.time_ns()}.part")
        audio.write_wav(part, audio.read_audio(use["path"], at, at + r["src_out"] - r["src_in"]))
        try:
            part.replace(out)
        except OSError:  # asked for twice at once, and the other one is being played already
            part.unlink(missing_ok=True)
        return FileResponse(out, media_type="audio/wav")

    @app.post("/api/look")
    def set_look(body: Look):
        """Whether a clip's flat colour is corrected, whatever the scan made of it."""
        if body.look not in (None, *colour.LOOKS):
            raise HTTPException(400, "Unknown look.")
        c = con()
        if media_row(c, body.id)["kind"] != "video":
            raise HTTPException(400, "Only video can be corrected.")
        c.execute("UPDATE media SET look = ? WHERE id = ?", (body.look, body.id))
        c.commit()
        on = colour.is_log(media_row(c, body.id), proj().settings)
        c.close()
        return {"log": on, "look": body.look}

    @app.post("/api/edit/lock")
    def lock_item(body: ItemLock):
        """Lock a shot so rebuilding leaves it alone, or make it the film's opening or closing shot."""
        c = con()
        if c.execute("SELECT 1 FROM edit_items WHERE id = ?", (body.id,)).fetchone() is None:
            raise HTTPException(404, "That shot is no longer in the film.")
        if body.anchor not in (None, "start", "end", "none"):
            raise HTTPException(400, "A shot can open the film, close it, or neither.")
        edit.set_lock(c, body.id, body.locked, "keep" if body.anchor is None else body.anchor)
        out = edit_payload(c)
        c.close()
        return out

    @app.post("/api/edit/move")
    def move_item(body: ItemMove):
        """Slide a shot earlier or later in the film; it stays where it is put."""
        c = con()
        if c.execute("SELECT 1 FROM edit_items WHERE id = ?", (body.id,)).fetchone() is None:
            raise HTTPException(404, "That shot is no longer in the film.")
        edit.move(c, body.id, body.to)
        out = edit_payload(c)
        c.close()
        return out

    @app.post("/api/edit/add")
    def add_item(body: ItemAdd):
        """Put a file from the library into the film straight away, locked in."""
        c = con()
        media_row(c, body.media_id)
        new_id = edit.add_media(c, proj().settings, body.media_id)
        out = edit_payload(c)
        out["added"] = new_id
        c.close()
        return out

    @app.post("/api/edit/duplicate")
    def duplicate_item(body: ItemId):
        """Put a copy of a shot just in front of it, to use two parts of the same clip."""
        c = con()
        new_id = edit.duplicate(c, body.id)
        if new_id is None:
            raise HTTPException(404, "That shot is no longer in the film.")
        out = edit_payload(c)
        out["added"] = new_id
        c.close()
        return out

    @app.post("/api/edit/remove")
    def remove_item(body: ItemRemove):
        """Take a shot out of the film and remember not to offer that moment again."""
        c = con()
        if not edit.remove(c, body.id, body.never):
            raise HTTPException(404, "That shot is no longer in the film.")
        out = edit_payload(c)
        c.close()
        return out

    @app.get("/api/fonts")
    def fonts():
        """The fonts on this computer that a title card can be written in."""
        return {"fonts": [{"path": f["path"], "family": f["family"], "style": f["style"], "label": f["label"]} for f in render.installed_fonts()]}

    @app.get("/api/card-preview")
    def card_preview(which: str = "start", font: str | None = None, text: str | None = None, photo: bool | None = None):
        """A title card as it will look, small, drawn in `font` (the chosen one if left out)
        and with `text` (the saved message if left out), before either is saved."""
        if which not in ("start", "end"):
            raise HTTPException(400, "A card is the start or the end one.")
        p = proj()
        settings = dict(p.settings)
        if font is not None:
            if font and not render.font_file(font):
                raise HTTPException(400, "That font is not installed on this computer.")
            settings["card_font"] = render.font_file(font)
        if text is not None:
            settings[f"{which}_text"] = text[:500]
        if photo is not None:
            settings["end_card_photo"] = photo
        w, h = render.output_size(settings)
        scale = 960 / max(w, h)  # everything on a card is in proportion to its size, so a small one looks the same
        c = con()
        try:
            picture = render.card_picture(c, p, which, (int(w * scale), int(h * scale)), settings)
        finally:
            c.close()
        buf = io.BytesIO()
        picture.save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/settings")
    def change_settings(body: Settings):
        p = proj()
        changed = body.model_dump(exclude_unset=True)
        allowed = {"resolution": render.RESOLUTIONS, "aspect": render.ASPECTS, "quality": render.QUALITIES, "codec": render.CODECS,
                   "highlights_period": ("day", "week", "month", "year"), "frame_rate": (24, 25, 30, 50, 60),
                   "crossfades": ("never", "sometimes", "often"), "telling": ("highlights", "story"), "planner_provider": ("local", *llm.PROVIDERS),
                   "scan_level": pipeline.LEVELS}
        for key in ("openai_model", "cloud_model"):  # any name the service lists for your key, or that you type
            if key in changed:
                changed[key] = (changed[key] or "").strip()
                if not llm.MODEL_NAME.match(changed[key]):
                    raise HTTPException(400, "That is not a model name.")
        if "planner_model" in changed and not (0 < len((changed["planner_model"] or "").strip()) <= 100):
            raise HTTPException(400, "Choose a planning model.")
        limits = {"photo_share": (0.0, 0.6), "speech_share": (0.0, 0.6), "mixed_share": (0.0, 1.0), "story_share": (0.2, 0.9), "music_db": (-40.0, -10.0), "duck_db": (-30.0, 0.0), "broll_gain_db": (-40.0, 0.0), "speech_db": (-30.0, -10.0)}
        for key, value in changed.items():
            if key == "name":
                if (value or "").strip():
                    p.name = value.strip()  # the folder on disk keeps its original name
            elif key == "target_minutes":
                if value:
                    p.settings[key] = max(0.5, min(float(value), 120.0))
            elif key in ("date_from", "date_to"):
                value = (value or "").strip()
                if value:
                    try:
                        datetime.strptime(value, "%Y-%m-%d")
                    except ValueError:
                        raise HTTPException(400, "Dates look like 2026-12-24.")
                p.settings[key] = value
            elif key in allowed:
                if value not in allowed[key]:
                    raise HTTPException(400, f"Unknown {key}: {value}")
                p.settings[key] = value
            elif key in limits:
                if value is not None:
                    p.settings[key] = max(limits[key][0], min(float(value), limits[key][1]))
            elif key == "card_font":
                if value and not render.font_file(value):
                    raise HTTPException(400, "That font is not installed on this computer.")
                p.settings[key] = render.font_file(value)
            elif key == "highlights_count":
                p.settings[key] = max(1, min(int(value or 1), 50))
            elif key == "highlights_moments":
                p.settings[key] = max(1, min(int(value or 20), 999))
            else:
                p.settings[key] = value
        if p.settings["date_from"] and p.settings["date_to"] and p.settings["date_from"] > p.settings["date_to"]:
            raise HTTPException(400, "The first date must come before the last.")
        p.save()
        if {"date_from", "date_to"} & changed.keys():
            # Media outside the dates is set aside straight away, and the events are regrouped.
            c = con()
            ingest_mod.apply_date_range(c, p.settings["date_from"] or None, p.settings["date_to"] or None)
            events_mod.build(c, float(p.settings["event_gap_hours"]))
            c.close()
        return {"name": p.name, **{k: p.settings[k] for k in SETTING_KEYS}, "size": list(render.output_size(p.settings))}

    def smart_status() -> dict:
        p = proj()
        info = run_status("direct", "direct")
        c = con()
        s = pipeline.summary(c)
        scan = run_status("run", "scan")
        info.update(scan={"running": scan["running"], "done": bool(scan.get("done")), "level": scan.get("level"),
                          "never": s["visual_done"] == 0 or s["events"] == 0,
                          "files_left": s["visual_pending"] + s["speech_pending"]},
                    level=pipeline.level(p.settings), looked=s["looked"], people=s["people"],
                    described=s["described"], describe_pending=s["describe_pending"],
                    events=c.execute("SELECT COUNT(*) FROM events_ai").fetchone()[0],
                    voices=c.execute("SELECT COUNT(*) FROM voices").fetchone()[0],
                    vision_model=p.settings["vision_model"],
                    planner_model=llm.cloud_model(p.settings) if p.settings.get("planner_provider") in llm.PROVIDERS else p.settings["planner_model"],
                    planner_elsewhere=bool(p.settings.get("planner_url")) or p.settings.get("planner_provider") in llm.PROVIDERS)
        c.close()
        return info

    @app.get("/api/smart")
    def get_smart():
        return smart_status()

    @app.post("/api/smart")
    def do_smart(body: RunAction):
        p = proj()
        run = state.get("direct")
        if body.action in ("start", "revise"):
            if run is not None and run.poll() is None:
                raise HTTPException(409, "It is already running.")
            if why := other_run("direct"):
                raise HTTPException(409, why)
            out = p.root / "output"
            out.mkdir(parents=True, exist_ok=True)
            if body.action == "revise":
                # Changes to the cut you have, asked for in words: only those are made.
                request = (body.request or "").strip()
                if not request:
                    raise HTTPException(400, "Say what to change first.")
                if len(request) > 4000:
                    raise HTTPException(400, "That is a lot to change at once: ask for a few changes at a time.")
                c = con()
                shots = c.execute("SELECT COUNT(*) FROM edit_items").fetchone()[0]
                c.close()
                if not shots:
                    raise HTTPException(400, "There is no cut to change yet. Direct the film first.")
                (out / "revise.txt").write_text(request, encoding="utf-8")
                cmd = ["revise", "--from-file", str(out / "revise.txt")]
                # What the last Direct decided is kept in the file, for the change to carry forward.
                try:
                    before = json.loads((out / "direct.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    before = {}
                starting = {"summary": before.get("summary"), "notes": before.get("notes") or [],
                            "fraction": 0.0, "message": "Starting", "running": True, "revising": True}
            else:
                c = con()
                s = pipeline.summary(c)
                c.close()
                if not s["visual_done"] or not s["events"]:
                    raise HTTPException(400, "Scan the footage first, on the Scan tab: Direct decides from what the scan found.")
                cmd = ["direct"]
                starting = {"fraction": 0.0, "message": "Starting", "running": True}
            (out / "direct.json").write_text(json.dumps(starting), encoding="utf-8")
            log = open(out / "direct.log", "w", encoding="utf-8")
            state["direct"] = subprocess.Popen([sys.executable, "-m", "avd", *cmd, "--project", str(p.root)],
                                               stdout=log, stderr=subprocess.STDOUT, cwd=str(workspace))
        elif body.action == "stop":
            if run is not None and run.poll() is None:
                run.terminate()
        else:
            raise HTTPException(400, "Unknown action.")
        return smart_status()

    @app.get("/api/voices")
    def get_voices():
        c = con()
        out = [{"id": v["id"], "name": v["name"], "suggested": bool(v["suggested"]), "camera": bool(v["camera"]), "n_segments": v["n_segments"],
                "media_id": v["media_id"], "t0": v["t0"], "t1": v["t1"]}
               for v in c.execute("SELECT v.*, s.media_id, s.t0, s.t1 FROM voices v LEFT JOIN speech s ON s.id = v.sample_speech ORDER BY v.n_segments DESC")]
        c.close()
        return {"voices": out}

    @app.post("/api/voices/{voice_id}")
    def name_voice(voice_id: int, body: VoiceEdit):
        from . import voices

        c = con()
        if c.execute("SELECT 1 FROM voices WHERE id = ?", (voice_id,)).fetchone() is None:
            raise HTTPException(404, "No such voice.")
        if "name" in body.model_fields_set:
            voices.set_name(c, voice_id, body.name)
        if body.camera is not None:
            voices.set_camera(c, voice_id, body.camera)
        c.close()
        return get_voices()

    @app.post("/api/filmed_by")
    def filmed_by(body: FilmedBy):
        """Who held the camera for these clips, when it was not the usual person."""
        from . import voices

        c = con()
        voices.set_filmed_by(c, body.media_ids, body.name)
        c.close()
        return {"ok": True}

    def render_status() -> dict:
        p = proj()
        run = state.get("render")
        active = run is not None and run.poll() is None
        info = {"fraction": 0.0, "message": ""}
        status = p.root / "output" / "render.json"
        if status.exists():
            try:
                info = json.loads(status.read_text(encoding="utf-8"))
            except ValueError:
                pass
        if not active and info.get("running") and not info.get("done") and not info.get("error"):
            info = {"fraction": 0.0, "message": "Stopped before it finished."}
        info["running"] = active
        return info

    @app.get("/api/edit/render")
    def get_render():
        return render_status()

    @app.post("/api/edit/render")
    def do_render(body: RenderRequest):
        p = proj()
        run = state.get("render")
        if body.action == "start":
            if run is not None and run.poll() is None:
                raise HTTPException(409, "A render is already running.")
            cmd = [sys.executable, "-m", "avd", "render", "--project", str(p.root)]
            if body.seconds:
                cmd += ["--seconds", str(body.seconds)]
            if body.preview:
                cmd.append("--preview")
            (p.root / "output").mkdir(parents=True, exist_ok=True)
            (p.root / "output" / "render.json").write_text(json.dumps({"fraction": 0.0, "message": "Starting", "running": True}), encoding="utf-8")
            log = open(p.root / "output" / "render.log", "w", encoding="utf-8")
            state["render"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(workspace))
        elif body.action == "stop":
            if run is not None and run.poll() is None:
                run.terminate()
        else:
            raise HTTPException(400, "Unknown action.")
        return render_status()

    @app.post("/api/edit/export")
    def do_export():
        from . import fcpxml

        p = proj()
        c = con()
        try:
            return fcpxml.export(c, p, p.root / "output")
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        finally:
            c.close()

    @app.get("/output/{name}")
    def output_file(name: str):
        base = (proj().root / "output").resolve()
        target = (base / name).resolve()
        if target.parent != base or not target.is_file():
            raise HTTPException(404)
        return FileResponse(target)

    @app.post("/api/output/show")
    def show_output(body: OutputName):
        """Open the project's output folder in Explorer (or Finder), with this file picked out."""
        base = (proj().root / "output").resolve()
        target = (base / body.name).resolve()
        if target.parent != base or not target.is_file():
            raise HTTPException(404, "That file is no longer in the output folder.")
        if sys.platform == "win32":
            subprocess.Popen(["explorer", f"/select,{target}"])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(base)])
        return {"shown": target.name}

    app.mount("/", NoCacheStatic(directory=STATIC, html=True), name="static")
    return app


class NoCacheStatic(StaticFiles):
    """The app's own page, script and styles: the browser checks for a newer copy every time
    (cheap, as an unchanged file is not sent again), so after an update the page and its
    script always match. Without this a browser may keep an old page for days."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp
