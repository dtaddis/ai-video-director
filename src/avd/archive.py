"""Project files. A project is saved as one `.avdp` file: an ordinary zip holding the
project's settings, its library (everything analysis learned) and its cache of preview
frames. Rendered films and logs are left out: they can be made again.

While you work, the project lives unpacked in a folder so the database and previews
can be read and written quickly. Saving packs that folder; opening unpacks a file."""
from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

from .project import CONFIG_NAME, Project, slugify

EXTENSION = ".avdp"
SKIP_SUFFIXES = {".log", ".lock", ".part"}
RENDERED = {".mp4", ".mov", ".mkv", ".wav"}  # left out when in the output folder: they can be made again
UNSAVED = ".unsaved"  # present in a working folder while it holds changes not yet in its .avdp file
SKIP_NAMES = {"run.lock", "library.db-wal", "library.db-shm", "render.json", "direct.json", UNSAVED}
STORED = {".jpg", ".jpeg", ".png", ".webp", ".npz"}  # already compressed: store, do not squeeze again


def shrink_previews(root: Path, con: sqlite3.Connection) -> int:
    """Preview frames made before they were kept as WebP are converted, once: about half the
    size, so project files are too. Returns how many were converted."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    from .visual import encode_thumb

    rows = con.execute("SELECT id, path FROM thumbs WHERE path LIKE '%.jpg'").fetchall()

    def convert(row):
        src = root / row[1]
        try:
            img = cv2.imdecode(np.frombuffer(src.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            return None
        ok, buf = encode_thumb(img) if img is not None else (False, None)
        if not ok:
            return None
        new = Path(row[1]).with_suffix(".webp").as_posix()
        (root / new).write_bytes(buf.tobytes())
        return row[0], new, src

    with ThreadPoolExecutor() as pool:  # OpenCV lets go of the GIL while it decodes and encodes
        done = [r for r in pool.map(convert, rows) if r]
    con.executemany("UPDATE thumbs SET path = ? WHERE id = ?", [(new, i) for i, new, _ in done])
    con.commit()
    for _, _, src in done:  # only once the library points at the new frames
        src.unlink(missing_ok=True)
    return len(done)


def save(proj: Project, dest: Path | None = None) -> Path:
    """Pack the project into an .avdp file and return its path."""
    dest = Path(dest) if dest else proj.root.parent / f"{proj.root.name}{EXTENSION}"
    if dest.suffix.lower() != EXTENSION:
        dest = dest.with_name(dest.name + EXTENSION)
    proj.save()
    if proj.db_path.exists():  # fold the write-ahead log into the database so the copy is complete
        con = sqlite3.connect(proj.db_path)
        shrink_previews(proj.root, con)
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.close()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for path in sorted(proj.root.rglob("*")):
            rel = path.relative_to(proj.root)
            if not path.is_file() or path.name in SKIP_NAMES or path.suffix.lower() in SKIP_SUFFIXES:
                continue
            if rel.parts[0] == "output" and path.suffix.lower() in RENDERED:
                continue  # music you dropped in lives in the project's music folder and is kept
            method = zipfile.ZIP_STORED if path.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            z.write(path, path.relative_to(proj.root).as_posix(), compress_type=method)
    tmp.replace(dest)
    (proj.root / UNSAVED).unlink(missing_ok=True)
    return dest


def mark_unsaved(root: Path) -> None:
    try:
        (root / UNSAVED).touch()
    except OSError:
        pass


def is_unsaved(root: Path) -> bool:
    return (root / UNSAVED).exists()


def describe(path: Path) -> dict:
    """The project name inside an .avdp file, without unpacking it."""
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read(CONFIG_NAME))


def load(path: Path, workspace: Path, replace: bool = False) -> Project:
    """Unpack an .avdp file into the workspace and return the project."""
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        if CONFIG_NAME not in z.namelist():
            raise ValueError("That file is not an AI Video Director project.")
        name = json.loads(z.read(CONFIG_NAME))["name"]
        root = workspace / "projects" / slugify(path.stem if path.stem else name)
        if (root / CONFIG_NAME).exists() and not replace:
            raise FileExistsError(f"A project is already open at {root}. Save it first, or open the file with replace.")
        base = root.resolve()
        for member in z.infolist():
            target = (root / member.filename).resolve()
            if base != target and base not in target.parents:
                raise ValueError("That file contains paths outside the project and was not opened.")
        root.mkdir(parents=True, exist_ok=True)
        z.extractall(root)
    return Project.load(root)
