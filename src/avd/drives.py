"""Telling apart a file that has gone from one on a drive that is locked or unplugged,
so the app can say which, instead of failing with an error code."""
from __future__ import annotations

from pathlib import Path


def _drive_error(p: Path, e: OSError) -> str:
    drive = p.drive or str(p.anchor) or "The drive"
    if "BitLocker" in str(e):
        return f"The drive {drive} is locked by BitLocker. Unlock it in File Explorer, then try again."
    return f"The drive {drive} cannot be read right now ({e.strerror or e})."


def exists(path: str | Path) -> bool:
    """Path.exists that answers False for a locked or failing drive instead of raising."""
    try:
        return Path(path).exists()
    except OSError:
        return False


def drive_problem(path: str | Path) -> str | None:
    """Why the drive (not the file) holding `path` cannot be read, or None if it can."""
    p = Path(path)
    root = Path(p.anchor) if p.anchor else None
    if root is None:
        return None
    try:
        if root.exists():
            return None
    except OSError as e:
        return _drive_error(p, e)
    return f"The drive {p.drive or root} is not connected. Plug it in, then try again."


def problem(path: str | Path) -> str | None:
    """None if the file can be read, otherwise one sentence saying why it cannot."""
    p = Path(path)
    try:
        if p.exists():
            return None
    except OSError as e:
        return _drive_error(p, e)
    return drive_problem(p) or f"{p.name} is no longer in {p.parent}. It may have been moved or deleted."


def summarise(paths: list[str]) -> str | None:
    """One message for a set of files that cannot be read, grouped by cause; None if all can."""
    causes: dict[str, int] = {}
    for path in dict.fromkeys(paths):
        why = drive_problem(path) or problem(path)
        if why:
            causes[why] = causes.get(why, 0) + 1
    if not causes:
        return None
    parts = []
    for why, n in causes.items():
        if why.startswith("The drive"):
            parts.append(f"{n} file{'s' if n != 1 else ''} in the film {'are' if n != 1 else 'is'} on a drive that cannot be read. {why}")
        else:
            parts.append(why)
    return " ".join(parts[:3]) + (f" (and {len(parts) - 3} more)" if len(parts) > 3 else "")
