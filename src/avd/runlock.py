"""One analysis run per project at a time. The lock is an OS-level file lock,
so it disappears by itself if the process holding it dies."""
from __future__ import annotations

import os
from pathlib import Path


class RunLock:
    def __init__(self, root: Path):
        self.path = Path(root) / "run.lock"
        self._file = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._file = f
        return True

    def release(self) -> None:
        if self._file is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._file.close()
            self._file = None

    def __enter__(self) -> "RunLock":
        if not self.acquire():
            raise RuntimeError("Another run is already working on this project.")
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def is_running(root: Path) -> bool:
    lock = RunLock(root)
    if lock.acquire():
        lock.release()
        return False
    return True
