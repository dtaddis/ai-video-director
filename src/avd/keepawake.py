"""Stop the computer going to sleep while a long job runs. Analysing a year of
footage takes hours, and a sleeping machine silently stops it. The request ends
with the job; it never changes your power settings."""
from __future__ import annotations

import sys
from contextlib import contextmanager

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


@contextmanager
def keep_awake():
    held = False
    if sys.platform == "win32":
        try:
            import ctypes

            held = bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
        except Exception:
            held = False
    try:
        yield held
    finally:
        if held:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def hold() -> bool:
    """Keep the computer awake for as long as this process lives. For commands that
    run one long job and then exit; Windows drops the request when the process ends."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        return False
