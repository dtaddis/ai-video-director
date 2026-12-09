"""Progress of a long run (a scan, or directing the film), written as a small JSON file the
app reads: the steps and which one it is on, how far through, roughly how long is left, and
a running list of what it has found or decided, in plain words."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Iterable


class Status:
    def __init__(self, path: Path, stages: list[tuple[str, str, float]], say: Callable[[str], None] = print, **fixed):
        self.path = path
        self.stages = stages
        self.say = say
        self.fixed = fixed  # sent with every update (the scan's level, for example)
        self.stage = stages[0][0]
        self.since = self.started = time.time()
        self.done: list[str] = []
        self.notes: list[str] = []
        self.last = 0.0
        self.parts: dict[str, tuple[int, int]] = {}  # trackers running in this step, by what they do
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def _stages(self, all_done: bool = False) -> list[dict]:
        return [{"key": key, "label": label, "state": "done" if all_done or key in self.done else "now" if key == self.stage else "todo"}
                for key, label, _ in self.stages]

    def _dump(self, data: dict, final: bool = False) -> None:
        """Write the whole file at once, so the app never reads half of it. On Windows the swap is
        refused while something has the file open (the app reading it, a virus scanner), so try
        again for a moment. Progress is never worth stopping the run for: if it still cannot be
        written, the next update will try again. The last word (done, or why it stopped) must
        get through, so as a last resort it is written in place."""
        text = json.dumps({**self.fixed, **data})
        tmp = self.path.with_name(self.path.name + ".tmp")
        for attempt in range(40 if final else 10):
            try:
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(self.path)
                return
            except OSError:
                time.sleep(0.05)
        if final:
            try:
                self.path.write_text(text, encoding="utf-8")
            except OSError:
                pass

    def write(self, part: float, message: str, **extra) -> None:
        """Where we are, what has been decided, and how long this step has left."""
        with self.lock:
            now = time.time()
            if now - self.last < 0.5 and not extra:
                return
            self.last = now
            before = sum(share for key, _, share in self.stages if key in self.done)
            share = next(share for key, _, share in self.stages if key == self.stage)
            eta = (now - self.since) * (1 - part) / part if 0.04 < part < 1 and now - self.since > 5 else None
            self._dump({"fraction": before + share * part, "message": message, "running": True, "stage": self.stage,
                        "stages": self._stages(), "eta_seconds": eta, "elapsed": now - self.started, "notes": self.notes[-120:], **extra})

    def enter(self, stage: str) -> None:
        if self.stage != stage and self.stage not in self.done:
            self.done.append(self.stage)
        self.stage, self.since, self.parts = stage, time.time(), {}
        self.write(0.0, self.label(stage), entered=stage)

    def skip(self, stage: str) -> None:
        """A step with nothing to do this time: shown as done."""
        if stage not in self.done:
            self.done.append(stage)

    def label(self, stage: str) -> str:
        return next(label for key, label, _ in self.stages if key == stage)

    def note(self, text: str) -> None:
        self.notes.append(text)
        self.say(f"  {text}")
        self.write(self._part(), self._message() or self.label(self.stage), noted=len(self.notes))

    def _part(self) -> float:
        if not self.parts:
            return 0.0
        return sum(i / max(1, n) for i, n in self.parts.values()) / len(self.parts)

    def _message(self) -> str:
        return " · ".join(f"{what}: {i:,} of {n:,}" for what, (i, n) in self.parts.items())

    def tracker(self, items: Iterable, total: int, description: str) -> Iterable:
        """Count through items. Two trackers can run in one step at once (pictures and speech):
        the step's progress is then the average of the two, and both are named."""
        self.parts[description] = (0, total)
        for i, item in enumerate(items, start=1):
            yield item
            self.parts[description] = (i, total)
            self.write(self._part(), self._message())

    def fail(self, exc: BaseException) -> None:
        self._dump({"fraction": 0.0, "message": f"{type(exc).__name__}: {exc}", "error": True, "running": False,
                    "stage": self.stage, "stages": self._stages(), "notes": self.notes[-120:]}, final=True)

    def finish(self, **summary) -> None:
        if self.stage not in self.done:
            self.done.append(self.stage)
        self._dump({"fraction": 1.0, "message": "Done", "done": True, "running": False, "elapsed": time.time() - self.started,
                    "finished": time.time(), "stages": self._stages(all_done=True), "notes": self.notes[-120:], "summary": summary}, final=True)
