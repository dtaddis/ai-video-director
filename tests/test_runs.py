"""The two long runs: a scan does everything on this computer, Direct only decides. Both say
as they go what they are doing, what they found and what they decided."""
import json

from typer.testing import CliRunner

from avd import cli, director, llm, moments, pipeline, voices

from test_film import film  # noqa: F401  (fixture)


def test_progress_never_stops_a_run_while_the_app_reads_it(tmp_path):
    """On Windows a file cannot be swapped while the app has it open to read the progress:
    the run carries on, and the last word still gets through once the file is free."""
    import threading
    import time

    from avd.runstatus import Status

    st = Status(tmp_path / "scan.json", [("a", "A", 0.5), ("b", "B", 0.5)])
    st.enter("a")
    held = open(tmp_path / "scan.json", encoding="utf-8")  # as the app does, for a moment
    for k in range(3):
        st.note(f"found {k}")  # would raise PermissionError on Windows before
    threading.Timer(0.3, held.close).start()
    st.finish(found=3)
    time.sleep(0.4)
    got = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert got["done"] and got["summary"] == {"found": 3} and got["notes"] == ["found 0", "found 1", "found 2"]


def _stand_ins(monkeypatch, looked):
    """The heavy models (speech, vision, sounds, voices) are stood in for: their own tests cover them."""
    monkeypatch.setattr(pipeline, "run_speech", lambda *a, **k: {"processed": 4, "failed": 0, "segments": 9})
    monkeypatch.setattr(pipeline, "run_describe", lambda *a, **k: {"processed": 12, "failed": 0})
    monkeypatch.setattr(pipeline, "run_sounds", lambda *a, **k: {"processed": 4, "failed": 0, "sounds": 3})
    monkeypatch.setattr(voices, "embed", lambda con, track=None: 0)
    monkeypatch.setattr(voices, "rebuild", lambda con, match=None: 2)
    monkeypatch.setattr(moments, "look_at", lambda con, root, settings, ids, progress=None, note=None: looked.append(list(ids)) or {})
    monkeypatch.setattr(cli, "_report", lambda proj, show: None)


def test_scan_does_the_local_work_and_says_so(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    con.close()
    looked = []
    _stand_ins(monkeypatch, looked)
    r = CliRunner().invoke(cli.app, ["scan", "--project", str(proj.root), "--level", "standard"])
    assert r.exit_code == 0, r.output
    st = json.loads((proj.root / "output" / "scan.json").read_text(encoding="utf-8"))
    assert st["done"] and st["level"] == "standard" and not st["running"]
    assert [s["key"] for s in st["stages"]] == [k for k, _ in cli.SCAN_STAGES] and all(s["state"] == "done" for s in st["stages"])
    text = "\n".join(st["notes"])
    for said in ("Found ", "A standard scan", "Speech: 4 recordings transcribed", "people recognised by face", "4 events",
                 "2 voices told apart", "watched and described", "laughs, shrieks", "clips for a close look"):
        assert said in text, said
    assert len(looked) == 1 and looked[0] and all(isinstance(m, int) for m in looked[0])  # one close look, at the clips picked
    assert json.loads((proj.root / "project.json").read_text(encoding="utf-8"))["settings"]["scan_level"] == "standard"
    assert st["summary"]["events"] == 4


def test_direct_decides_and_says_why(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    con.close()

    def chat(ep, system, user, images=None, schema=None, **kw):
        if schema is director.EVENT_SCHEMA:
            return {"title": "Sixth birthday party", "summary": "Cake and candles.", "category": "birthday", "importance": 5,
                    "why": "The birthday is the day of the year.", "ratings": []}
        ids = [int(line.split(" | ")[0]) for line in user.splitlines() if line.strip()]
        return {"story": "A summer of days out.", "headline": ids[:1], "reasons": [{"id": ids[0], "why": "The party everyone remembers."}],
                "leave_out": []}

    monkeypatch.setattr(llm, "chat", chat)
    r = CliRunner().invoke(cli.app, ["direct", "--project", str(proj.root)])
    assert r.exit_code == 0, r.output
    st = json.loads((proj.root / "output" / "direct.json").read_text(encoding="utf-8"))
    assert st["done"] and [s["key"] for s in st["stages"]] == ["read", "weigh", "build"]
    text = "\n".join(st["notes"])
    for said in ("Working from a quick scan", "importance 5 of 5. The birthday is the day of the year.", "The story: A summer of days out.",
                 "Headline: ", "The party everyone remembers.", "The film: ", "Most screen time: "):
        assert said in text, said
    assert st["summary"]["headline"] == ["Sixth birthday party"]


def test_direct_refuses_before_a_scan(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    con.execute("DELETE FROM done WHERE stage = 'visual'")
    con.commit()
    con.close()
    r = CliRunner().invoke(cli.app, ["direct", "--project", str(proj.root)])
    assert r.exit_code == 1
    st = json.loads((proj.root / "output" / "direct.json").read_text(encoding="utf-8"))
    assert st["error"] and "Scan the footage first" in st["message"]


def test_output_to_a_log_file_takes_any_character(tmp_path):
    """The app sends a run's output to a log file; on Windows that used to mean Windows-1252,
    and a model or person's name with an α in it stopped Direct."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    log = tmp_path / "run.log"
    with open(log, "w", encoding="utf-8") as out:
        done = subprocess.run([sys.executable, "-c", "from avd.cli import console; console.print('Director (qwen-α 🎬): 3 events')"],
                              stdout=out, stderr=subprocess.STDOUT, env=env, timeout=120)
    assert done.returncode == 0, log.read_text(encoding="utf-8", errors="replace")
    assert "qwen-α 🎬" in log.read_text(encoding="utf-8")


def test_a_dropped_connection_is_not_printed_as_an_error():
    """The browser lets go of a video whenever you move on; on Windows, Python calls that an error."""
    import logging

    def record(message, exc):
        return logging.LogRecord("asyncio", logging.ERROR, "", 0, message, (), (type(exc), exc, None))

    dropped = "Exception in callback _ProactorBasePipeTransport._call_connection_lost(None)"
    assert not cli._not_a_dropped_connection(record(dropped, ConnectionResetError(10054, "closed")))
    assert cli._not_a_dropped_connection(record(dropped, ValueError("a real fault")))
    assert cli._not_a_dropped_connection(record("Task exception was never retrieved", ConnectionResetError(10054, "Ollama went away")))
