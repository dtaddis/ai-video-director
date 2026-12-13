"""Changes to a cut asked for in words: only those are made, and the rest of the film stays put."""
import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from avd import cli, edit, llm, revise, understand
from avd.server import create_app

from test_film import film  # noqa: F401  (fixture)


def _describe(con, media_id: int, summary: str, interest: int = 3) -> None:
    con.execute("INSERT OR REPLACE INTO described (media_id, t0, t1, data, model) VALUES (?, 0, 8, ?, 'm')",
                (media_id, json.dumps({"summary": summary, "kind": "family_moment", "interest": interest})))
    con.commit()


def test_only_the_changes_asked_for_are_made(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    _describe(con, first, "A child blows out the candles on a birthday cake.")
    edit.build(con, proj.root, proj.settings)
    rows = edit.load(con)
    assert len(rows) > 6
    ids = [r["id"] for r in rows]
    photo = con.execute("SELECT id FROM media WHERE kind = 'photo' ORDER BY id DESC LIMIT 1").fetchone()[0]
    asked = []

    def chat(ep, system, user, images=None, schema=None, **kw):
        asked.append(user)
        assert schema is revise.SCHEMA and "nothing else" in system
        return {"summary": "Brought back the candles and tidied the middle.", "unmet": ["There is no footage of the beach."], "changes": [
            {"action": "add", "shot": "", "clip": f"v{first} (the candles)", "start": 1.0, "end": 3.7, "place": "after", "next_to": "s1 (opening)",
             "why": "The candles."},  # small models add words to the ids
            {"action": "add", "shot": "", "clip": f"p{photo}", "start": 0, "end": 0, "place": "after", "next_to": "s2", "why": ""},
            {"action": "remove", "shot": "s3", "clip": "", "start": 0, "end": 0, "place": "", "next_to": "", "why": "Asked to."},
            {"action": "move", "shot": f"s{len(rows)}", "clip": "", "start": 0, "end": 0, "place": "before", "next_to": "s2", "why": ""},
            {"action": "add", "shot": "", "clip": "v99999", "start": 0, "end": 4, "place": "after", "next_to": "s1", "why": ""},
            {"action": "remove", "shot": "s3", "clip": "", "start": 0, "end": 0, "place": "", "next_to": "", "why": ""},  # already gone
            {"action": "remove", "shot": "s999", "clip": "", "start": 0, "end": 0, "place": "", "next_to": "", "why": ""},
        ]}

    monkeypatch.setattr(llm, "chat", chat)
    notes = []
    done = revise.revise(con, proj.settings, "Bring back the candles at 0:04, and take out shot 3.", note=notes.append)
    assert done["made"] == 4 and done["unmet"] == ["There is no footage of the beach."]
    assert done["summary"].startswith("Brought back the candles")

    # What the model was shown: the request, every shot by its place in the film, and the library.
    user = asked[0]
    assert user.startswith("WHAT THEY ASK FOR:\nBring back the candles")
    starts = revise._starts(proj.settings, rows)
    k = max(i for i, a in enumerate(starts) if a <= 4)
    assert f"(At 0:04 into the film, s{k + 1} is playing" in user  # worked out here, not left to the model
    assert all(f"\ns{k} | " in user for k in range(2, len(rows) + 1)) and "\ns1 | " in user
    assert f"v{first} | VIDEO" in user and "blows out the candles" in user and f"p{photo} | PHOTO" in user

    after = edit.load(con)
    new = [r for r in after if r["id"] not in ids]
    video = next(r for r in new if r["media_id"] == first)
    picture = next(r for r in new if r["media_id"] == photo)
    assert (video["src_in"], video["src_out"]) == (1.0, 3.7) and video["role"] == "talk"
    assert video["manual"] and picture["manual"]
    order = [r["id"] for r in after]
    # s1, the candles, the last shot moved in front of s2, s2, the photo; s3 taken out; the rest as they were.
    assert order[:5] == [ids[0], video["id"], ids[-1], ids[1], picture["id"]]
    assert order[5:] == ids[3:-1]
    assert con.execute("SELECT COUNT(*) FROM edit_rejects WHERE media_id = ?", (rows[2]["media_id"],)).fetchone()[0] == 1
    text = "\n".join(notes)
    for said in ("Added 3s of the video from 01 Jul 10:15 after shot 1 (at 0:00): The candles.", "Took out shot 3",
                 "Moved shot", "before shot 2", "Skipped a change", "Not done: There is no footage of the beach."):
        assert said in text, said


def test_a_long_library_is_narrowed_to_what_was_asked_for(film):  # noqa: F811
    proj, con, first = film
    others = [r[0] for r in con.execute("SELECT id FROM media WHERE id != ? ORDER BY id", (first,))]
    for mid in others:
        _describe(con, mid, "Children play in the garden on a sunny afternoon. " * 4, interest=5)
    _describe(con, first, "A child blows out the candles on a birthday cake.", interest=1)
    described = understand.for_media(con)
    text, shown, total = revise.library(con, [], described, {}, "the candles being blown out", budget=600)
    assert total == len(others) + 1 and shown < total
    assert f"v{first} |" in text  # the one that matches, though the least interesting
    text, shown, total = revise.library(con, [], described, {}, "the candles", budget=10 ** 6)
    assert shown == total


def test_revise_from_the_command_line_keeps_what_direct_decided(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    con.close()
    status = proj.root / "output" / "direct.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps({"done": True, "notes": ["Headline: 01 Jul Party"],
                                  "summary": {"events": 4, "left_out": 1, "headline": ["Party"], "minutes": 0.5, "shots": 9}}), encoding="utf-8")
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: {"summary": "Took out the first shot.", "unmet": [], "changes": [
        {"action": "remove", "shot": "s1", "clip": "", "start": 0, "end": 0, "place": "", "next_to": "", "why": ""}]})
    r = CliRunner().invoke(cli.app, ["revise", "Take out the first shot", "--project", str(proj.root)])
    assert r.exit_code == 0, r.output
    st = json.loads(status.read_text(encoding="utf-8"))
    assert st["done"] and st["revising"] and [s["key"] for s in st["stages"]] == ["ask", "build"]
    assert st["summary"]["events"] == 4 and st["summary"]["headline"] == ["Party"]  # what Direct decided stays
    assert st["summary"]["revised"]["asked"] == "Take out the first shot" and st["summary"]["revised"]["made"] == 1
    assert st["notes"][0] == "Headline: 01 Jul Party" and "You asked: Take out the first shot" in st["notes"]


def test_the_app_starts_a_revise(film, tmp_path, monkeypatch):  # noqa: F811
    proj, con, first = film
    con.close()
    client = TestClient(create_app(tmp_path, proj))
    started = []

    class Run:
        def __init__(self, cmd, **kw):
            started.append(cmd)

        def poll(self):
            return 0

    monkeypatch.setattr("avd.server.subprocess.Popen", Run)
    assert client.post("/api/smart", json={"action": "revise", "request": "  "}).status_code == 400
    no_cut = client.post("/api/smart", json={"action": "revise", "request": "Add the candles"})
    assert no_cut.status_code == 400 and "Direct the film first" in no_cut.json()["detail"]
    client.post("/api/edit/build", json={})
    status = proj.root / "output" / "direct.json"
    status.write_text(json.dumps({"done": True, "summary": {"events": 4}, "notes": ["kept"]}), encoding="utf-8")
    assert client.post("/api/smart", json={"action": "revise", "request": "Add the candles\nat 0:10"}).status_code == 200
    cmd = started[-1]
    assert cmd[1:4] == ["-m", "avd", "revise"] and cmd[cmd.index("--from-file") + 1].endswith("revise.txt")
    assert (proj.root / "output" / "revise.txt").read_text(encoding="utf-8") == "Add the candles\nat 0:10"
    st = json.loads(status.read_text(encoding="utf-8"))
    assert st["revising"] and st["summary"] == {"events": 4} and st["notes"] == ["kept"]


@pytest.mark.parametrize("start,end,expect", [(1.0, 3.0, (1.0, 3.0)), (-5, 3.0, (0.0, 3.0)), (2.0, 2.5, None), (0, 500, (0.0, 8.0))])
def test_the_part_of_a_clip_is_kept_within_it(film, start, end, expect):  # noqa: F811
    proj, con, first = film
    span = revise._span(con, proj.settings, first, start, end)
    assert span == (pytest.approx(expect[0]), pytest.approx(expect[1], abs=0.1)) if expect else span is None


def test_nothing_made_means_no_claim_that_it_was(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: {"summary": "Added the beach.", "unmet": [], "changes": [
        {"action": "add", "shot": "", "clip": "beach", "start": 0, "end": 4, "place": "after", "next_to": "s1", "why": ""}]})
    notes = []
    done = revise.revise(con, proj.settings, "Add the beach", note=notes.append)
    assert done["made"] == 0 and done["summary"] == "" and "No changes were made" in notes


def test_nothing_is_taken_out_unless_asked_and_a_named_time_is_kept(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    rows = edit.load(con)
    ids = [r["id"] for r in rows]
    starts = revise._starts(proj.settings, rows)
    k = len(rows) - 2  # a time near the end of the film
    t = starts[k] + 0.2
    asked_at = f"{int(t // 60)}:{int(t % 60):02d}"
    k = max(i for i, a in enumerate(starts) if a <= int(t))
    # The model wants to swap out the second shot and drop the third, though only an addition was asked for.
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: {"summary": "", "unmet": [], "changes": [
        {"action": "replace", "shot": "s2", "clip": f"v{first}", "start": 1.0, "end": 3.7, "place": "", "next_to": "", "why": ""},
        {"action": "remove", "shot": "s3", "clip": "", "start": 0, "end": 0, "place": "", "next_to": "", "why": ""}]})
    notes = []
    done = revise.revise(con, proj.settings, f"Bring back the bit where they say look at this one, at {asked_at}", note=notes.append)
    after = [r["id"] for r in edit.load(con)]
    assert done["made"] == 1 and set(ids) <= set(after) and len(after) == len(ids) + 1  # every shot kept, one added
    new = next(i for i in after if i not in ids)
    at = after.index(new)
    assert ids[k] in (after[at - 1], after[at + 1])  # beside the shot playing at the time asked for, not beside s2
    assert any(n.startswith("Kept shot 2") for n in notes) and any(n.startswith("Kept shot 3") for n in notes)


@pytest.mark.parametrize("request_text,takes_out", [
    ("Bring back the candles", False), ("Add the beach at 2:30, in this cut", False), ("Show more of the party", False),
    ("Take the car journey out", True), ("Use the sunset instead of the beach", True), ("Remove shot 4", True),
    ("Cut the bit where he falls over", True), ("Swap the beach for the sunset", True)])
def test_what_counts_as_asking_for_something_to_go(request_text, takes_out):
    assert bool(revise.TAKE_OUT.search(request_text)) is takes_out
