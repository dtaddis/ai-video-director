"""Changes to a cut asked for in words: only those are made, and the rest of the film stays put."""
import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from avd import cli, cutting, edit, llm, revise, understand
from avd.server import create_app

from test_film import film  # noqa: F401  (fixture)


def once(reply):
    """A model that asks for its changes, then finds nothing more to do when shown the result."""
    given = []

    def chat(*args, **kw):
        given.append(args)
        return reply if len(given) == 1 else {"summary": "", "unmet": [], "changes": []}
    return chat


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
        if len(asked) > 1:
            return {"summary": "", "unmet": [], "changes": []}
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
    monkeypatch.setattr(llm, "chat", once({"summary": "Took out the first shot.", "unmet": [], "changes": [
        {"action": "remove", "shot": "s1", "clip": "", "start": 0, "end": 0, "place": "", "next_to": "", "why": ""}]}))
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


@pytest.mark.parametrize("start,end,expect", [(1.0, 3.0, (1.0, 3.0)), (-5, 3.0, (0.0, 3.0)), (2.0, 2.2, None), (2.0, 2.5, (2.0, 2.5)), (0, 500, (0.0, 8.0))])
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
    ("Cut the bit where he falls over", True), ("Swap the beach for the sunset", True),
    ("Start from \"What's that?\", not any shot of the monster.", True), ("We shouldn't hear anyone behind the camera", True),
    ("We shouldn’t hear the director", True), ("Tighten the ending", True), ("It drags in the middle", True),
    ("Bring back the bit where she says \"No, not yet!\"", False)])
def test_what_counts_as_asking_for_something_to_go(request_text, takes_out):
    assert revise.may_take_out(request_text) is takes_out


def _change(action, shot, start=0, end=0):
    return {"action": action, "shot": shot, "clip": "", "start": start, "end": end, "place": "", "next_to": "", "why": ""}


def test_shots_can_be_taken_out_in_part_and_silenced_however_it_is_put(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    rows = edit.load(con)
    videos = [k for k, r in enumerate(rows, start=1) if r["kind"] == "video" and k > 1]
    cut, hush, split = videos[:3]
    a, b = rows[cut - 1]["src_in"], rows[cut - 1]["src_out"]
    con.execute("UPDATE edit_items SET src_in = 0, src_out = 7 WHERE id = ?", (rows[split - 1]["id"],))
    monkeypatch.setattr(llm, "chat", once({"summary": "Done.", "unmet": [], "changes": [
        _change("remove", "s1"), _change("remove", f"s{cut}", a - 1.0, a + 0.5), _change("mute", f"s{hush}"),
        _change("remove", f"s{split}", 3, 4),  # from the middle: a piece either side
        _change("remove", f"s{split}", 6, 7),  # and again: what went the first time stays gone
        _change("remove", f"s{hush}", 500, 501)]}))  # a part it does not have: the shot is left alone
    done = revise.revise(con, proj.settings, "Start from \"What's that?\", not any shot of the monster. We shouldn't hear the person filming, or \"Action!\".")
    assert done["made"] == 5 and len(done["skipped"]) == 1
    after = {r["id"]: r for r in edit.load(con)}
    assert rows[0]["id"] not in after and len(after) == len(rows)  # one gone, one now in two pieces
    trimmed, silent = after[rows[cut - 1]["id"]], after[rows[hush - 1]["id"]]
    assert (trimmed["src_in"], trimmed["src_out"]) == (pytest.approx(a + 0.5), pytest.approx(b))
    assert trimmed["manual"] and silent["manual"] and silent["sound"] == "muted"
    order = [r["id"] for r in edit.load(con)]
    k = order.index(rows[split - 1]["id"])
    first_piece, second_piece = after[order[k - 1]], after[order[k]]
    assert (first_piece["src_in"], first_piece["src_out"]) == (0, 3) and (second_piece["src_in"], second_piece["src_out"]) == (4, 6)


@pytest.mark.parametrize("start,end,expect", [(0, 0, []), (10.0, 11.0, [(11.0, 20.0)]), (9.0, 21.0, []), (10.5, 19.5, []), (0, 2.0, [(12.0, 20.0)]),
                                              (14.0, 15.0, [(10.0, 14.0), (15.0, 20.0)]), (18.0, 99.0, [(10.0, 18.0)])])
def test_what_is_left_of_a_shot(start, end, expect):
    part = revise._part({"kind": "video", "src_in": 10.0, "src_out": 20.0}, {"start": start, "end": end})
    assert revise._left(10.0, 20.0, part) == expect


def test_what_was_held_back_is_said_and_not_only_in_the_notes(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    before = [tuple(r) for r in edit.load(con)]
    monkeypatch.setattr(llm, "chat", lambda *args, **kw: {"summary": "", "unmet": [], "changes": [_change("remove", "s1"), _change("mute", "s2")]})
    done = revise.revise(con, proj.settings, "Bring back the candles")
    assert done["made"] == 0 and [tuple(r) for r in edit.load(con)] == before
    assert "take out shot 1" in done["skipped"][0] and "only adding" in done["skipped"][0]


def test_the_cut_says_who_speaks_and_when_sentence_by_sentence():
    line = {"t0": 0.0, "t1": 3.2, "text": "Action! You don't shoot me yet.", "speaker": "Ann, behind the camera",
            "words": json.dumps([[0.0, 0.5, "Action!", 1], [1.2, 1.4, "You", 1], [1.4, 1.7, "don't", 1], [1.7, 2.2, "shoot", 1], [2.2, 2.6, "me", 1], [2.6, 3.2, "yet.", 1]])}
    assert revise.said_in([line], 0.0, 4.0) == "[0.0-0.5s] Ann, behind the camera: Action! [1.2-3.2s] You don't shoot me yet."
    assert revise.said_in([line], 1.0, 4.0) == "[1.2-3.2s] Ann, behind the camera: You don't shoot me yet."  # trimmed off already


def test_a_film_shot_in_one_go_is_not_held_to_one_events_share():
    assert edit._budgets({1: 5.0}, 60.0, 0.10, 2.0) == {1: 60.0}
    many = edit._budgets({k: 10.0 if k == 0 else 1.0 for k in range(40)}, 600.0, 0.10, 2.0)
    assert many[0] == pytest.approx(60.0)  # among many events, the cap still holds


def test_a_shot_can_start_and_end_at_any_instant(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    rows = edit.load(con)
    k = next(k for k, r in enumerate(rows, start=1) if r["kind"] == "video" and r["media_id"] != first)
    con.execute("UPDATE edit_items SET src_in = 3, src_out = 5 WHERE id = ?", (rows[k - 1]["id"],))
    monkeypatch.setattr(llm, "chat", once({"summary": "", "unmet": [], "changes": [_change("retime", f"s{k}", 2.4, 6.7)]}))
    notes = []
    assert revise.revise(con, proj.settings, f"Let shot {k} run on for longer", note=notes.append)["made"] == 1
    now = next(r for r in edit.load(con) if r["id"] == rows[k - 1]["id"])
    assert (now["src_in"], now["src_out"], now["manual"]) == (2.4, 6.7, 1) and any("now plays 2.4s to 6.7s" in n for n in notes)
    # A request that only adds may let a shot run on, but not shorten one.
    monkeypatch.setattr(llm, "chat", once({"summary": "", "unmet": [], "changes": [_change("retime", f"s{k}", 3, 4)]}))
    done = revise.revise(con, proj.settings, "Bring back the candles")
    assert done["made"] == 0 and "shorten shot" in done["skipped"][0]


def test_one_line_can_be_silenced_and_the_rest_still_heard(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    rows = edit.load(con)
    k = next(k for k, r in enumerate(rows, start=1) if r["kind"] == "video")
    con.execute("UPDATE edit_items SET src_in = 1, src_out = 7, sound = NULL WHERE id = ?", (rows[k - 1]["id"],))
    con.commit()
    monkeypatch.setattr(llm, "chat", once({"summary": "", "unmet": [], "changes": [_change("mute", f"s{k}", 3, 4)]}))
    assert revise.revise(con, proj.settings, "Mute the cough")["made"] == 1
    after = edit.load(con)
    at = next(i for i, r in enumerate(after) if r["id"] == rows[k - 1]["id"])
    assert [(r["src_in"], r["src_out"], r["sound"]) for r in after[at - 2:at + 1]] == [(1, 3, None), (3, 4, "muted"), (4, 7, None)]


def test_the_result_is_looked_over_once(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    n = len(edit.load(con))
    asked = []

    def chat(ep, system, user, images=None, schema=None, **kw):
        asked.append(user)
        return {"summary": "Done.", "unmet": [], "changes": [_change("remove", "s1")]}

    monkeypatch.setattr(llm, "chat", chat)
    assert revise.revise(con, proj.settings, "Take out the first two shots")["made"] == 2
    assert len(asked) == 2 and len(edit.load(con)) == n - 2
    assert "You have already made these changes" in asked[1] and "Took out shot 1" in asked[1] and "already made" not in asked[0]
    revise.revise(con, proj.settings, "Bring back the candles")
    assert len(asked) == 3  # nothing was made, so there is nothing to look over


def test_quoted_lines_and_named_people_are_looked_up_in_the_cut(film):  # noqa: F811
    proj, con, first = film
    con.execute("DELETE FROM edit_items")
    other = con.execute("SELECT id FROM media WHERE kind = 'video' AND id != ?", (first,)).fetchone()[0]
    for mid in (other, first):
        con.execute("INSERT INTO edit_items (pos, media_id, role, src_in, src_out, manual, order_at) VALUES (0, ?, 'talk', 0, 6, 1, ?)",
                    (mid, f"2026-07-0{1 if mid == other else 2}T00:00:00"))
    con.execute("UPDATE media SET has_audio = 1")
    con.commit()
    rows = edit.load(con)
    speech = {first: [{"t0": 0.0, "t1": 3.0, "speaker": "Ann, never seen in the picture", "unclear": False, "text": "Action! What's that?",
                       "words": json.dumps([[0.0, 0.5, "Action!", 1], [1.0, 2.0, "What's", 1], [2.0, 3.0, "that?", 1]])}],
              other: [{"t0": 1.0, "t1": 2.0, "speaker": "Bo", "unclear": False, "text": "Hello.", "words": json.dumps([[1.0, 2.0, "Hello.", 1]])}]}
    facts = revise.heard_asked(con, proj.settings, "Start from “What’s that?”, and never let us hear Ann or \"Action!\"", rows, speech)
    assert "s2 1.0-3.0s" in facts and "remove s1, whole" in facts and "Ann is heard in the cut at: s2 0.0-0.5s (Action!)" in facts
    assert "Bo" not in facts and revise.heard_asked(con, proj.settings, "Make it funnier", rows, speech) == ""


def test_a_moment_already_in_the_film_is_not_added_again(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    edit.build(con, proj.root, proj.settings)
    r = next(r for r in edit.load(con) if r["kind"] == "video")
    add = {**_change("add", "", r["src_in"], r["src_out"]), "clip": f"v{r['media_id']}", "place": "before", "next_to": "s1"}
    monkeypatch.setattr(llm, "chat", once({"summary": "", "unmet": [], "changes": [add]}))
    assert revise.revise(con, proj.settings, "Start from the candles")["made"] == 0  # nobody asked for it a second time
    monkeypatch.setattr(llm, "chat", once({"summary": "", "unmet": [], "changes": [add]}))
    assert revise.revise(con, proj.settings, "Show the candles at the start too")["made"] == 1
