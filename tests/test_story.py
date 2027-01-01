"""A film told through what is said: the script, the edit built from it, and cutaways."""
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from avd import edit, fcpxml, llm, render, script
from avd.edit import Candidate
from avd.script import Passage

from test_film import film  # noqa: F401  (fixture)


def fake_model(asked):
    """Stands in for the planning model: picks the two lines of the first clip as two passages
    (which follow straight on from each other, so they should become one), and a script."""
    def chat(ep, system, user, images=None, schema=None, **kw):
        asked.append((system, user))
        if schema is script.PART_SCHEMA:
            return {"scene": "A day out.", "passages": [
                {"start": "L1", "end": "L1", "topic": "Greeting", "summary": "Someone says hello.", "rating": 3, "show": ["c2", "c1", "c99"]},
                {"start": "L2", "end": "L2", "topic": "Pointing", "summary": "They point something out.", "rating": 5, "show": []},
                {"start": "L7", "end": "L9", "topic": "Made up", "summary": "Lines that do not exist.", "rating": 5, "show": []},
            ]}
        ids = [w for w in user.split() if w.startswith("p1.")]
        return {"outline": "Hello, then a look around.", "script": ids, "chapters": [{"at": ids[0], "title": "Arriving"}]}
    return chat


def test_script_is_written_from_what_was_said(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    asked = []
    monkeypatch.setattr(llm, "chat", fake_model(asked))
    proj.settings.update(telling="story", exact_cuts=False, brief="Present it like a documentary.")
    notes = []
    result = script.write(con, proj.settings, "Present it like a documentary.", note=notes.append)
    assert result["candidates"] == 1 and len(result["passages"]) == 1  # the two pieces were joined; the made-up lines dropped
    p = result["passages"][0]
    assert p["media_id"] == first
    assert p["src_in"] == pytest.approx(1.0 - script.PAD_IN) and p["src_out"] == pytest.approx(3.6 + script.PAD_OUT)  # on word boundaries
    assert p["rating"] == 5 and "Someone says hello." in p["summary"] and "They point" in p["summary"]
    second = con.execute("SELECT id FROM media WHERE path LIKE '%20260702%'").fetchone()[0]
    assert p["show"] == [second]  # its own clip and an unknown id are not cutaways
    assert result["chapters"] == [{"at": p["id"], "title": "Arriving"}]
    assert "documentary" in asked[0][0] and "L1 0:01-0:01" in asked[0][1]  # the brief instructs; the lines are timed
    assert any("Chapter: Arriving" in n for n in notes)

    n = len(asked)
    script.write(con, proj.settings, "Present it like a documentary.")
    assert len(asked) == n  # nothing changed, so nothing is asked again
    assert script.load(con)["passages"][0].id == p["id"]

    items = edit.build(con, proj.root, proj.settings)
    talk = [c for c in items if c.role == "talk"]
    assert [(c.media_id, c.src_in, c.src_out) for c in talk] == [(first, p["src_in"], p["src_out"])]
    assert all(c.role in ("talk", "broll") for c in items)  # a story is told in video
    order = [c.order_at for c in items]
    assert order == sorted(order) and len(set(order)) == len(order)

    # Taken out on the timeline, a passage is not brought back by the next rebuild.
    con.execute("INSERT INTO edit_rejects (media_id, src_in, src_out) VALUES (?, ?, ?)", (first, p["src_in"], p["src_out"]))
    con.commit()
    assert not [c for c in edit.build(con, proj.root, proj.settings) if c.role == "talk" and c.media_id == first]


def _p(pid, mid, a, b, when, rating=4, show=()):
    return Passage(pid, mid, a, b, when, 1, pid, "", rating, "words", list(show))


def test_settle_holds_the_script_to_its_time():
    long = [_p(f"p{i}", i, 0, 60, f"2026-07-01T10:0{i}:00", rating=3 + i % 3) for i in range(6)]
    kept = script.settle(long, long, budget=120)
    assert sum(p.seconds for p in kept) <= 120 * 1.15 and {p.rating for p in kept} == {5}
    short = script.settle(long[:1], long, budget=240)
    assert len(short) > 1 and [p.when for p in short] == sorted(p.when for p in short)  # filled where they happened


def test_story_plan_plays_passages_whole_with_cutaways(film):  # noqa: F811
    proj, con, first = film
    settings = dict(proj.settings, target_minutes=1.5, end_card=False)
    passages = [_p("a", 1, 2.0, 32.0, "2026-07-01T10:00:00", show=[2]), _p("b", 3, 5.0, 20.0, "2026-07-01T09:00:00")]
    cands = [Candidate(m, "broll", 1.0, 11.0, 0.8, f"2026-07-01T{h}:00:00", 1) for m, h in ((2, "10:01"), (4, "10:05"), (5, "09:00"), (6, "09:02"))]
    plan = edit.plan_story(passages, cands, settings, keep=[], media={})
    talks = [c for c in plan if c.role == "talk"]
    assert [(c.media_id, c.src_in, c.src_out) for c in talks] == [(1, 2.0, 32.0), (3, 5.0, 20.0)]  # whole, in the script's order
    covers = talks[0].covers
    assert covers and covers[0]["media_id"] == 2  # the clip the script named comes first
    for cv in covers:
        assert edit.FIRST_COVER <= cv["at"] and cv["at"] + cv["src_out"] - cv["src_in"] <= talks[0].seconds
        assert 1.0 <= cv["src_in"] < cv["src_out"] <= 11.0
    assert [c["at"] for c in covers] == sorted(c["at"] for c in covers)
    assert not talks[1].covers  # a short passage with nothing named stays on the speaker
    order = [c.order_at for c in plan]
    assert order == sorted(order)  # the script went back in time, and the film still plays in its order
    assert plan.index(talks[0]) < plan.index(talks[1]) and plan[0].role == "broll"  # pictures set the scene first
    # A cutaway never reuses pictures already in the film.
    for c in plan:
        if c.role == "broll":
            for cv in covers:
                assert c.media_id != cv["media_id"] or min(c.src_out, cv["src_out"]) <= max(c.src_in, cv["src_in"])


def _with_cover(con, proj):
    edit.build(con, proj.root, proj.settings)
    talk = con.execute("SELECT * FROM edit_items WHERE role = 'talk'").fetchone()
    other = con.execute("SELECT id FROM media WHERE path LIKE '%20260703%'").fetchone()[0]
    cover = {"media_id": other, "src_in": 2.0, "src_out": 3.0, "at": 0.5}
    con.execute("UPDATE edit_items SET covers = ? WHERE id = ?", (json.dumps([cover]), talk["id"]))
    con.commit()
    return talk, cover


def test_cutaways_show_other_pictures_over_the_same_sound(film):  # noqa: F811
    proj, con, first = film
    talk, cover = _with_cover(con, proj)
    shots, _ = render.timeline(con, proj, proj.root / "output", size=(160, 90), transitions=False)
    shot = next(s for s in shots if s.role == "talk")
    assert len(shot.covers) == 1 and shot.covers[0]["media_id"] == cover["media_id"]
    plain = list(render.video_frames(shot.path, shot.src_in, shot.frames, 30, (160, 90)))
    frames = list(render.shot_frames(shot, 30, (160, 90)))
    assert len(frames) == shot.frames
    differs = [k for k in range(len(frames)) if np.abs(frames[k].astype(int) - plain[k].astype(int)).mean() > 8]
    assert differs and differs[0] == pytest.approx(15, abs=1) and differs[-1] == pytest.approx(44, abs=1)  # 0.5 s in, for 1 s

    # In an editor the cutaway sits above the shot, silent, so the words carry on underneath.
    result = fcpxml.export(con, proj, proj.root / "output")
    root = ET.parse(result["fcpxml"]).getroot()
    lane = [el for el in root.iter("asset-clip") if el.get("lane") == "1"]
    assert len(lane) == 1 and lane[0].find("adjust-volume").get("amount") == "-96dB"


def test_trimming_a_shot_keeps_its_cutaways_in_step(film):  # noqa: F811
    proj, con, first = film
    from fastapi.testclient import TestClient
    from avd import server

    talk, cover = _with_cover(con, proj)
    client = TestClient(server.create_app(proj.root.parent, proj))
    items = client.get("/api/edit").json()["items"]
    it = next(i for i in items if i["id"] == talk["id"])
    assert it["covers"] == [cover]
    client.post("/api/edit/item", json={"id": it["id"], "src_in": it["src_in"] + 0.25, "src_out": it["src_out"]})
    it = next(i for i in client.get("/api/edit").json()["items"] if i["id"] == talk["id"])
    assert it["covers"][0]["at"] == pytest.approx(0.25)  # the cutaway stays with the same words
    client.post("/api/edit/covers", json={"id": it["id"], "index": 0})
    it = next(i for i in client.get("/api/edit").json()["items"] if i["id"] == talk["id"])
    assert it["covers"] == [] and it["manual"]


def test_the_app_sees_what_a_direct_run_wrote(film):  # noqa: F811
    """Directing runs in its own process and saves the story into the project file; the app,
    which has the project open, must show that and not save its older copy over it."""
    import os
    from fastapi.testclient import TestClient
    from avd import server
    from avd.project import Project

    proj, con, first = film
    client = TestClient(server.create_app(proj.root.parent, proj))
    assert client.get("/api/edit").json()["settings"].get("story") in (None, "")
    other = Project.load(proj.root)  # the directing process
    other.settings["story"] = "A day out, told by the people in it."
    other.save()
    cfg = proj.root / "project.json"
    os.utime(cfg, ns=(cfg.stat().st_mtime_ns + 10**9,) * 2)  # make sure the change is visible on coarse clocks
    assert client.get("/api/edit").json()["settings"]["story"] == "A day out, told by the people in it."
    client.post("/api/settings", json={"mood": "calm"})
    assert Project.load(proj.root).settings["story"] == "A day out, told by the people in it."


def _words(text_times):
    return [(a, b, w) for a, b, w in text_times]


def test_passages_finish_their_sentences():
    words = _words([(0.0, 0.3, "So"), (0.4, 0.8, "on"), (0.9, 1.3, "the"), (1.4, 1.9, "left."),
                    (2.0, 2.4, "Here"), (2.5, 2.9, "we"), (3.0, 3.4, "have"), (3.5, 3.8, "the"),
                    (3.9, 4.6, "new"), (4.7, 5.6, "confinement."), (7.0, 7.4, "Next"), (7.5, 8.0, "thing.")])
    # Lines ended at "the": the sentence is finished, and it starts where it began.
    assert script.snap(words, 5, 7) == (4, 9)
    # Too far to finish (beyond the reach): it ends on the last full stop inside instead.
    long = _words([(0.0, 0.5, "So"), (0.6, 1.1, "on"), (1.2, 1.7, "the"), (1.8, 2.6, "left.")]) + [(2.7 + k * 0.5, 3.1 + k * 0.5, "word") for k in range(80)]
    assert script.snap(long, 0, 10) == (0, 3)
    # No punctuation at all: a pause ends the thought.
    flat = _words([(0, .3, "and"), (.4, .7, "then"), (.8, 1.1, "we"), (1.2, 1.5, "went"), (2.6, 2.9, "home"), (3.0, 3.3, "after")]
                  + [(3.4 + k * 0.4, 3.7 + k * 0.4, "word") for k in range(50)])
    assert script.snap(flat, 1, 2) == (0, 3)
    # Room around the words, but never into the next or the last word.
    t0, t1 = script.word_bounds(words, 4, 9, 30.0)
    assert words[3][1] < t0 <= words[4][0] and words[9][1] < t1 < words[10][0]


def test_pictures_under_music_never_cut_anyone_off():
    words = _words([(1.0, 1.4, "Watch"), (1.5, 1.9, "your"), (2.0, 2.4, "step,"), (2.5, 2.9, "don't"), (3.0, 3.4, "stop."),
                    (6.0, 6.4, "Very"), (6.5, 7.0, "blue.")])
    assert edit.cut_off(words, 0.5, 2.2)  # stops in the middle of a word
    assert edit.cut_off(words, 1.7, 4.0)  # starts halfway through the sentence
    assert edit.cut_off(words, 0.5, 2.45)  # stops after "step," with the sentence going on
    assert not edit.cut_off(words, 0.5, 4.0)  # the whole remark is heard
    assert not edit.cut_off(words, 5.5, 8.0) and not edit.cut_off(words, 3.6, 5.8)


def test_a_pause_after_um_is_not_an_ending():
    words = _words([(0, .4, "it"), (.5, .9, "reminds"), (1.0, 1.3, "me"), (1.4, 1.6, "of"), (1.7, 2.0, "um"),
                    (3.5, 3.9, "video"), (4.0, 4.5, "games."), (6.0, 6.3, "Next.")])
    assert script.snap(words, 0, 4) == (0, 6)
