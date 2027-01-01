"""Moments: sounds heard, close looks, and shots cut around the action and the reaction."""
import io
import json
import tarfile
import types

import numpy as np
import pytest

from avd import edit, llm, models, moments, script, sounds, understand

from test_film import film  # noqa: F401  (fixture)
from test_story import fake_model


def row(**kw):
    return kw  # sqlite rows are read by key, as dicts are


# ---------------------------------------------------------------- sounds

def test_slices_that_heard_a_sound_become_one_stretch():
    hits = {"laughter": [(4.0, 0.6), (4.5, 0.8), (5.0, 0.5), (9.0, 0.3)]}
    out = sounds.runs(hits, 12.0)
    assert out == [(5.0, 5.5, "laughter", 0.8), (9.5, 10.0, "laughter", 0.3)]  # pinned by the slices that did not hear it


def test_the_tagger_is_asked_slice_by_slice():
    class Model:
        def __init__(self):
            self.n = 0

        def create_stream(self):
            outer = self

            class S:
                def accept_waveform(self, rate, piece):
                    outer.n += 1
                    self.loud = float(np.abs(piece).max())
            return S()

        def compute(self, stream):
            ev = lambda name, p: types.SimpleNamespace(name=name, prob=p)  # noqa: E731
            return [ev("Laughter", 0.7), ev("Speech", 0.9)] if stream.loud > 0.3 else [ev("Speech", 0.9)]

    audio = np.zeros(sounds.RATE * 6, dtype=np.float32)
    audio[sounds.RATE * 2: sounds.RATE * 3] = 0.5 * np.sin(np.arange(sounds.RATE) / 5)  # a burst from 2 s to 3 s
    audio[:sounds.RATE * 2] = 0.01
    model = Model()
    out = sounds.tag(model, audio)
    assert out == [(2.0, 3.0, "laughter", 0.7)]  # the burst, to the half second
    assert "Speech" not in json.dumps(out)  # only the sounds that matter to an editor


def test_a_sudden_jump_in_sound_is_found():
    audio = np.full(sounds.RATE * 5, 0.003, dtype=np.float32)
    audio[int(sounds.RATE * 3.0):] = 0.4
    (hit,) = sounds.sudden(audio)
    assert hit[0] == pytest.approx(3.0, abs=0.06) and hit[2] == sounds.SUDDEN and hit[3] > 30


def test_model_archives_are_unpacked_flat_and_safely(tmp_path, monkeypatch):
    monkeypatch.setenv("AVD_CACHE", str(tmp_path))
    name = "test.tar.bz2"
    monkeypatch.setitem(models.MODELS, "t", (name, "https://example.invalid/never-fetched", ""))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for path, data in (("pack/model.int8.onnx", b"m"), ("pack/class_labels_indices.csv", b"c"), ("../escape.txt", b"x")):
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / name).write_bytes(buf.getvalue())  # already downloaded
    folder = models.model_dir("t")
    assert sorted(p.name for p in folder.iterdir()) == [".unpacked", "class_labels_indices.csv", "escape.txt", "model.int8.onnx"]
    assert not (tmp_path / "escape.txt").exists()  # nothing lands outside the model's folder


# ---------------------------------------------------------------- instants and beats

def test_instants_come_from_sounds_and_the_first_look():
    media = row(id=1, duration=30.0)
    heard = [row(t0=10.0, t1=12.0, label="laughter", score=0.8), row(t0=10.5, t1=11.0, label=sounds.SUDDEN, score=20.0),
             row(t0=20.0, t1=20.5, label="paper crinkling", score=0.5)]
    found = moments.instants(media, None, heard, [{"best_moment": 25.0, "interest": 4}], None)
    assert [round(i.t, 1) for i in found] == [10.0, 20.0, 25.0]  # the sudden sound joins the laughter
    assert found[0].why == ["laughter", sounds.SUDDEN]
    looks = moments.windows(found, 30.0, 6)
    assert looks == [(8.0, 13.0), (18.0, 23.0), (23.0, 28.0)] or looks[0] == (8.0, 13.0)
    assert all(b - a <= moments.MAX_LOOK for a, b in looks)


def test_the_models_log_is_held_to_what_can_be_trusted():
    data = {"framing": "close-up", "camera": "shaky", "beats": [
        {"t": 99, "kind": "action", "what": "rips   the paper", "who": "Mia", "strength": 9},
        {"t": 5.2, "kind": "dancing", "what": "", "who": "", "strength": 2},
        {"t": 4.0, "kind": "setup", "what": "holds a big red box", "who": "Mia", "strength": 3}]}
    out = moments.clean(data, 3.0, 8.0)
    assert [(b["t"], b["kind"], b["what"], b["strength"]) for b in out["beats"]] == [
        (4.0, "setup", "holds a big red box", 3), (8.0, "action", "rips the paper", 5)]


def test_beats_are_cut_as_an_editor_would():
    bs = [{"t": 5.0, "kind": "setup", "what": "holds the present", "strength": 3},
          {"t": 6.0, "kind": "action", "what": "rips the paper off", "strength": 5},
          {"t": 6.8, "kind": "reaction", "what": "shrieks, hands to face", "strength": 5},
          {"t": 20.0, "kind": "action", "what": "kicks the ball", "strength": 4},
          {"t": 26.0, "kind": "other", "what": "the camera pans", "strength": 2}]
    laughter = [row(t0=6.5, t1=10.0, label="laughter", score=0.9)]
    (present, kick) = moments.shots(bs, 7, 30.0, [], laughter)
    assert present.src_in == pytest.approx(4.7)  # in on the setup
    assert present.src_out == pytest.approx(10.3)  # out once the laughter has died down
    assert present.heard and present.strength == 5 and present.label.startswith("holds the present → rips")
    assert kick.src_in == pytest.approx(20.0 - moments.LEAD) and kick.seconds >= moments.SHORTEST and not kick.heard


def test_a_moment_does_not_cut_into_a_sentence():
    words = [(3.0, 3.4, "look"), (3.5, 3.8, "at"), (3.9, 4.2, "this."), (9.8, 10.2, "Oh"), (10.3, 10.9, "wow."), (11.0, 11.5, "Thank"), (11.6, 12.0, "you.")]
    bs = [{"t": 6.0, "kind": "action", "what": "opens it", "strength": 4}, {"t": 9.0, "kind": "reaction", "what": "gasps", "strength": 4}]
    (s,) = moments.shots(bs, 1, 30.0, words, [])
    assert s.src_out >= 10.9 and s.heard  # "Oh wow." is heard whole
    assert not edit.cut_off(words, s.src_in, s.src_out)


# ---------------------------------------------------------------- the close look, end to end

def fake_look(ep, system, user, images=None, schema=None, **kw):
    assert images and schema is moments.LOOK_SCHEMA  # pictures go to the model on this computer only
    assert ep.is_local
    times = [float(x.rstrip("s,.")) for x in user.split("at: ")[1].split("\n")[0].split(", ")]
    mid_t = times[len(times) // 2]
    return {"framing": "medium", "camera": "steady", "beats": [
        {"t": times[1], "kind": "setup", "what": "a child holds a parcel", "who": "a child", "strength": 3},
        {"t": mid_t, "kind": "action", "what": "rips the paper off in one pull", "who": "a child", "strength": 5},
        {"t": mid_t + 0.8, "kind": "reaction", "what": "squeals and hugs the box", "who": "a child", "strength": 5}]}


def test_close_looks_feed_the_edit(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    second = con.execute("SELECT id FROM media WHERE path LIKE '%20260702%'").fetchone()[0]
    con.execute("INSERT INTO sounds (media_id, t0, t1, label, score) VALUES (?, 3.5, 5.0, 'laughter', 0.8)", (second,))
    con.commit()
    monkeypatch.setattr(llm, "chat", fake_look)
    res = moments.look_at(con, proj.root, proj.settings, [second])
    assert res["looks"] >= 1 and res["failed"] == 0
    assert moments.look_at(con, proj.root, proj.settings, [second])["looks"] == 0  # looked at once, remembered
    (logged,) = moments.shots_for(con).values()
    assert logged[0].strength == 5 and "rips the paper" in logged[0].label
    cands = edit.candidates(con, proj.root)
    cut = [c for c in cands if c.media_id == second and c.moment]
    assert cut and cut[0].moment.startswith("a child holds a parcel → rips") and cut[0].role == "talk"  # the squeal is heard
    assert max(c.score for c in cands if c.media_id == second) == cut[0].score  # the moment beats a merely steady stretch


def test_the_script_can_be_built_from_moments(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    second = con.execute("SELECT id FROM media WHERE path LIKE '%20260702%'").fetchone()[0]
    con.execute("INSERT INTO sounds (media_id, t0, t1, label, score) VALUES (?, 3.5, 5.0, 'laughter', 0.8)", (second,))
    con.commit()
    asked = []
    planner = fake_model(asked)

    def chat(ep, system, user, images=None, schema=None, **kw):
        if schema is moments.LOOK_SCHEMA:
            return fake_look(ep, system, user, images, schema, **kw)
        if schema is script.FILM_SCHEMA:
            asked.append((system, user))
            ids = [w for w in user.split() if w.startswith(("p1.", "k"))]
            return {"outline": "Hello, then a present.", "script": ids, "chapters": [], "approach": "", "reasons": [{"id": i, "why": "x"} for i in ids]}
        return planner(ep, system, user, images, schema, **kw)

    monkeypatch.setattr(llm, "chat", chat)
    proj.settings.update(telling="story", exact_cuts=False)
    stages = []
    looked = []
    result = script.write(con, proj.settings, "x", look=lambda ids: (looked.append(ids), moments.look_at(con, proj.root, proj.settings, ids)),
                          enter=stages.append)
    assert stages == ["look", "film"] and second in looked[0]  # the clip the passage shows, and where laughter was heard
    film_asked = asked[-1][1]
    assert "MOMENTS" in film_asked and "rips the paper off in one pull" in film_asked
    assert "sounds: 0:03 laughter" in next(u for s, u in asked if "part 1 of" in s)  # the planner hears the reaction too
    kinds = {p["kind"] for p in result["passages"]}
    assert kinds == {"talk", "moment"}
    items = edit.build(con, proj.root, proj.settings)
    shot = next(c for c in items if c.moment and c.media_id == second and "rips" in c.moment)
    assert shot.role == "talk"  # played with its own sound: the squeal
    saved = next(r for r in edit.load(con) if r["moment"] and "rips" in r["moment"])
    assert saved["src_in"] == pytest.approx(shot.src_in)


def test_a_beat_repeated_frame_after_frame_is_one_beat():
    same = [{"t": 12.7 + 0.5 * k, "kind": "reaction", "what": "The car remains upright in snow.", "who": "", "strength": 2} for k in range(6)]
    data = {"beats": [{"t": 10.1, "kind": "action", "what": "the car tips off the ramp", "who": "", "strength": 4}] + same}
    out = moments.clean(data, 8.0, 16.0)["beats"]
    assert [b["t"] for b in out] == [10.1, 12.7]
    assert moments.label_for(out) == "the car tips off the ramp → The car remains upright in snow"


def test_a_short_last_picture_has_no_empty_row():
    import cv2
    frame = cv2.imencode(".jpg", np.full((90, 160, 3), 200, np.uint8))[1].tobytes()
    sheets = understand.grids([frame] * 6, [f"{k}s" for k in range(6)])
    shapes = [cv2.imdecode(np.frombuffer(s, np.uint8), cv2.IMREAD_COLOR).shape[:2] for s in sheets]
    assert shapes == [(186, 326), (90, 326)]


def test_each_scan_level_looks_at_more():
    assert moments.caps({}) == (1, 30) and not moments.full_looks({})  # quick: the strongest moment of the best clip of the best days
    assert moments.caps({"scan_level": "standard"}) == (3, 150) and moments.full_looks({"scan_level": "standard"})
    per, most = moments.caps({"scan_level": "deep"})
    assert per >= 1000 and most >= 1000
    assert moments.caps({"deep_scan": True}) == (per, most)  # a project from before there were levels
    assert moments.caps({"scan_level": "deep", "look_clips": 300}) == (per, 300)  # a set number still wins
