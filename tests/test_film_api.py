from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from avd.server import create_app

from test_film import film  # noqa: F401  (fixture)


@pytest.fixture
def client(film, tmp_path: Path):  # noqa: F811
    proj, con, _ = film
    con.close()
    return TestClient(create_app(tmp_path, proj))


def test_build_adjust_and_remove(client):
    assert client.get("/api/edit").json()["items"] == []
    built = client.post("/api/edit/build", json={"target_minutes": 0.5}).json()
    items = built["items"]
    assert len(items) > 5 and built["stats"]["seconds"] == pytest.approx(27, abs=3)
    assert built["music"] == 1 and all(i["thumb"] for i in items)

    clip = next(i for i in items if i["role"] == "broll")
    changed = client.post("/api/edit/item", json={"id": clip["id"], "src_in": clip["src_in"] + 0.5, "src_out": clip["src_out"]}).json()
    after = next(i for i in changed["items"] if i["id"] == clip["id"])
    assert after["manual"] is True and after["src_in"] == pytest.approx(clip["src_in"] + 0.5)
    assert client.post("/api/edit/item", json={"id": clip["id"], "src_in": 1.0, "src_out": 1.2}).status_code == 400

    photo = next(i for i in items if i["role"] == "photo")
    gone = client.post("/api/edit/remove", json={"id": photo["id"], "never": True}).json()
    assert all(i["media_id"] != photo["media_id"] for i in gone["items"])
    library = {i["id"]: i["c"] for i in client.get("/api/library").json()["items"]}
    assert library[photo["media_id"]] == "exclude"

    rebuilt = client.post("/api/edit/build", json={}).json()["items"]
    assert all(i["media_id"] != photo["media_id"] for i in rebuilt)  # what you removed stays out
    kept = [i for i in rebuilt if i["manual"]]
    assert len(kept) == 1 and kept[0]["src_in"] == pytest.approx(clip["src_in"] + 0.5)  # what you adjusted is kept
    assert client.post("/api/edit/remove", json={"id": 99999}).status_code == 404


def test_a_shot_can_be_duplicated_to_use_two_parts_of_it(client):
    items = client.post("/api/edit/build", json={"target_minutes": 0.5}).json()["items"]
    k, clip = next((k, i) for k, i in enumerate(items) if i["role"] == "broll" and 0 < k < len(items) - 1)
    out = client.post("/api/edit/duplicate", json={"id": clip["id"]}).json()
    after, new = out["items"], out["added"]
    assert len(after) == len(items) + 1
    ids = [i["id"] for i in after]
    assert ids[k] == new and ids[k + 1] == clip["id"]  # the copy is just in front of it
    assert ids[:k] == [i["id"] for i in items[:k]] and ids[k + 2:] == [i["id"] for i in items[k + 1:]]
    copy, orig = after[k], after[k + 1]
    assert (copy["media_id"], copy["src_in"], copy["src_out"]) == (orig["media_id"], orig["src_in"], orig["src_out"])
    assert copy["manual"] and orig["manual"]

    # Trim each to its own part; rebuilding keeps both, in that order.
    mid = (orig["src_in"] + orig["src_out"]) / 2
    client.post("/api/edit/item", json={"id": new, "src_in": orig["src_in"], "src_out": mid})
    client.post("/api/edit/item", json={"id": orig["id"], "src_in": mid, "src_out": orig["src_out"]})
    rebuilt = [i for i in client.post("/api/edit/build", json={}).json()["items"] if i["media_id"] == clip["media_id"]]
    assert [(i["src_in"], i["src_out"]) for i in rebuilt] == [(orig["src_in"], mid), (mid, orig["src_out"])]

    # A copy of the opening shot follows it, and does not open the film itself.
    first = after[0]["id"]
    client.post("/api/edit/lock", json={"id": first, "anchor": "start"})
    out = client.post("/api/edit/duplicate", json={"id": first}).json()
    assert [i["id"] for i in out["items"][:2]] == [first, out["added"]]
    assert out["items"][0]["anchor"] == "start" and not out["items"][1]["anchor"]
    assert client.post("/api/edit/duplicate", json={"id": 99999}).status_code == 404


def test_settings_export_and_outputs(client, monkeypatch):
    saved = client.post("/api/settings", json={"end_text": "Merry Christmas 2026!\nfrom us", "start_card": True}).json()
    assert saved["end_text"] == "Merry Christmas 2026!\nfrom us" and saved["start_card"] is True and saved["end_card"] is True
    assert client.post("/api/edit/export", json={}).status_code == 400  # nothing built yet
    client.post("/api/edit/build", json={})
    result = client.post("/api/edit/export", json={}).json()
    assert Path(result["fcpxml"]).is_file() and Path(result["music"]).is_file()
    assert client.get("/output/card-end.png").headers["content-type"] == "image/png"
    assert client.get("/output/card-start.png").headers["content-type"] == "image/png"
    assert client.get("/output/../project.json").status_code == 404
    assert client.get("/api/edit/render").json()["running"] is False

    # The saved file can be shown in its folder; nothing outside the output folder can.
    opened = []
    monkeypatch.setattr("avd.server.subprocess.Popen", lambda cmd, *a, **k: opened.append(cmd))
    name = Path(result["fcpxml"]).name
    assert client.post("/api/output/show", json={"name": name}).json() == {"shown": name}
    assert len(opened) == 1 and name in " ".join(opened[0])
    assert client.post("/api/output/show", json={"name": "../project.json"}).status_code == 404
    assert client.post("/api/output/show", json={"name": "gone.xml"}).status_code == 404
    assert len(opened) == 1


def test_smart_status_voices_and_descriptions(client, film):  # noqa: F811
    import json
    import sqlite3

    proj, _, first = film
    con = sqlite3.connect(proj.db_path)
    speech_id = con.execute("SELECT id FROM speech WHERE media_id = ? ORDER BY t0 LIMIT 1", (first,)).fetchone()[0]
    con.execute("INSERT INTO voices (id, name, suggested, n_segments, sample_speech) VALUES (1, 'Robin', 1, 6, ?)", (speech_id,))
    con.execute("UPDATE speech SET voice_id = 1, speaker = 'Robin' WHERE media_id = ?", (first,))
    con.execute("INSERT INTO described (media_id, t0, t1, data, model) VALUES (?, 0, 8, ?, 'm')",
                (first, json.dumps({"summary": "A child opens a present.", "kind": "family_moment", "interest": 4, "occasion": "birthday"})))
    con.commit()
    con.close()

    status = client.get("/api/smart").json()
    assert status["running"] is False and status["voices"] == 1 and status["vision_model"] == "qwen3-vl:8b-instruct"
    assert status["describe_pending"] == 12 and status["planner_elsewhere"] is False

    heard = client.get("/api/voices").json()["voices"]
    assert heard == [{"id": 1, "name": "Robin", "suggested": True, "camera": False, "n_segments": 6, "media_id": first, "t0": 1.0, "t1": 1.9}]
    renamed = client.post("/api/voices/1", json={"name": "Mia"}).json()["voices"][0]
    assert renamed["name"] == "Mia" and renamed["suggested"] is False
    assert client.post("/api/voices/9", json={"name": "x"}).status_code == 404

    detail = client.get(f"/api/media/{first}").json()
    assert detail["speech"][0]["speaker"] == "Mia"  # naming a voice labels what it said
    assert detail["described"][0]["summary"] == "A child opens a present."
    assert first in client.get("/api/search", params={"q": "opens a present"}).json()["ids"]  # search covers descriptions

    saved = client.post("/api/settings", json={"brief": "Birthdays matter."}).json()
    assert saved["brief"] == "Birthdays matter." and client.get("/api/edit").json()["settings"]["brief"] == "Birthdays matter."


def test_project_settings_from_the_first_tab(client):
    saved = client.post("/api/settings", json={"name": "  Our Year  ", "mood": "Funny", "target_minutes": 500}).json()
    assert saved["name"] == "Our Year" and saved["mood"] == "Funny" and saved["target_minutes"] == 120.0  # kept within reason
    state = client.get("/api/state").json()["project"]
    assert state["name"] == "Our Year" and state["slug"] == "film"  # renaming does not move the folder
    assert (state["settings"]["target_minutes"], state["settings"]["mood"], state["settings"]["brief"]) == (120.0, "Funny", "")
    assert client.post("/api/settings", json={"name": "   "}).json()["name"] == "Our Year"  # a blank name is ignored


def _levels(con, proj):
    """For each shot: (shot, its own sound's loudness, the music's peak), from a fresh mix."""
    import numpy as np

    from avd import audio, render

    shots, total = render.timeline(con, proj, proj.root / "output")
    sound, bed = render.mix(shots, total, proj)
    out = []
    for s in shots:
        a, b = int(s.start / 30 * audio.SR) + audio.SR // 4, int((s.start + s.frames) / 30 * audio.SR) - audio.SR // 4
        out.append((s, audio.loudness_db((sound - bed)[a:b]) if b > a else -99.0, float(np.abs(bed[a:b]).max()) if b > a else 0.0))
    return out


def test_each_shot_can_be_muted_mixed_or_heard_alone(client, film):  # noqa: F811
    from avd import db

    proj = film[0]
    proj.settings["mixed_share"] = 0.0  # this copy is the test's own: nothing is mixed in unless chosen
    client.post("/api/settings", json={"mixed_share": 0.0})
    items = client.post("/api/edit/build", json={"target_minutes": 0.5}).json()["items"]
    clips = [i for i in items if i["role"] == "broll" and i["has_audio"]]
    photo = next(i for i in items if i["kind"] == "photo")
    assert len(clips) >= 3 and all(i["heard"] == "muted" and i["sound"] is None for i in clips)
    assert client.post("/api/edit/sound", json={"id": photo["id"], "sound": "alone"}).status_code == 400
    assert client.post("/api/edit/sound", json={"id": clips[0]["id"], "sound": "loud"}).status_code == 400
    for clip, choice in zip(clips, ("alone", "mixed", "muted")):
        after = client.post("/api/edit/sound", json={"id": clip["id"], "sound": choice}).json()["items"]
        marked = next(i for i in after if i["id"] == clip["id"])
        assert marked["sound"] == marked["heard"] == choice and marked["manual"]  # yours now: a rebuild keeps it
    rebuilt = client.post("/api/edit/build", json={"target_minutes": 0.5}).json()["items"]
    assert sorted(i["sound"] for i in rebuilt if i["sound"]) == ["alone", "mixed", "muted"]

    con = db.connect(proj.db_path)  # the app's own connection was closed
    by = {s.heard: (own, music) for s, own, music in _levels(con, proj) if s.role == "broll" and s.has_audio}
    assert by["alone"][1] < 1e-4 and by["alone"][0] == pytest.approx(proj.settings["speech_db"], abs=4)  # no music; up at full level
    assert by["mixed"][1] > 0.01 and by["mixed"][0] > -45  # heard, with the music
    assert by["muted"][1] > 0.01 and by["muted"][0] < -60  # only the music

    alone = next(i for i in rebuilt if i["sound"] == "alone")
    back = client.post("/api/edit/sound", json={"id": alone["id"], "sound": None}).json()["items"]
    assert next(i for i in back if i["id"] == alone["id"])["heard"] == "muted"  # the film's mix again


def test_the_mix_share_chooses_which_video_is_heard(client, film):  # noqa: F811
    proj = film[0]
    client.post("/api/edit/build", json={"target_minutes": 0.5})

    def mixed(share):
        client.post("/api/settings", json={"mixed_share": share})
        return [i for i in client.get("/api/edit").json()["items"] if i["heard"] == "mixed"]

    able = [i for i in client.get("/api/edit").json()["items"] if i["role"] == "broll" and i["has_audio"] and not i["quiet"]]
    assert mixed(0.0) == [] and len(mixed(1.0)) == len(able) > 0
    assert 0 < len(mixed(0.1)) < len(able)
    assert client.post("/api/settings", json={"mixed_share": 3}).json()["mixed_share"] == 1.0


def test_a_shot_chosen_before_choices_existed_is_still_heard_alone(tmp_path):
    import sqlite3

    from avd import db

    path = tmp_path / "library.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA.replace("    sound TEXT ", "    own_sound INTEGER DEFAULT 0 "))
    old.execute("INSERT INTO edit_items (pos, media_id, role, src_in, src_out, own_sound) VALUES (0, 1, 'broll', 0, 3, 1)")
    old.commit()
    old.close()
    assert db.connect(path).execute("SELECT sound FROM edit_items").fetchone()[0] == "alone"
