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


def test_settings_export_and_outputs(client):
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


def test_a_shot_heard_on_its_own_has_no_music_under_it(client, film):  # noqa: F811
    import numpy as np

    from avd import audio, db, render

    proj = film[0]
    con = db.connect(proj.db_path)  # the app's own connection was closed
    items = client.post("/api/edit/build", json={"target_minutes": 0.5}).json()["items"]
    clip = next(i for i in items if i["role"] == "broll" and i["has_audio"])
    photo = next(i for i in items if i["kind"] == "photo")
    assert client.post("/api/edit/sound", json={"id": photo["id"], "own_sound": True}).status_code == 400
    after = client.post("/api/edit/sound", json={"id": clip["id"], "own_sound": True}).json()["items"]
    marked = next(i for i in after if i["id"] == clip["id"])
    assert marked["own_sound"] and marked["manual"]  # yours now: a rebuild keeps it
    rebuilt = client.post("/api/edit/build", json={"target_minutes": 0.5}).json()["items"]
    assert any(i["media_id"] == clip["media_id"] and i["own_sound"] for i in rebuilt)

    shots, total = render.timeline(con, proj, proj.root / "output")
    alone = next(s for s in shots if s.own_sound)
    sound, bed = render.mix(shots, total, proj)
    a0, a1 = int(alone.start / 30 * audio.SR), int((alone.start + alone.frames) / 30 * audio.SR)
    assert np.abs(bed[a0:a1]).max() < 1e-4  # no music at all
    assert audio.loudness_db(sound[a0:a1]) == pytest.approx(proj.settings["speech_db"], abs=4)  # its own sound, up at full level
    assert np.abs(bed).max() > 0.03  # the music plays elsewhere

    client.post("/api/edit/sound", json={"id": next(i["id"] for i in rebuilt if i["own_sound"]), "own_sound": False})
    assert not any(s.own_sound for s in render.timeline(con, proj, proj.root / "output")[0])


def test_the_mix_share_chooses_which_video_is_heard(client, film):  # noqa: F811
    import numpy as np

    from avd import audio, db, render

    proj = film[0]
    client.post("/api/edit/build", json={"target_minutes": 0.5})
    con = db.connect(proj.db_path)

    def heard(share):
        items = client.post("/api/settings", json={"mixed_share": share}).json() and client.get("/api/edit").json()["items"]
        proj.settings["mixed_share"] = share  # the server saved it; this copy is the test's own
        shots, total = render.timeline(con, proj, proj.root / "output")
        sound, bed = render.mix(shots, total, proj)
        clips = sound - bed
        level = {}
        for s in shots:
            if s.role == "broll" and s.has_audio:
                a, b = int(s.start / 30 * audio.SR) + audio.SR // 4, int((s.start + s.frames) / 30 * audio.SR) - audio.SR // 4
                level[s.mixed] = max(level.get(s.mixed, -99.0), audio.loudness_db(clips[a:b]) if b > a else -99.0)
        return [i for i in items if i["mixed"]], level

    none, level = heard(0.0)
    assert none == [] and level.get(False, -99) < -60  # muted under the music
    every, level = heard(1.0)
    able = [i for i in client.get("/api/edit").json()["items"] if i["role"] == "broll" and i["has_audio"] and not i["quiet"]]
    assert len(every) == len(able) > 0 and level[True] > -45  # mixed in, and heard
    some, _ = heard(0.1)
    assert 0 < len(some) < len(able)
    assert client.post("/api/settings", json={"mixed_share": 3}).json()["mixed_share"] == 1.0
