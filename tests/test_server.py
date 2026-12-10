import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_photo, make_video
from avd import db, people, pipeline
from avd.ingest import ingest
from avd.project import Project
from avd.runlock import RunLock, is_running
from avd.server import create_app


@pytest.fixture
def client(tmp_path: Path):
    src = tmp_path / "source"
    (src / "July trip").mkdir(parents=True)
    make_video(src / "July trip" / "20260704_101500.mp4", [(1, 90, 3.0), (2, 170, 3.0)])
    make_photo(src / "July trip" / "DSC_0001.jpg", 3, size=(1500, 2000), exif_date="2026:07:04 10:20:00")
    make_photo(src / "July trip" / "DSC_0002.jpg", 4, size=(1500, 2000), exif_date="2026:07:04 15:00:00")
    make_photo(src / "DSC_0003.jpg", 5, size=(1500, 2000), exif_date="2026:08:24 18:00:00")
    proj = Project(root=tmp_path / "projects" / "test", name="Test", sources=[str(src)])
    proj.settings["workers"] = 1
    proj.save()
    con = db.connect(proj.db_path)
    ingest(con, proj.sources)
    pipeline.run_visual(proj, con, faces=False)
    pipeline.run_events(proj, con)
    # Three face groups, as analysis would leave them.
    rng = np.random.default_rng(1)
    for person, centre in enumerate(rng.normal(size=(3, 128))):
        for k in range(4):  # seen four times, at different moments (one person is never twice in a frame)
            con.execute("INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, embedding) VALUES (?, ?, .4, .3, .2, .3, .9, 90, ?)",
                        (person + 1, 10.0 * k, (centre + 0.3 * rng.normal(size=128)).astype(np.float32).tobytes()))
    people.rebuild(con, proj.root, 0.42)
    con.close()
    return TestClient(create_app(tmp_path, proj))


def test_the_page_is_never_kept_stale(client):
    """After an update the page and its script must match: the browser checks for a newer copy each time."""
    for path in ("/", "/app.js", "/index.html"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", path
    assert client.get("/", headers={"if-none-match": client.get("/").headers["etag"]}).status_code == 304  # unchanged: not sent again


def test_state_and_library(client):
    state = client.get("/api/state").json()
    assert state["project"]["name"] == "Test" and state["project"]["running"] is False
    assert state["projects"] == [{"slug": "test", "name": "Test"}]

    lib = client.get("/api/library").json()
    assert len(lib["items"]) == 4
    assert sorted(lib["folders"]) == ["source", "source/July trip"]
    video = next(i for i in lib["items"] if i["k"] == "v")
    assert video["n"] == 3 and video["d"] == 6.0 and video["th"].startswith("cache/thumbs/")
    assert client.get(f"/{video['th']}").headers["content-type"] == "image/webp"
    assert [i["t"][:10] for i in lib["items"]] == ["2026-07-04", "2026-07-04", "2026-07-04", "2026-08-24"]


def test_choices_trim_and_detail(client):
    lib = client.get("/api/library").json()
    video = next(i for i in lib["items"] if i["k"] == "v")
    photo = next(i for i in lib["items"] if i["k"] == "p")
    assert client.post("/api/choice", json={"ids": [video["id"]], "choice": "pin"}).json() == {"updated": 1}
    assert client.post("/api/choice", json={"ids": [photo["id"]], "choice": "exclude"}).status_code == 200
    assert client.post("/api/choice", json={"ids": [photo["id"]], "choice": "maybe"}).status_code == 400
    choices = {i["id"]: i["c"] for i in client.get("/api/library").json()["items"]}
    assert choices[video["id"]] == "pin" and choices[photo["id"]] == "exclude"

    assert client.post("/api/trim", json={"id": video["id"], "trim_in": 1.5, "trim_out": 4.0}).status_code == 200
    assert client.post("/api/trim", json={"id": video["id"], "trim_in": 4.0, "trim_out": 1.0}).status_code == 400
    detail = client.get(f"/api/media/{video['id']}").json()
    assert (detail["trim_in"], detail["trim_out"], detail["choice"]) == (1.5, 4.0, "pin")
    assert len(detail["thumbs"]) == 3 and detail["name"] == "20260704_101500.mp4"
    assert client.get("/api/search", params={"q": "July trip"}).json()["ids"]
    assert client.get("/api/media/99999").status_code == 404


def test_files_are_served_by_id_only(client):
    video = next(i for i in client.get("/api/library").json()["items"] if i["k"] == "v")
    r = client.get(f"/file/{video['id']}", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100  # seeking in the player needs ranges
    assert client.get("/file/99999").status_code == 404
    # The cache route cannot be used to read outside the project's cache folder.
    assert client.get("/cache/../project.json").status_code == 404
    assert client.get("/cache/%2e%2e/library.db").status_code == 404
    assert client.get("/api/quickthumb/1").headers["content-type"] == "image/jpeg"


def test_only_local_json_requests(client):
    assert client.get("/api/state", headers={"host": "evil.example"}).status_code == 403
    # A cross-site form post cannot change anything.
    assert client.post("/api/choice", data={"ids": "1"}).status_code == 415


def test_people_ranks_and_merging(client):
    groups = client.get("/api/people").json()["people"]
    assert len(groups) == 3 and all(g["tier"] is None and len(g["ids"]) == 1 for g in groups)
    a, b, c = (g["id"] for g in groups)

    # Rank one, then give a second group the same name: they become one person with that rank.
    client.post(f"/api/people/{a}", json={"name": "Robin", "tier": "star"})
    after = client.post(f"/api/people/{b}", json={"name": " Robin "}).json()["people"]
    assert len(after) == 2
    robin = after[0]  # ranked people come first
    assert (robin["name"], robin["tier"], sorted(robin["ids"])) == ("Robin", "star", sorted([a, b]))
    assert robin["n_media"] == 2 and len(robin["looks"]) == 1  # the other face group is kept as a second look
    assert after[1]["name"] is None and after[1]["tier"] is None

    # Changing the rank or the name through either group changes the whole person.
    changed = client.post(f"/api/people/{b}", json={"tier": "costar", "name": "Katherine"}).json()["people"][0]
    assert (changed["name"], changed["tier"], len(changed["ids"])) == ("Katherine", "costar", 2)
    assert client.post(f"/api/people/{a}", json={"tier": "villain"}).status_code == 400
    cleared = client.post(f"/api/people/{a}", json={"tier": None}).json()["people"]
    assert all(g["tier"] is None for g in cleared)

    hidden = client.post(f"/api/people/{c}", json={"hidden": True}).json()["people"]
    assert {g["id"]: g["hidden"] for g in hidden}[c] is True
    assert client.post("/api/people/999", json={"name": "x"}).status_code == 404


def test_explicit_merge(client):
    a, b, c = (g["id"] for g in client.get("/api/people").json()["people"])
    assert client.post("/api/people/merge", json={"ids": [a]}).status_code == 400
    # Two unnamed groups: merged under a placeholder name to be changed later.
    merged = client.post("/api/people/merge", json={"ids": [a, b]}).json()["people"]
    assert len(merged) == 2
    one = next(g for g in merged if len(g["ids"]) == 2)
    assert one["name"] == f"Person {min(a, b)}"
    # Merging in a ranked, named group: the name and the rank carry over to all three.
    client.post(f"/api/people/{c}", json={"name": "Grandma", "tier": "character"})
    everyone = client.post("/api/people/merge", json={"ids": [c, a]}).json()["people"]
    assert len(everyone) == 1 and everyone[0]["tier"] == "character" and len(everyone[0]["ids"]) == 3
    assert everyone[0]["name"] in ("Grandma", f"Person {min(a, b)}")


def test_labels_survive_reclustering(client, tmp_path):
    groups = client.get("/api/people").json()["people"]
    client.post(f"/api/people/{groups[0]['id']}", json={"name": "Robin", "tier": "star"})
    client.post(f"/api/people/{groups[2]['id']}", json={"hidden": True})
    root = tmp_path / "projects" / "test"
    con = db.connect(root / "library.db")
    people.rebuild(con, root, 0.42)
    con.close()
    after = client.get("/api/people").json()["people"]
    assert sum(g["name"] == "Robin" and g["tier"] == "star" for g in after) == 1
    assert sum(g["hidden"] for g in after) == 1


def test_rank_decides_what_a_face_is_worth():
    w = people.weight
    assert w("star", "Robin", 0) > w("costar", "Mum", 0) > w("character", "Grandma", 0) > w(None, "Neighbour", 0)
    assert w(None, "Neighbour", 0) > w(None, None, 0) > w("extra", "Waiter", 0) > w("star", "Robin", 1)  # hidden beats everything, downwards
    assert people.best_tier(["extra", None, "costar"]) == "costar" and people.best_tier([None]) is None


def test_photo_highlights_per_period_and_export(client, tmp_path):
    got = client.get("/api/highlights").json()
    assert (got["count"], got["period"]) == (5, "month")
    assert [p["key"] for p in got["periods"]] == ["2026-07", "2026-08"] and got["periods"][0]["label"] == "July 2026"
    assert all(i["pick"] and i["thumb"] for p in got["periods"] for i in p["items"])  # fewer photos than asked for: all are picks

    # One best photo per period: the automatic pick is exported with no clicks at all.
    one = client.get("/api/highlights", params={"count": 1, "period": "month"}).json()
    assert [sum(i["pick"] for i in p["items"]) for p in one["periods"]] == [1, 1]
    out = tmp_path / "highlights"
    result = client.post("/api/highlights/export", json={"folder": str(out)}).json()
    assert (result["chosen"], result["copied"], result["periods"]) == (2, 2, 2)
    assert len(list((out / "2026-07 July 2026").glob("*.jpg"))) == 1 and (out / "2026-08 August 2026" / "DSC_0003.jpg").is_file()
    assert client.post("/api/highlights/export", json={"folder": str(out)}).json()["copied"] == 0  # no duplicates on repeat
    assert Project.load(tmp_path / "projects" / "test").settings["highlights_folder"] == str(out)  # the chooser opens there next time

    # Turning a photo on adds it to the automatic pick; turning the pick off leaves only yours.
    july = one["periods"][0]["items"]
    pick = next(i["id"] for i in july if i["pick"])
    other = next(i["id"] for i in july if not i["pick"])
    client.post("/api/highlights", json={"ids": [other], "on": True})
    again = client.get("/api/highlights").json()["periods"][0]["items"]
    assert [(i["on"], i["mine"]) for i in again if i["id"] in (pick, other)] == [(True, 0), (True, 1)][:: 1 if pick < other else -1]
    out2 = tmp_path / "highlights2"
    client.post("/api/highlights/export", json={"folder": str(out2)})
    assert len(list((out2 / "2026-07 July 2026").glob("*.jpg"))) == 2
    client.post("/api/highlights", json={"ids": [pick], "on": False, "pick": True})
    again = {i["id"]: i for i in client.get("/api/highlights").json()["periods"][0]["items"]}
    assert (again[pick]["on"], again[pick]["mine"], again[other]["on"]) == (False, -1, True)
    client.post("/api/highlights", json={"ids": [pick], "on": True, "pick": True})  # back to the app's own pick
    assert {i["id"]: i for i in client.get("/api/highlights").json()["periods"][0]["items"]}[pick]["mine"] == 0

    # A month can be left out altogether: nothing from it is on or copied, until it is put back.
    client.post("/api/highlights/skip", json={"key": "2026-07", "skip": True})
    july = client.get("/api/highlights").json()["periods"][0]
    assert july["skipped"] and not any(i["on"] for i in july["items"])
    out3 = tmp_path / "highlights3"
    assert client.post("/api/highlights/export", json={"folder": str(out3)}).json()["periods"] == 1
    assert not (out3 / "2026-07 July 2026").exists() and (out3 / "2026-08 August 2026").is_dir()
    client.post("/api/highlights/skip", json={"key": "2026-07", "skip": False})
    assert not client.get("/api/highlights").json()["periods"][0]["skipped"]

    # Other periods group differently; the choice is remembered with the project.
    assert len(client.get("/api/highlights", params={"period": "day"}).json()["periods"]) == 2
    assert [p["key"] for p in client.get("/api/highlights", params={"period": "year"}).json()["periods"]] == ["2026"]
    assert client.get("/api/highlights").json()["period"] == "year"


def test_a_burst_of_photos_is_one_moment(tmp_path):
    """Six shots of the same pose in a minute are one moment: one pick, the rest a click away,
    and a photo taken later that day is still there to choose, however it ranks."""
    from datetime import datetime

    from avd import highlights

    src = tmp_path / "source"
    src.mkdir()
    for k in range(6):  # a burst, seconds apart
        make_photo(src / f"BURST_{k}.jpg", 7, size=(3000, 4000), exif_date=f"2026:12:05 11:40:{10 * k:02d}")
    make_photo(src / "EARLIER.jpg", 3, size=(1500, 2000), exif_date="2026:12:05 09:30:00")
    make_photo(src / "LATER.jpg", 5, size=(1500, 2000), exif_date="2026:12:08 16:00:00")
    proj = Project(root=tmp_path / "p", name="P", sources=[str(src)])
    proj.settings["workers"] = 1
    con = db.connect(proj.db_path)
    ingest(con, proj.sources)
    pipeline.run_visual(proj, con, faces=False)
    times = [datetime(2026, 12, 5, 11, 40, s) for s in (0, 30, 59)] + [datetime(2026, 12, 5, 11, 46), datetime(2026, 12, 5, 11, 47)]
    assert highlights.moments(times) == [0, 0, 0, 1, 1]
    span = [datetime(2026, 12, 5, 11, 0) + (datetime(2026, 1, 1, 0, 1) - datetime(2026, 1, 1)) * k for k in range(15)]
    assert max(highlights.moments(span)) == 1  # a minute apart for a quarter of an hour: split at ten minutes

    (dec,) = highlights.suggest(con, 3, "month")
    assert dec["photos"] == 8 and dec["moments"] == 3
    burst = [i for i in dec["items"] if i["moment"] == dec["items"][1]["moment"]]
    assert len(burst) == 6 and sum(i["lead"] for i in burst) == 1 and all(i["similar"] == 5 for i in burst)
    assert sum(i["pick"] for i in burst) == 1  # however well the burst scores, one of it while there are other moments
    assert all(i["pick"] for i in dec["items"] if i["lead"])  # every moment is offered and, with so few, picked
    assert [i["t"] for i in dec["items"]] == sorted(i["t"] for i in dec["items"])  # in the order they were taken
    (dec,) = highlights.suggest(con, 5, "month")
    assert sum(i["pick"] for i in dec["items"]) == 5  # short on moments: the full count still, from the best of what is left

    # Only the best moments are offered when asked, and always any moment with a photo that is on.
    (dec,) = highlights.suggest(con, 1, "month", shown=2)
    assert (dec["moments"], dec["shown"], len({i["moment"] for i in dec["items"]})) == (3, 2, 2)
    (every,) = highlights.suggest(con, 1, "month")
    left_out = next(i["id"] for i in every["items"] if i["moment"] not in {j["moment"] for j in dec["items"]})
    con.execute("UPDATE media SET calendar = 1 WHERE id = ?", (left_out,))
    (dec,) = highlights.suggest(con, 1, "month", shown=1)  # one asked for, but the pick and yours are both on
    assert dec["shown"] == 2 and next(i for i in dec["items"] if i["id"] == left_out)["on"]


def test_the_best_moments_are_varied():
    """A second birthday-cake moment gives way to a different scene that scores a little lower."""
    from avd import highlights

    cake = highlights.words("Robin blows out the candles on a birthday cake") | {"#1"}
    a = {"moment": 0, "score": 1.0, "day": "2026-12-05", "marks": cake}
    b = {"moment": 1, "score": 0.95, "day": "2026-12-05", "marks": cake | {"cheers"}}
    c = {"moment": 2, "score": 0.85, "day": "2026-12-12", "marks": highlights.words("Sam sledging down a snowy hill") | {"#2"}}
    assert [m["moment"] for m in highlights.varied([a, b, c], 2)] == [0, 2, 1]
    assert highlights.likeness(a, a) == 1.0 and highlights.likeness(a, c) == 0.0


def test_projects_and_sources(client, tmp_path):
    extra = tmp_path / "more"
    extra.mkdir()
    state = client.post("/api/sources", json={"add": str(extra)}).json()
    assert str(extra) in state["project"]["sources"]
    assert client.post("/api/sources", json={"add": str(tmp_path / "nope")}).status_code == 400
    assert str(extra) not in client.post("/api/sources", json={"remove": str(extra)}).json()["project"]["sources"]
    assert client.post("/api/music", json={"add": str(extra)}).status_code == 400

    created = client.post("/api/projects", json={"name": "Second Film"}).json()
    assert created["project"]["slug"] == "second-film" and len(created["projects"]) == 2
    assert client.get("/api/library").json()["items"] == []
    assert client.post("/api/open", json={"slug": "test"}).json()["project"]["name"] == "Test"
    assert client.post("/api/open", json={"slug": "../../etc"}).status_code == 404


def test_run_lock(tmp_path):
    assert not is_running(tmp_path)
    with RunLock(tmp_path):
        assert is_running(tmp_path)
        assert not RunLock(tmp_path).acquire()
    assert not is_running(tmp_path)


def test_quit_closes_the_app_and_says_what_carries_on(client):
    closed = []
    client.app.state.shutdown = lambda: closed.append(True)
    assert client.get("/api/busy").json() == {"busy": []}
    assert client.post("/api/quit", json={}).json() == {"quitting": True, "left_running": []}
    assert closed == [True]  # told the server to stop, after answering


def test_photo_highlights_are_off_until_turned_on(client, tmp_path):
    assert client.get("/api/state").json()["project"]["settings"]["photo_highlights"] is False
    assert client.post("/api/settings", json={"photo_highlights": True}).json()["photo_highlights"] is True
    cfg = tmp_path / "projects" / "test" / "project.json"
    assert Project.load(cfg.parent).settings["photo_highlights"] is True
    # A project from before it was optional opens with it off.
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["settings"].pop("photo_highlights")
    cfg.write_text(json.dumps(data), encoding="utf-8")
    assert Project.load(cfg.parent).settings["photo_highlights"] is False


def test_scan_level_is_a_project_setting_with_estimates(client, tmp_path):
    assert client.get("/api/state").json()["project"]["summary"]["looked"] == 0
    assert client.get("/api/state").json()["project"]["settings"]["scan_level"] == "quick"
    p = client.get("/api/progress").json()
    est = p["estimates"]
    assert p["level"] == "quick" and est["quick"] <= est["standard"] <= est["deep"]  # more thorough takes longer
    assert client.post("/api/settings", json={"scan_level": "deep"}).status_code == 200
    assert client.get("/api/progress").json()["level"] == "deep"
    assert client.post("/api/settings", json={"scan_level": "thorough"}).status_code == 400
    # A project saved when Deep scan was a tick box keeps it.
    cfg = tmp_path / "projects" / "test" / "project.json"
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["settings"].pop("scan_level")
    data["settings"]["deep_scan"] = True
    cfg.write_text(json.dumps(data), encoding="utf-8")
    assert Project.load(cfg.parent).settings["scan_level"] == "deep"


def test_direct_waits_for_a_scan(client, tmp_path):
    con = db.connect(tmp_path / "projects" / "test" / "library.db")
    con.execute("DELETE FROM done WHERE stage = 'visual'")
    con.commit()
    con.close()
    r = client.post("/api/smart", json={"action": "start"})
    assert r.status_code == 400 and "Scan" in r.json()["detail"]
    assert client.get("/api/smart").json()["scan"]["never"] is True


def test_who_filmed_a_clip_and_the_camera_voice(client, tmp_path):
    con = db.connect(tmp_path / "projects" / "test" / "library.db")
    mid = con.execute("SELECT id FROM media WHERE kind = 'video'").fetchone()[0]
    con.execute("INSERT INTO voices (id, name, suggested, n_segments) VALUES (1, 'Robin', 1, 5)")
    con.execute("INSERT INTO speech (media_id, t0, t1, text, voice_id, speaker) VALUES (?, 0, 1, 'Wow', 1, 'Robin')", (mid,))
    con.commit()
    con.close()
    (v,) = client.post("/api/voices/1", json={"camera": True}).json()["voices"]
    assert v["camera"] and v["name"] is None  # the guess from who was on screen is dropped
    (v,) = client.post("/api/voices/1", json={"name": "Dad"}).json()["voices"]
    assert v["camera"] and v["name"] == "Dad"
    assert client.get(f"/api/media/{mid}").json()["speech"][0]["speaker"] == "Dad, behind the camera"
    client.post("/api/filmed_by", json={"media_ids": [mid], "name": "Grandma"})
    d = client.get(f"/api/media/{mid}").json()
    assert d["filmed_by"] == "Grandma" and d["speech"][0]["speaker"] == "Dad"
