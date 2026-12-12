"""Date limits, output settings, title cards, locking, and project files."""
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from avd import archive, db, edit, render
from avd.ingest import OUTSIDE, apply_date_range
from avd.project import Project
from avd.server import create_app

from test_film import film  # noqa: F401  (fixture)


@pytest.fixture
def client(film, tmp_path: Path):  # noqa: F811
    proj, con, _ = film
    con.close()
    return TestClient(create_app(tmp_path, proj))


def test_date_limits_set_media_aside_without_deleting(film):  # noqa: F811
    proj, con, _ = film
    total = con.execute(f"SELECT COUNT(*) FROM media WHERE {db.ACTIVE}").fetchone()[0]
    assert total == 12  # four days of July, three files each
    assert apply_date_range(con, "2026-07-02", "2026-07-03") == 6
    assert con.execute(f"SELECT COUNT(*) FROM media WHERE {db.ACTIVE}").fetchone()[0] == 6
    assert {r[0][:10] for r in con.execute(f"SELECT captured_at FROM media WHERE {db.ACTIVE}")} == {"2026-07-02", "2026-07-03"}
    assert con.execute("SELECT COUNT(*) FROM media WHERE error = ?", (OUTSIDE,)).fetchone()[0] == 6
    assert apply_date_range(con, "", None) == 0  # widening the dates brings everything back
    assert con.execute(f"SELECT COUNT(*) FROM media WHERE {db.ACTIVE}").fetchone()[0] == 12


def test_dates_from_the_project_tab(client):
    assert len(client.get("/api/library").json()["items"]) == 12
    saved = client.post("/api/settings", json={"date_from": "2026-07-03", "date_to": ""}).json()
    assert saved["date_from"] == "2026-07-03"
    assert {i["t"][:10] for i in client.get("/api/library").json()["items"]} == {"2026-07-03", "2026-07-04"}
    assert client.get("/api/state").json()["project"]["summary"]["outside"] == 6
    assert client.post("/api/settings", json={"date_from": "3 July"}).status_code == 400
    assert client.post("/api/settings", json={"date_from": "2026-07-04", "date_to": "2026-07-01"}).status_code == 400


def test_output_size_follows_resolution_and_shape():
    size = render.output_size
    assert size({"resolution": "1080p", "aspect": "16:9"}) == (1920, 1080)
    assert size({"resolution": "1080p", "aspect": "9:16"}) == (1080, 1920)  # portrait
    assert size({"resolution": "4k", "aspect": "16:9"}) == (3840, 2160)
    assert size({"resolution": "480p", "aspect": "4:3"}) == (640, 480)
    assert size({"resolution": "720p", "aspect": "16:10"}) == (1152, 720)
    assert size({"resolution": "720p", "aspect": "1:1"}) == (720, 720)
    assert size({"resolution": "4k", "aspect": "16:9"}, preview=True) == (960, 540)
    assert all(w % 2 == 0 and h % 2 == 0 for r in render.RESOLUTIONS for a in render.ASPECTS for w, h in [size({"resolution": r, "aspect": a})])


def test_settings_are_checked(client):
    ok = client.post("/api/settings", json={"resolution": "720p", "aspect": "9:16", "quality": "medium", "codec": "hevc"}).json()
    assert ok["size"] == [720, 1280] and ok["codec"] == "hevc"
    for bad in ({"resolution": "8k"}, {"aspect": "3:1"}, {"quality": "ultra"}, {"codec": "divx"}, {"highlights_period": "decade"}):
        assert client.post("/api/settings", json=bad).status_code == 400
    options = client.get("/api/state").json()["project"]["options"]
    assert "h264" in options["codecs"] and options["resolutions"][0] == "480p" and "9:16" in options["aspects"]


@pytest.mark.parametrize("codec, quality", [("h264", "lossless"), ("hevc", "medium"), ("av1", "low"), ("mpeg4", "high")])
def test_every_codec_renders(film, codec, quality):  # noqa: F811
    import av

    if codec not in render.available_codecs():
        pytest.skip(f"{codec} is not available in this installation")
    proj, con, _ = film
    proj.settings.update(codec=codec, quality=quality, resolution="480p", aspect="9:16", start_card=True, start_card_seconds=1.0)
    edit.build(con, proj.root, proj.settings)
    result = render.render(con, proj, proj.root / "output" / f"{codec}.mp4", max_seconds=4)
    assert result["size"] == [480, 854] and result["codec"] == codec
    with av.open(result["path"]) as c:
        v = c.streams.video[0]
        assert (v.codec_context.width, v.codec_context.height) == (480, 854)
        assert c.duration / 1e6 == pytest.approx(4.0, abs=0.3) and c.streams.audio


def test_title_cards_are_optional_with_default_messages(film):  # noqa: F811
    proj, con, _ = film
    proj.settings.update(end_card=False, end_text="", start_card=False)
    edit.build(con, proj.root, proj.settings)
    out = proj.root / "output"
    shots, bare = render.timeline(con, proj, out)
    assert all(s.kind != "card" for s in shots)  # off by default: no cards at all
    assert edit.cards_seconds(proj.settings) == 0

    proj.settings.update(start_card=True, end_card=True, start_card_seconds=2.0, end_card_seconds=3.0)
    assert render.card_text(proj, "start") == "Welcome to Test Film" and render.card_text(proj, "end") == "Thanks for watching Test Film"
    shots, total = render.timeline(con, proj, out)
    assert (shots[0].kind, shots[-1].kind) == ("card", "card") and total == bare + 5 * 30
    assert shots[0].frames == 60 and shots[-1].frames == 90
    proj.settings.update(end_text="Merry Christmas!\nfrom all of us")
    assert render.card_text(proj, "end") == "Merry Christmas!\nfrom all of us"
    for which in ("start", "end"):  # the cards are drawn at the size asked for, in either shape
        for size in ((640, 360), (360, 640)):
            from PIL import Image

            with Image.open(render.card_image(con, proj, out, which, size)) as im:
                assert im.size == size and im.getbbox() is not None  # something was drawn


def test_lock_opening_and_closing_shots(client):
    items = client.post("/api/edit/build", json={}).json()["items"]
    first, last = items[0], items[-1]
    assert not any(i["manual"] for i in items)
    middle = items[len(items) // 2]

    # Make a shot from the middle the opening shot: it moves to the front and is locked.
    moved = client.post("/api/edit/lock", json={"id": middle["id"], "anchor": "start"}).json()["items"]
    assert moved[0]["id"] == middle["id"] and moved[0]["manual"] and moved[0]["anchor"] == "start"
    # Close the film with what was the first shot.
    moved = client.post("/api/edit/lock", json={"id": first["id"], "anchor": "end"}).json()["items"]
    assert moved[-1]["id"] == first["id"] and moved[0]["id"] == middle["id"]
    # Only one shot can open the film: choosing another releases the first choice.
    moved = client.post("/api/edit/lock", json={"id": last["id"], "anchor": "start"}).json()["items"]
    assert moved[0]["id"] == last["id"] and [i["anchor"] for i in moved].count("start") == 1

    # Rebuilding keeps the locked shots where you put them.
    rebuilt = client.post("/api/edit/build", json={}).json()["items"]
    assert (rebuilt[0]["media_id"], rebuilt[0]["anchor"]) == (last["media_id"], "start")
    assert (rebuilt[-1]["media_id"], rebuilt[-1]["anchor"]) == (first["media_id"], "end")
    # Unlocking lets the planner decide again, and gives up the place.
    freed = client.post("/api/edit/lock", json={"id": rebuilt[0]["id"], "locked": False}).json()["items"]
    assert not next(i for i in freed if i["id"] == rebuilt[0]["id"])["anchor"]
    plain = client.post("/api/edit/lock", json={"id": freed[3]["id"], "locked": True}).json()["items"]
    assert next(i for i in plain if i["id"] == freed[3]["id"])["manual"] is True
    assert client.post("/api/edit/lock", json={"id": 99999, "locked": True}).status_code == 404
    assert client.post("/api/edit/lock", json={"id": plain[0]["id"], "anchor": "middle"}).status_code == 400


def test_add_from_the_library_goes_straight_into_the_film(client):
    items = client.post("/api/edit/build", json={"target_minutes": 0.2}).json()["items"]
    used = {i["media_id"] for i in items}
    library = client.get("/api/library").json()["items"]
    spare = next(i for i in library if i["id"] not in used)
    out = client.post("/api/edit/add", json={"media_id": spare["id"]}).json()
    added = next(i for i in out["items"] if i["id"] == out["added"])
    assert added["media_id"] == spare["id"] and added["manual"] is True and added["src_out"] > added["src_in"]
    assert [i["when"] for i in out["items"]] == sorted(i["when"] for i in out["items"])  # it lands at its place in time
    assert {i["id"]: i["c"] for i in client.get("/api/library").json()["items"]}[spare["id"]] == "pin"
    assert client.post("/api/edit/add", json={"media_id": 99999}).status_code == 404


def test_project_file_round_trip(film, tmp_path):  # noqa: F811
    proj, con, _ = film
    edit.build(con, proj.root, proj.settings)
    (proj.root / "output").mkdir(exist_ok=True)
    (proj.root / "output" / "film.mp4").write_bytes(b"a rendered film")
    n_media = con.execute("SELECT COUNT(*) FROM media").fetchone()[0]
    n_items = con.execute("SELECT COUNT(*) FROM edit_items").fetchone()[0]
    # A preview frame from before they were kept as WebP is converted when the project is saved.
    import cv2
    import numpy as np

    old_id, old_path = con.execute("SELECT id, path FROM thumbs LIMIT 1").fetchone()
    old = (proj.root / old_path).with_suffix(".jpg")
    old.write_bytes(cv2.imencode(".jpg", np.full((36, 64, 3), 120, np.uint8))[1].tobytes())
    (proj.root / old_path).unlink()
    con.execute("UPDATE thumbs SET path = ? WHERE id = ?", (old.relative_to(proj.root).as_posix(), old_id))
    con.commit()
    con.close()

    saved = archive.save(proj, tmp_path / "My Film")
    assert not old.exists() and (proj.root / old_path).read_bytes()[8:12] == b"WEBP"
    assert saved.name == "My Film.avdp" and archive.describe(saved)["name"] == "Test Film"
    with zipfile.ZipFile(saved) as z:
        names = z.namelist()
    assert "project.json" in names and "library.db" in names and any(n.startswith("cache/thumbs/") for n in names)
    assert not any(n.startswith("cache/thumbs/") and n.endswith(".jpg") for n in names)
    assert not any(n.endswith(".mp4") for n in names)  # renders are left out: they can be made again

    elsewhere = tmp_path / "another computer"
    opened = archive.load(saved, elsewhere)
    assert opened.name == "Test Film" and opened.root == elsewhere / "projects" / "my-film"
    con2 = db.connect(opened.db_path)
    assert con2.execute("SELECT COUNT(*) FROM media").fetchone()[0] == n_media
    assert con2.execute("SELECT COUNT(*) FROM edit_items").fetchone()[0] == n_items
    thumb = con2.execute("SELECT path FROM thumbs LIMIT 1").fetchone()[0]
    con2.close()
    assert (opened.root / thumb).is_file()
    with pytest.raises(FileExistsError):
        archive.load(saved, elsewhere)  # never silently overwrite an unpacked project
    assert archive.load(saved, elsewhere, replace=True).name == "Test Film"

    # A zip that tries to write outside the project is refused; so is a zip that is not a project.
    evil = tmp_path / "evil.avdp"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("project.json", '{"name": "x"}')
        z.writestr("../../escaped.txt", "nope")
    with pytest.raises(ValueError, match="outside the project"):
        archive.load(evil, tmp_path / "third")
    assert not (tmp_path / "escaped.txt").exists()
    plain = tmp_path / "plain.avdp"
    with zipfile.ZipFile(plain, "w") as z:
        z.writestr("readme.txt", "hello")
    with pytest.raises(ValueError, match="not an AI Video Director project"):
        archive.load(plain, tmp_path / "fourth")


def test_project_file_through_the_app(client, tmp_path):
    saved = client.post("/api/project/save", json={"path": str(tmp_path / "saved")}).json()
    assert saved["path"].endswith("saved.avdp") and saved["megabytes"] > 0
    assert client.post("/api/project/open", json={"path": str(tmp_path / "missing.avdp")}).status_code == 400
    opened = client.post("/api/project/open", json={"path": saved["path"]}).json()
    assert opened["project"]["name"] == "Test Film" and opened["project"]["slug"] == "saved"
    assert len(client.get("/api/library").json()["items"]) == 12
    state = client.get("/api/state").json()["project"]
    assert state["unsaved"] is False and state["file"] == saved["path"]
    assert client.post("/api/project/open", json={"path": saved["path"]}).status_code == 200  # nothing unsaved: just reopen

    # Any change leaves the project unsaved, and opening a file over unsaved work needs a clear yes.
    client.post("/api/settings", json={"mood": "Funny"})
    assert client.get("/api/state").json()["project"]["unsaved"] is True
    assert client.post("/api/project/open", json={"path": saved["path"]}).status_code == 409
    assert client.get("/api/state").json()["project"]["settings"]["mood"] == "Funny"  # still there
    # Save goes back to the same file without asking where; then nothing is unsaved.
    again = client.post("/api/project/save", json={}).json()
    assert again["path"] == saved["path"] and client.get("/api/state").json()["project"]["unsaved"] is False
    client.post("/api/settings", json={"mood": "Calm"})
    discarded = client.post("/api/project/open", json={"path": saved["path"], "replace": True}).json()
    assert discarded["project"]["settings"]["mood"] == "Funny" and discarded["project"]["unsaved"] is False


def test_dropped_music_is_kept_with_the_project(client, tmp_path):
    import zipfile

    from conftest import make_tone

    tone = make_tone(tmp_path / "Our Song.wav", 1.0).read_bytes()
    r = client.post("/api/music/upload", params={"name": "Our Song.wav"}, content=tone, headers={"content-type": "application/octet-stream"})
    assert r.status_code == 200 and any(m.endswith("Our Song.wav") for m in r.json()["project"]["music"])
    assert client.post("/api/music/upload", params={"name": "notes.txt"}, content=b"x", headers={"content-type": "application/octet-stream"}).status_code == 400
    assert client.post("/api/music/upload", params={"name": "../../evil.wav"}, content=tone, headers={"content-type": "application/octet-stream"}).status_code == 200
    assert not (tmp_path / "evil.wav").exists()  # the name is used, never a path
    saved = client.post("/api/project/save", json={"path": str(tmp_path / "with music")}).json()
    with zipfile.ZipFile(saved["path"]) as z:
        assert "music/Our Song.wav" in z.namelist()


def test_dropped_folder_is_found_next_to_the_others(client, tmp_path):
    sibling = tmp_path / "more footage"
    sibling.mkdir()
    (sibling / "clip1.mp4").write_bytes(b"x")
    found = client.post("/api/sources/find", json={"name": "more footage", "children": ["clip1.mp4"]}).json()
    assert str(sibling.resolve()) in found["project"]["sources"]
    assert client.post("/api/sources/find", json={"name": "no such folder anywhere 12345", "children": []}).status_code == 404
    assert client.post("/api/sources/find", json={"name": "a/b", "children": []}).status_code == 400


def test_new_settings_are_kept_within_limits(client):
    saved = client.post("/api/settings", json={"frame_rate": 25, "photo_share": 0.9, "music_db": -60, "crossfades": "often", "event_fades": False}).json()
    assert (saved["frame_rate"], saved["photo_share"], saved["music_db"], saved["crossfades"], saved["event_fades"]) == (25, 0.6, -40.0, "often", False)
    assert client.post("/api/settings", json={"frame_rate": 29}).status_code == 400
    assert client.post("/api/settings", json={"crossfades": "always"}).status_code == 400
    assert client.post("/api/settings", json={"broll_gain_db": -9}).json()["broll_gain_db"] == -9.0  # a video's own sound under the music
    assert client.post("/api/settings", json={"broll_gain_db": 12}).json()["broll_gain_db"] == 0.0


def test_fades_around_events_and_cross_fades_within(film):  # noqa: F811
    proj, con, _ = film
    proj.settings.update(end_card=False, target_minutes=0.6, event_fades=False, crossfades="never")
    edit.build(con, proj.root, proj.settings)
    out = proj.root / "output"
    plain, length = render.timeline(con, proj, out)
    assert all(s.fade_in == s.fade_out == s.xfade == 0 for s in plain)
    assert length == sum(s.frames for s in plain)

    proj.settings.update(event_fades=True, crossfades="often")
    shots, total = render.timeline(con, proj, out)
    crossed = [s for s in shots if s.xfade]
    assert crossed and all(s.role != "talk" for s in crossed)  # speech is never cross-faded
    assert total == length - sum(s.xfade for s in shots)  # overlapping shots shorten the film
    # A fade down is always answered by a fade up, and only where the event changes.
    for a, b in zip(shots, shots[1:]):
        assert bool(a.fade_out) == bool(b.fade_in)
        if a.fade_out:
            assert a.event_id != b.event_id and not b.xfade
        if b.xfade:
            assert a.event_id == b.event_id

    # Chapters: two neighbouring days that each get a sequence run together; a later event fades in and out.
    def shot(event, day, n):
        return [render.Shot("video", "broll", "x.mp4", 0.0, 90, 0, media_id=10 * event + k, event_id=event, when=f"2026-07-{day:02d}T10:00:00") for k in range(n)]

    made = shot(1, 1, 3) + shot(2, 2, 3) + shot(3, 20, 3) + shot(4, 21, 1)
    render.plan_transitions(made, {"event_fades": True, "crossfades": "never"}, 30)
    assert [bool(s.fade_out) for s in made] == [False] * 5 + [True, False, False, True, False]
    assert [bool(s.fade_in) for s in made] == [False] * 6 + [True, False, False, True]
    # An editing timeline gets plain cuts, end to end.
    cuts, cut_length = render.timeline(con, proj, out, transitions=False)
    assert cut_length == length and [s.start for s in cuts] == [s.start for s in plain]

    import av

    result = render.render(con, proj, out / "fades.mp4", size=(320, 180))
    with av.open(result["path"]) as c:
        assert c.streams.video[0].frames == total  # every frame accounted for, cross-fades included


def test_sliding_a_shot_along_the_timeline(client):
    items = client.post("/api/edit/build", json={}).json()["items"]
    ids = [i["id"] for i in items]
    mover = ids[4]
    # Slide the fifth shot to second place.
    moved = client.post("/api/edit/move", json={"id": mover, "to": 1}).json()["items"]
    order = [i["id"] for i in moved]
    assert order.index(mover) == 1 and next(i for i in moved if i["id"] == mover)["manual"] is True
    assert [i for i in order if i != mover] == [i for i in ids if i != mover]  # nothing else changed places
    # To the very end, then to the very start.
    assert [i["id"] for i in client.post("/api/edit/move", json={"id": mover, "to": 999}).json()["items"]][-1] == mover
    assert [i["id"] for i in client.post("/api/edit/move", json={"id": mover, "to": 0}).json()["items"]][0] == mover
    # Rebuilding keeps it where it was put.
    media = next(i["media_id"] for i in moved if i["id"] == mover)
    rebuilt = client.post("/api/edit/build", json={}).json()["items"]
    assert rebuilt[0]["media_id"] == media and rebuilt[0]["manual"] is True
    assert client.post("/api/edit/move", json={"id": 99999, "to": 0}).status_code == 404


def test_the_app_reopens_the_project_used_last(client, tmp_path):
    from avd.project import find_project

    client.get("/api/library")  # using a project notes it as the one in use
    client.post("/api/projects", json={"name": "Second Film"})
    client.get("/api/state")
    with pytest.raises(FileNotFoundError):
        find_project(None, tmp_path / "nowhere")
    assert find_project(None, tmp_path).name == "Second Film"  # two projects: the one in use
    client.post("/api/open", json={"slug": "film"})
    client.get("/api/library")
    assert find_project(None, tmp_path).name == "Test Film"


def test_title_card_font_is_one_installed_here_and_previewed(client):
    fonts = client.get("/api/fonts").json()["fonts"]
    assert all({"path", "family", "style", "label"} <= f.keys() for f in fonts)
    png = client.get("/api/card-preview", params={"which": "end", "text": "Thanks\nfor watching"})
    assert png.status_code == 200 and png.headers["content-type"] == "image/png" and png.content[:4] == b"\x89PNG"
    assert client.post("/api/settings", json={"card_font": "C:/not/a/font.ttf"}).status_code == 400
    assert client.get("/api/card-preview", params={"font": "C:/not/a/font.ttf"}).status_code == 400
    assert client.get("/api/card-preview", params={"which": "middle"}).status_code == 400
    if fonts:  # a computer with no fonts at all still gets the default
        assert client.post("/api/settings", json={"card_font": fonts[0]["path"]}).json()["card_font"] == fonts[0]["path"]
        assert client.get("/api/card-preview", params={"font": fonts[-1]["path"]}).status_code == 200
    assert client.post("/api/settings", json={"card_font": ""}).json()["card_font"] is None


def test_the_old_closing_card_font_carries_over(tmp_path: Path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.json").write_text('{"name": "P", "settings": {"end_font": "segoesc.ttf"}}', encoding="utf-8")
    proj = Project(root=root, name="P", sources=[])
    assert Project.load(proj.root).settings["card_font"] == "segoesc.ttf"
