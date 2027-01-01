"""Separate sound recordings: found by ear, used only where they are clearly better, and in step."""
import wave
from xml.etree import ElementTree as ET

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from avd import audio, db, edit, fcpxml, pipeline, recorder, render
from avd.ingest import ingest
from avd.project import Project
from avd.server import create_app

from conftest import make_tone, make_video, texture

SR = audio.SR


def chatter(seconds: float, seed: int) -> np.ndarray:
    """Something like talk: bursts of changing pitch and hiss, with pauses between."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(seconds * SR), np.float32)
    at = 0
    while at < len(out):
        n = int(rng.uniform(0.08, 0.3) * SR)
        t = np.arange(n) / SR
        f = rng.uniform(300, 900)
        tone = sum(np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6)) / k for k in range(1, 8))
        burst = (0.08 * tone + 0.05 * rng.normal(size=n)) * np.hanning(n) * rng.uniform(0.5, 1.5)
        out[at:at + n] = burst[: len(out) - at]
        at += n + int(rng.choice([0.03, 0.08, 0.35]) * SR)
    return out


def noise(n: int, loud: float, seed: int = 99) -> np.ndarray:
    return (loud * np.random.default_rng(seed).normal(size=n)).astype(np.float32)


def clip(path, sound: np.ndarray, seed: int = 1):
    """A video with this sound."""
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=30)
        v.width, v.height, v.pix_fmt = 320, 240, "yuv420p"
        a = c.add_stream("pcm_s16le", rate=SR)
        a.layout = "stereo"
        base = texture(seed, (240, 400))
        for i in range(int(len(sound) / SR * 30)):
            x = min(i // 4, 80)
            for p in v.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(base[:, x:x + 320]), format="rgb24")):
                c.mux(p)
        for p in v.encode():
            c.mux(p)
        whole = np.repeat((np.clip(sound, -1, 1) * 32767).astype(np.int16), 2).reshape(1, -1)
        for s in range(0, whole.shape[1] // 2, 4800):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(whole[:, 2 * s:2 * (s + 4800)]), format="s16", layout="stereo")
            f.sample_rate, f.pts = SR, s
            for p in a.encode(f):
                c.mux(p)
    return path


def wav(path, mono: np.ndarray):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(mono, -1, 1) * 32767).astype("<i2").tobytes())
    return path


START = 7.37  # where the clip begins in the recording


@pytest.fixture
def tour(tmp_path):
    """Two noisy clips. A recorder ran all through the first: clear at first, then in a pocket.
    Nothing was recorded of the second. There is also a song, and another day's recording."""
    src = tmp_path / "source"
    src.mkdir()
    said = chatter(40, 1)
    clip(src / "20260701_101500.mkv", said[int(START * SR):int((START + 24) * SR)] + noise(24 * SR, 0.03))
    clip(src / "20260702_101500.mkv", chatter(12, 2) + noise(12 * SR, 0.01), seed=2)
    hiss = np.where(np.arange(len(said)) < int((START + 12) * SR), 0.0005, 0.12).astype(np.float32)
    wav(src / "recorder.wav", said + hiss * noise(len(said), 1.0, 5))
    wav(src / "another day.wav", chatter(30, 3))
    song = make_tone(src / "song.wav", 9.0)
    proj = Project(root=tmp_path / "projects" / "tour", name="Tour", sources=[str(src)], music=[str(song)])
    proj.settings.update(workers=1)
    proj.save()
    con = db.connect(proj.db_path)
    ingest(con, proj.sources)
    done = pipeline.run_recordings(proj, con)
    first, second = (r[0] for r in con.execute("SELECT id FROM media ORDER BY captured_at"))
    for pos, (mid, a, b) in enumerate([(first, 2.0, 9.0), (first, 14.0, 22.0), (second, 2.0, 9.0)]):
        con.execute("INSERT INTO edit_items (pos, media_id, role, src_in, src_out, score) VALUES (?, ?, 'talk', ?, ?, 1)", (pos, mid, a, b))
    con.commit()
    return proj, con, done


def test_recordings_are_found_by_ear(tour):
    proj, con, done = tour
    assert done["recordings"] == 2 and done["matched"] == 1 and done["failed"] == 0  # the song is music, not a recording
    found = con.execute("SELECT * FROM recorded").fetchall()
    assert len(found) == 1 and found[0]["path"].endswith("recorder.wav")
    assert found[0]["start"] == pytest.approx(START, abs=0.005)
    assert pipeline.run_recordings(proj, con)["processed"] == 0  # nothing has changed, so nothing is heard again


def test_each_shot_gets_whichever_is_clearer(tour):
    proj, con, _ = tour
    clear, muffled, alone = edit.load(con)
    use = recorder.choose(con, [clear, muffled, alone], proj.settings)
    assert use[clear["id"]]["used"] and use[clear["id"]]["gain"] > recorder.CLEARER
    assert use[clear["id"]]["at"] == pytest.approx(START + 2.0, abs=0.005)
    assert not use[muffled["id"]]["used"] and use[muffled["id"]]["gain"] < 0  # there the camera heard better
    assert alone["id"] not in use
    assert not recorder.choose(con, [clear], {**proj.settings, "better_sound": False})[clear["id"]]["used"]
    con.execute("UPDATE edit_items SET mic = CASE id WHEN ? THEN 'camera' ELSE 'recorder' END", (clear["id"],))
    use = recorder.choose(con, edit.load(con), proj.settings)  # your choice comes first
    assert not use[clear["id"]]["used"] and use[muffled["id"]]["used"]


def test_the_film_uses_it_in_step(tour):
    proj, con, _ = tour
    proj.music = []
    shots, total = render.timeline(con, proj, proj.root / "output", (320, 180))
    assert [bool(s.recording) for s in shots] == [True, False, False]
    shots[0].rec_in += 0.1  # the scan's timing need not be perfect: it is checked again
    mixed, _ = render.mix(shots, total, proj)
    assert shots[0].rec_in == pytest.approx(START + 2.0, abs=0.002)
    part = mixed[SR:6 * SR].mean(axis=1)
    clean = chatter(40, 1)[int((START + 3.0) * SR):][: len(part)]
    assert np.corrcoef(part, clean)[0, 1] > 0.9  # the noise of the camera is not there


def test_a_recording_that_does_not_line_up_is_not_used(tour):
    proj, con, _ = tour
    shots, _ = render.timeline(con, proj, proj.root / "output", (320, 180))
    shots[0].rec_in += 5
    said = []
    recorder.settle(shots, 30, said.append)
    assert shots[0].recording is None and "recorder.wav" in said[0]


def test_it_is_laid_under_its_shot_in_the_export(tour):
    proj, con, _ = tour
    root = ET.parse(fcpxml.export(con, proj, proj.root / "output")["fcpxml"]).getroot()
    asset = next(a for a in root.iter("asset") if a.get("name") == "recorder.wav")
    assert asset.get("audioChannels") == "1" and asset.get("hasVideo") is None
    clips = root.find(".//spine").findall("asset-clip")
    under = [c.find(f"asset-clip[@ref='{asset.get('id')}']") for c in clips]
    assert under[0] is not None and under[1] is None and under[2] is None
    num, den = under[0].get("start").rstrip("s").split("/")
    assert int(num) / int(den) == pytest.approx(START + 2.0, abs=0.005)
    assert clips[0].find("adjust-volume").get("amount") == "-96dB" and clips[1].find("adjust-volume") is None


def test_the_app_plays_it_and_lets_you_choose(tour, tmp_path):
    proj, con, _ = tour
    con.close()
    client = TestClient(create_app(tmp_path, proj))
    items = client.get("/api/edit").json()["items"]
    assert items[0]["recording"]["used"] and not items[1]["recording"]["used"] and items[2]["recording"] is None
    got = client.get(f"/api/shot-sound/{items[0]['id']}", headers={"Range": "bytes=0-99"})
    assert got.status_code == 206  # so that the player can jump about in it
    assert int(got.headers["content-range"].split("/")[1]) == 44 + 7 * SR * 4
    assert client.get(f"/api/shot-sound/{items[1]['id']}").status_code == 404
    after = client.post("/api/edit/mic", json={"id": items[0]["id"], "mic": "camera"}).json()["items"][0]
    assert after["mic"] == "camera" and after["manual"] and not after["recording"]["used"]
    copy = client.post("/api/edit/duplicate", json={"id": items[0]["id"]}).json()
    assert next(i for i in copy["items"] if i["id"] == copy["added"])["mic"] == "camera"
    assert client.post("/api/edit/mic", json={"id": items[2]["id"], "mic": "recorder"}).status_code == 400


def test_a_library_from_before_is_brought_up_to_date(tmp_path):
    import sqlite3

    con = db.connect(tmp_path / "library.db")
    con.executescript("DROP TABLE recorded; DROP TABLE recordings; ALTER TABLE media DROP COLUMN log; ALTER TABLE media DROP COLUMN look; ALTER TABLE edit_items DROP COLUMN mic")
    con.close()
    con = db.connect(tmp_path / "library.db")
    assert edit.load(con) == [] and recorder.choose(con, [], {}) == {}
    assert isinstance(con, sqlite3.Connection)


def test_a_clip_without_speech_or_match_is_left_alone(tmp_path):
    src = tmp_path / "s"
    src.mkdir()
    make_video(src / "20260701_101500.mp4", [(1, 120, 6.0)], tone=440)
    wav(src / "talk.wav", chatter(20, 8))
    con = db.connect(tmp_path / "library.db")
    ingest(con, [str(src)])
    assert recorder.run(con, [str(src)], [], workers=1)["matched"] == 0
