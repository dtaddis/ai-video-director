"""Flat Log footage: recognised, and given normal colour in the film and the app."""
import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from avd import colour, db, render
from avd.ingest import ingest
from avd.project import Project
from avd.server import create_app


def drone(path, low: int, high: int, fmt: str = "yuv420p10le", named: bool = False, black_at: int | None = None):
    """A ramp from dark to light, in ten bits; `named` says what colour standard it is in. Real
    blacks come into view at frame `black_at`."""
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx265" if "10" in fmt else "libx264", rate=30)
        s.width, s.height, s.pix_fmt = 320, 240, fmt
        s.options = {"x265-params": "log-level=error:keyint=10"} if "10" in fmt else {}
        if named:
            s.codec_context.color_primaries, s.codec_context.color_trc, s.codec_context.colorspace = 1, 1, 1
        ramp = np.linspace(low, high, 320).astype(np.uint16)
        luma = np.repeat(ramp[None], 240, axis=0)
        planes = np.concatenate([luma.reshape(-1), np.full(320 * 120, 512, np.uint16)]).reshape(360, 320)
        for i in range(60):
            if i == black_at:
                planes = planes.copy()
                planes[:240, :20] = 64
            f = av.VideoFrame.from_ndarray(planes, format="yuv420p10le")
            for p in s.encode(f.reformat(format=fmt)):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


@pytest.fixture
def library(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    drone(src / "DJI_0001.MP4", 150, 850)  # Log
    drone(src / "DJI_0002.MP4", 64, 940)  # ten bits, but with true blacks
    drone(src / "DJI_0003.MP4", 150, 850, named=True)  # says it is ordinary colour
    drone(src / "DJI_0004.MP4", 150, 850, fmt="yuv420p")
    drone(src / "C0005.MP4", 150, 850)  # not a drone: nothing to go on
    drone(src / "DJI_0006.MP4", 150, 850, black_at=25)  # looks flat until something black comes into view
    proj = Project(root=tmp_path / "projects" / "p", name="P", sources=[str(src)])
    proj.save()
    con = db.connect(proj.db_path)
    ingest(con, proj.sources)
    return proj, con


def by_name(con):
    return {r["path"][-8:-4]: r for r in con.execute("SELECT * FROM media")}


def test_only_flat_drone_footage_is_recognised(library):
    proj, con = library
    assert {k: r["log"] for k, r in by_name(con).items()} == {"0001": 1, "0002": 0, "0003": 0, "0004": 0, "0005": 0, "0006": 0}
    con.execute("UPDATE media SET log = NULL")  # a library from before this was looked for
    assert colour.note_log(con) == 1 and by_name(con)["0001"]["log"] == 1


def test_the_look_restores_contrast_without_clipping():
    c = np.array(colour.curve())
    assert (np.diff(c) >= 0).all() and c[0] < 0.01 and c[-1] > 0.98
    grey = colour.graded(np.full((1, 3), 0.5))
    assert np.allclose(grey, grey[0, 0])  # greys stay grey
    dull = np.array([[0.55, 0.45, 0.45]])
    vivid = colour.graded(dull)
    assert vivid[0, 0] - vivid[0, 1] > 0.13 > dull[0, 0] - dull[0, 1]


def test_the_film_shows_it_corrected(library):
    proj, con = library
    path = by_name(con)["0001"]["path"]
    flat = next(iter(render.video_frames(path, 0, 1, 30, (320, 240))))
    fixed = next(iter(render.video_frames(path, 0, 1, 30, (320, 240), log=True)))
    assert flat.shape == fixed.shape
    assert flat[120, 4].mean() > 22 and fixed[120, 4].mean() < 12 and np.ptp(fixed) > np.ptp(flat) + 10
    want = 255 * colour.graded(flat[120, :, ::-1] / 255.0)[:, ::-1]
    assert np.abs(fixed[120].astype(float) - want).mean() < 3  # the same look the app's preview is given


def test_you_can_overrule_it(library, tmp_path):
    proj, con = library
    ids = {k: r["id"] for k, r in by_name(con).items()}
    con.close()
    client = TestClient(create_app(tmp_path, proj))
    assert client.get(f"/api/media/{ids['0001']}").json()["log"] is True
    assert client.post("/api/look", json={"id": ids["0001"], "look": "plain"}).json()["log"] is False
    assert client.post("/api/look", json={"id": ids["0005"], "look": "log"}).json()["log"] is True
    client.post("/api/settings", json={"fix_log": False})
    client.post("/api/look", json={"id": ids["0001"], "look": None})
    shown = [client.get(f"/api/media/{ids[k]}").json()["log"] for k in ("0001", "0005")]
    assert shown == [False, True]  # your choice holds whatever the setting
    assert all("lg" in i for i in client.get("/api/library").json()["items"])
    assert client.get("/api/state").json()["project"]["options"]["look"]["saturation"] == colour.SATURATION
