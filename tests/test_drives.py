"""A drive that is locked or unplugged is not the same as files that were deleted."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import make_photo, make_tone, make_video
from avd import db, drives, pipeline
from avd.ingest import ingest
from avd.project import Project
from avd.server import create_app


def test_problem_says_why():
    assert drives.problem(__file__) is None
    gone = Path(__file__).with_name("no-such-file.mp4")
    assert "no longer in" in drives.problem(gone)
    assert drives.drive_problem(gone) is None


def test_locked_drive_message(monkeypatch):
    def locked(self):
        raise OSError(22, "This drive is locked by BitLocker Drive Encryption. You must unlock this drive from Control Panel")
    monkeypatch.setattr(Path, "exists", locked)
    why = drives.problem("H:/Photos/clip.mp4")
    assert "locked by BitLocker" in why and "Unlock it" in why
    assert drives.exists("H:/") is False
    assert "locked by BitLocker" in drives.summarise(["H:/a.mp4", "H:/b.mp4"])


@pytest.fixture
def library(tmp_path: Path):
    src = tmp_path / "source"
    src.mkdir()
    make_video(src / "20260704_101500.mp4", [(1, 90, 3.0)])
    make_photo(src / "DSC_0001.jpg", 3, size=(1500, 2000), exif_date="2026:07:04 10:20:00")
    proj = Project(root=tmp_path / "projects" / "test", name="Test", sources=[str(src)])
    proj.settings["workers"] = 1
    proj.save()
    con = db.connect(proj.db_path)
    ingest(con, proj.sources)
    return proj, con, src


def test_unreachable_source_keeps_its_files(library, monkeypatch):
    proj, con, src = library
    monkeypatch.setattr(drives, "drive_problem", lambda p: "The drive X: is locked by BitLocker." if str(p).startswith(str(src)) else None)
    result = ingest(con, proj.sources)
    assert result["missing"] == 0 and result["unreachable"] == ["The drive X: is locked by BitLocker."]
    assert con.execute("SELECT COUNT(*) FROM media WHERE missing = 0").fetchone()[0] == 2
    # Analysis waits for the drive rather than recording failures.
    assert db.pending(con, "visual", readable=True) == []
    assert pipeline.run_visual(proj, con, faces=False)["processed"] == 0
    assert con.execute("SELECT COUNT(*) FROM failed").fetchone()[0] == 0


def test_server_explains_a_file_it_cannot_read(library, tmp_path):
    proj, con, src = library
    video_id = con.execute("SELECT id FROM media WHERE kind = 'video'").fetchone()[0]
    con.close()
    (src / "20260704_101500.mp4").rename(tmp_path / "moved.mp4")
    client = TestClient(create_app(tmp_path, proj))
    r = client.get(f"/file/{video_id}")
    assert r.status_code == 404 and "no longer in" in r.json()["detail"]


def test_music_is_served_by_position(library, tmp_path):
    proj, con, src = library
    con.close()
    proj.music = [str(make_tone(tmp_path / "song.wav", 1.0))]
    proj.save()
    client = TestClient(create_app(tmp_path, proj))
    r = client.get("/music/0")
    assert r.status_code == 200 and r.headers["content-type"].startswith("audio/")
    assert client.get("/music/1").status_code == 404
    assert client.get("/music/-1").status_code == 404
