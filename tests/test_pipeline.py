import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from conftest import make_photo, make_video
from avd import db, events, people, pipeline, report
from avd.ingest import ingest
from avd.project import Project, find_project


def _library(media_dir: Path):
    make_video(media_dir / "20260704_101500.mp4", [(1, 90, 2.0), (2, 170, 2.0)])
    shutil.copy(media_dir / "20260704_101500.mp4", media_dir / "copy of clip.mp4")  # exact duplicate
    make_photo(media_dir / "DSC_0001.jpg", 3, size=(900, 1200), exif_date="2026:07:04 10:20:00")
    with Image.open(media_dir / "DSC_0001.jpg") as im:  # the same picture, shrunk like a WhatsApp forward
        im.resize((800, 600)).save(media_dir / "IMG-20260704-WA0001.jpg", quality=70)
    make_photo(media_dir / "DSC_0002.jpg", 4, exif_date="2026:08:24 18:00:00")
    (media_dir / "notes.txt").write_text("not media")
    (media_dir / "broken.mp4").write_bytes(b"this is not a video")
    make_photo(media_dir / "sticker.jpg", 5, size=(256, 256))


def test_ingest_dates_and_duplicates(media_dir, tmp_path):
    _library(media_dir)
    con = db.connect(tmp_path / "library.db")
    result = ingest(con, [str(media_dir)])
    assert result["found"] == 7 and result["new_or_changed"] == 7
    assert result["duplicates"] == 2

    rows = {Path(r["path"]).name: r for r in con.execute("SELECT * FROM media")}
    assert rows["20260704_101500.mp4"]["duration"] == 4.0
    assert rows["DSC_0001.jpg"]["captured_at"] == "2026-07-04T10:20:00"
    assert rows["DSC_0001.jpg"]["date_source"] == "exif"
    assert rows["DSC_0001.jpg"]["camera"] == "TestCam"
    assert rows["broken.mp4"]["error"]
    assert rows["sticker.jpg"]["error"].startswith("skipped: too small")
    # The WhatsApp copy is the duplicate; the original is kept.
    assert rows["IMG-20260704-WA0001.jpg"]["duplicate_of"] == rows["DSC_0001.jpg"]["id"]
    assert rows["IMG-20260704-WA0001.jpg"]["origin"] == "whatsapp"
    assert rows["DSC_0001.jpg"]["duplicate_of"] is None
    clips = [rows["20260704_101500.mp4"], rows["copy of clip.mp4"]]
    assert sum(c["duplicate_of"] is not None for c in clips) == 1

    # Re-running does no work; deleting a file marks it missing.
    assert ingest(con, [str(media_dir)])["new_or_changed"] == 0
    (media_dir / "DSC_0002.jpg").unlink()
    assert ingest(con, [str(media_dir)])["missing"] == 1


def test_full_run(media_dir, tmp_path):
    _library(media_dir)
    proj = Project(root=tmp_path / "proj", name="Test <Video>", sources=[str(media_dir)])
    proj.settings["workers"] = 1
    proj.save()
    assert find_project(proj.root).name == "Test <Video>"
    con = db.connect(proj.db_path)
    ingest(con, proj.sources)

    result = pipeline.run_visual(proj, con, faces=False)
    assert result == {"processed": 3, "failed": 0}  # one clip, two distinct photos
    assert pipeline.run_visual(proj, con, faces=False)["processed"] == 0  # resumable: nothing left

    clip = con.execute("SELECT v.*, m.id AS mid FROM visual v JOIN media m ON m.id = v.media_id WHERE m.kind = 'video'").fetchone()
    cuts = json.loads(clip["cuts"])
    assert len(cuts) == 1 and abs(cuts[0] - 2.0) < 0.3  # the scene change at two seconds
    assert clip["motion"] > 0  # the synthetic pan registers as camera movement
    signals = np.load(proj.root / clip["signals"])
    assert len(signals["t"]) >= 20 and signals["sharpness"].min() > 0
    thumbs = con.execute("SELECT path FROM thumbs WHERE media_id = ?", (clip["mid"],)).fetchall()
    assert len(thumbs) == 2 and all((proj.root / t["path"]).exists() for t in thumbs)

    assert pipeline.run_events(proj, con) == 2  # 4 July and 24 August
    assert pipeline.run_speech(proj, con)["processed"] == 0  # the synthetic clip has no audio track

    path = report.build(con, proj.root, proj.name)
    html = path.read_text(encoding="utf-8")
    assert "Test &lt;Video&gt;" in html and "cache/thumbs/" in html
    s = pipeline.summary(con)
    assert (s["videos"], s["photos"], s["duplicates"], s["unreadable"], s["skipped"], s["events"]) == (1, 2, 2, 1, 1, 2)


def test_events_gap(tmp_path):
    con = db.connect(tmp_path / "library.db")
    times = ["2026-07-04T10:00:00", "2026-07-04T12:30:00", "2026-07-04T23:00:00", "2026-07-06T09:00:00"]
    for i, t in enumerate(times):
        con.execute("INSERT INTO media (path, kind, size, mtime, captured_at) VALUES (?, 'photo', 1, 0, ?)", (f"p{i}.jpg", t))
    assert events.build(con, gap_hours=6) == 3
    assert [r[0] for r in con.execute("SELECT event_id FROM media ORDER BY id")] == [1, 1, 2, 3]


def test_face_clustering_and_names(tmp_path):
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 128))
    emb = np.concatenate([c + 0.35 * rng.normal(size=(20, 128)) for c in centres] + [rng.normal(size=(2, 128))])
    labels = people.cluster(emb, np.ones(len(emb)), match=0.42)
    assert [len(set(labels[i * 20:(i + 1) * 20])) for i in range(3)] == [1, 1, 1]
    assert len({labels[0], labels[20], labels[40]}) == 3
    assert list(labels[60:]) == [-1, -1]  # two strangers stay unassigned

    con = db.connect(tmp_path / "library.db")
    for i, e in enumerate(emb):
        con.execute("INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, embedding) VALUES (?, 0, 0, 0, .1, .1, .9, 80, ?)",
                    (i, e.astype(np.float32).tobytes()))
    assert people.rebuild(con, tmp_path, 0.42) == 3
    con.execute("UPDATE people SET name = 'Robin' WHERE id = 2")
    before = {r[0] for r in con.execute("SELECT id FROM faces WHERE person_id = 2")}
    assert people.rebuild(con, tmp_path, 0.42) == 3  # names survive a re-run
    named = con.execute("SELECT id FROM people WHERE name = 'Robin'").fetchone()[0]
    assert {r[0] for r in con.execute("SELECT id FROM faces WHERE person_id = ?", (named,))} == before
