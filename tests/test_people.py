"""Face grouping: look-alikes seen together stay apart, and a split you make is remembered."""
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from avd import db, people
from avd.project import Project
from avd.server import create_app


def lookalikes(seed=0):
    """Two people whose faces the model finds very alike (caps, sunglasses): close centres."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=128)
    return base + 0.45 * rng.normal(size=128), base + 0.45 * rng.normal(size=128), rng


def add(con, media_id, t, x, vec):
    con.execute("INSERT INTO faces (media_id, t, x, y, w, h, score, size_px, embedding) VALUES (?, ?, ?, .3, .15, .25, .9, 90, ?)",
                (media_id, t, x, vec.astype(np.float32).tobytes()))


def groups(con):
    out = {}
    for fid, pid in con.execute("SELECT id, person_id FROM faces"):
        out.setdefault(pid, set()).add(fid)
    return out


def test_two_people_in_one_frame_are_never_one_person(tmp_path):
    a, b, rng = lookalikes()
    con = db.connect(tmp_path / "library.db")
    for m in range(1, 9):  # side by side in eight recordings
        add(con, m, 1.0, 0.1, a + 0.2 * rng.normal(size=128))
        add(con, m, 1.0, 0.6, b + 0.2 * rng.normal(size=128))
    assert people.rebuild(con, tmp_path, 0.42) == 2
    for pid, faces in groups(con).items():
        frames = [tuple(r) for r in con.execute(f"SELECT media_id, t FROM faces WHERE id IN ({','.join(map(str, faces))})")]
        assert len(frames) == len(set(frames)) == 8


def test_a_split_is_remembered_and_names_follow(tmp_path):
    a, b, rng = lookalikes(1)
    con = db.connect(tmp_path / "library.db")
    # Never seen together, so nothing tells them apart: they come out as one person.
    for m in range(1, 9):
        add(con, m, 1.0, 0.3, a + 0.2 * rng.normal(size=128))
        add(con, 100 + m, 1.0, 0.3, b + 0.2 * rng.normal(size=128))
    assert people.rebuild(con, tmp_path, 0.42) == 1
    con.execute("UPDATE people SET name = 'Robin', tier = 'star'")
    a_faces = [r[0] for r in con.execute("SELECT id FROM faces WHERE media_id < 100")]
    b_faces = [r[0] for r in con.execute("SELECT id FROM faces WHERE media_id >= 100")]
    # You look at the faces and tick two that are someone else, leaving two of Robin's in view.
    assert people.split(con, tmp_path, 0.42, "Robin", a_faces[:2], "~1", b_faces[:2]) == 2
    by_person = groups(con)
    assert set(a_faces) in by_person.values() and set(b_faces) in by_person.values()  # the rest followed
    robin = con.execute("SELECT * FROM people WHERE name = 'Robin'").fetchone()
    assert robin["tier"] == "star" and by_person[robin["id"]] == set(a_faces)
    assert con.execute("SELECT name FROM people WHERE id != ?", (robin["id"],)).fetchone()[0] is None
    # Regrouping again (more footage analysed, a different setting) keeps them apart.
    assert people.rebuild(con, tmp_path, 0.42) == 2
    assert people.rebuild(con, tmp_path, 0.3) == 2
    assert groups(con)[con.execute("SELECT id FROM people WHERE name = 'Robin'").fetchone()[0]] == set(a_faces)


def test_split_and_rename_from_the_people_tab(tmp_path: Path):
    a, b, rng = lookalikes(2)
    proj = Project(root=tmp_path / "projects" / "p", name="P", sources=[])
    proj.save()
    con = db.connect(proj.db_path)
    for m in range(1, 7):
        add(con, m, 1.0, 0.3, a + 0.2 * rng.normal(size=128))
        add(con, 100 + m, 1.0, 0.3, b + 0.2 * rng.normal(size=128))
    people.rebuild(con, proj.root, 0.42)
    con.close()
    client = TestClient(create_app(tmp_path, proj))
    (one,) = client.get("/api/people").json()["people"]
    client.post(f"/api/people/{one['id']}", json={"name": "Robin"})
    faces = client.get(f"/api/people/{one['id']}/faces").json()["faces"]
    assert len(faces) == 12 and len({f["media_id"] for f in faces[:12]}) == 12  # one from each recording first
    other = [f["id"] for f in faces if f["media_id"] >= 100][:2]
    mine = [f["id"] for f in faces if f["media_id"] < 100][:2]
    assert client.post("/api/people/split", json={"person_id": one["id"], "move": [], "keep": mine}).status_code == 400
    assert client.post("/api/people/split", json={"person_id": one["id"], "move": other, "keep": mine, "name": "Robin"}).status_code == 400
    after = client.post("/api/people/split", json={"person_id": one["id"], "move": other, "keep": mine, "name": "Sam"}).json()["people"]
    assert sorted(p["name"] for p in after) == ["Robin", "Sam"]
    # Renaming afterwards renames what you told it, so a later regroup keeps the new name.
    sam = next(p for p in after if p["name"] == "Sam")
    client.post(f"/api/people/{sam['id']}", json={"name": "Samuel"})
    con = db.connect(proj.db_path)
    assert {r[0] for r in con.execute("SELECT label FROM face_labels")} == {"Robin", "Samuel"}
    people.rebuild(con, proj.root, 0.42)
    assert sorted(r[0] for r in con.execute("SELECT name FROM people")) == ["Robin", "Samuel"]
