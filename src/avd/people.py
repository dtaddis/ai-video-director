"""Group detected faces into people, and keep names stable across re-runs."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

MIN_CLUSTER = 3  # fewer sightings than this is treated as a passer-by
# How much someone matters to the film, most to least, and what that is worth when
# moments are scored. Someone you named but did not rank sits between character and extra.
TIERS = ("star", "costar", "character", "extra")
TIER_WEIGHT = {"star": 1.0, "costar": 0.85, "character": 0.65, "extra": 0.3}
NAMED_WEIGHT, UNKNOWN_WEIGHT, HIDDEN_WEIGHT = 0.5, 0.45, 0.2


def weight(tier: str | None, name: str | None, hidden: int | None, known: bool = True) -> float:
    """What a face in shot is worth: by tier if you ranked the person, less if you only
    named them, a little for a stranger, least for someone you hid."""
    if hidden:
        return HIDDEN_WEIGHT
    if tier in TIER_WEIGHT:
        return TIER_WEIGHT[tier]
    if name:
        return NAMED_WEIGHT
    return UNKNOWN_WEIGHT if known else 0.4


def best_tier(tiers) -> str | None:
    ranked = [t for t in tiers if t in TIERS]
    return min(ranked, key=TIERS.index) if ranked else None
NAME_CARRY = 0.6  # centroid similarity needed to inherit an existing name and flags


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def cluster(embeddings: np.ndarray, quality: np.ndarray, match: float) -> np.ndarray:
    """Greedy centroid clustering on cosine similarity. Returns a label per face, -1 for unassigned.
    Best-quality faces seed the clusters; a second pass reassigns every face to its nearest
    centroid and merges clusters that turned out to be the same person."""
    n = len(embeddings)
    if n == 0:
        return np.zeros(0, dtype=int)
    emb = _unit(embeddings.astype(np.float32))
    sums: list[np.ndarray] = []
    for i in np.argsort(-quality):
        if sums:
            sims = _unit(np.array(sums)) @ emb[i]
            best = int(np.argmax(sims))
            if sims[best] >= match:
                sums[best] = sums[best] + emb[i]
                continue
        sums.append(emb[i].copy())
    cents = _unit(np.array(sums))

    # Merge centroids that are clearly the same person (union-find over a similarity graph).
    parent = list(range(len(cents)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    close = np.argwhere(np.triu(cents @ cents.T, k=1) >= match + 0.1)
    for a, b in close:
        parent[find(int(a))] = find(int(b))
    roots = sorted({find(i) for i in range(len(cents))})
    merged = _unit(np.array([sum(sums[i] for i in range(len(cents)) if find(i) == r) for r in roots]))

    sims = emb @ merged.T
    labels = np.argmax(sims, axis=1)
    labels[sims[np.arange(n), labels] < match] = -1
    for lab in np.unique(labels[labels >= 0]):
        if np.sum(labels == lab) < MIN_CLUSTER:
            labels[labels == lab] = -1
    return labels


def rebuild(con: sqlite3.Connection, root: Path, match: float) -> int:
    """Recluster all identified faces and rewrite the people table, carrying names over."""
    rows = con.execute(
        "SELECT id, media_id, t, x, y, w, h, score, size_px, embedding FROM faces WHERE embedding IS NOT NULL"
    ).fetchall()
    labelled = [(r["name"], r["tier"], r["hidden"], np.frombuffer(r["centroid"], dtype=np.float32)) for r in con.execute(
        "SELECT name, tier, hidden, centroid FROM people "
        "WHERE (name IS NOT NULL OR tier IS NOT NULL OR hidden) AND centroid IS NOT NULL")]
    con.execute("UPDATE faces SET person_id = NULL")
    con.execute("DELETE FROM people")
    if not rows:
        return 0
    emb = np.array([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    quality = np.array([r["score"] * min(r["size_px"], 120) for r in rows])
    labels = cluster(emb, quality, match)
    unit = _unit(emb)

    order = sorted(np.unique(labels[labels >= 0]), key=lambda lab: -int(np.sum(labels == lab)))
    for person_id, lab in enumerate(order, start=1):
        idx = np.flatnonzero(labels == lab)
        centroid = _unit(unit[idx].sum(axis=0))
        name, tier, hidden = None, None, 0
        if labelled:
            # Inherit whatever you said about the closest earlier group. Several groups may
            # carry the same name: that is how one person seen in different ways is merged.
            sims = [float(centroid @ c) for *_, c in labelled]
            best = int(np.argmax(sims))
            if sims[best] >= NAME_CARRY:
                name, tier, hidden = labelled[best][:3]
        # The exemplar is the face that best represents the cluster and is large enough to see.
        best_face = rows[int(idx[np.argmax((unit[idx] @ centroid) * np.minimum(quality[idx], 100))])]
        exemplar = _save_exemplar(con, root, person_id, best_face)
        n_media = len({rows[int(i)]["media_id"] for i in idx})
        con.execute(
            "INSERT INTO people (id, name, n_faces, n_media, centroid, exemplar, tier, is_main, hidden) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (person_id, name, len(idx), n_media, centroid.astype(np.float32).tobytes(), exemplar, tier, int(tier in ("star", "costar")), hidden),
        )
        con.executemany("UPDATE faces SET person_id = ? WHERE id = ?", [(person_id, rows[int(i)]["id"]) for i in idx])
    con.commit()
    return len(order)


def _save_exemplar(con: sqlite3.Connection, root: Path, person_id: int, face: sqlite3.Row) -> str | None:
    """Crop the face out of the nearest preview frame."""
    import cv2

    thumb = con.execute(
        "SELECT path FROM thumbs WHERE media_id = ? ORDER BY ABS(t - ?) LIMIT 1", (face["media_id"], face["t"])
    ).fetchone()
    if thumb is None:
        return None
    data = np.frombuffer((root / thumb["path"]).read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    cx, cy = (face["x"] + face["w"] / 2) * w, (face["y"] + face["h"] / 2) * h
    half = max(face["w"] * w, face["h"] * h) * 0.8
    x0, y0, x1, y1 = (int(max(0, v)) for v in (cx - half, cy - half, cx + half, cy + half))
    crop = img[y0:min(h, y1), x0:min(w, x1)]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_CUBIC)
    rel = Path("cache") / "people" / f"{person_id}.jpg"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        (root / rel).write_bytes(buf.tobytes())
    return rel.as_posix()
